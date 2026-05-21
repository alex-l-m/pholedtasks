{ config, pkgs, lib, ... }:

let
  # pyproject.toml pins Python to >=3.11,<3.12.
  pythonForUv = pkgs.python311;

  # ORCA is NOT in upstream nixpkgs as a quantum chemistry package — pkgs.orca
  # is the GNOME screen reader. The QC package's EULA prohibits redistribution,
  # so it can't be fetched by Nix automatically.
  #
  # We expose it via a host bind-mount instead:
  #   1. Register at https://orcaforum.kofo.mpg.de and download the Linux
  #      x86_64 shared-library tarball for ORCA 6.1.x.
  #   2. Extract it on the host into ~/vm-shared/orca, so that
  #      ~/vm-shared/orca/orca is the binary (and openmpi-*/bin/mpirun
  #      lives alongside it, depending on which tarball variant you grabbed).
  #   3. EBROOTORCA below points at the in-VM mount path.
  #
  # The shared-library variant of the ORCA tarball ships its own matching
  # OpenMPI in the same directory. Nothing else needs to be installed for
  # ORCA itself; nix-ld provides libstdc++/libgcc_s/etc. to its binaries.
  orcaHostDir = "/mnt/host/orca";

  # Runtime libraries that binary Python wheels (torch, rdkit, pyarrow, etc.)
  # and other unpatched Linux binaries expect to find via the dynamic loader.
  # Kept lean: this is a headless compute VM, no GUI/Qt libraries needed.
  runtimeLibs = with pkgs; [
    # C/C++/Fortran runtime — needed by torch, numpy, scipy, rdkit wheels.
    stdenv.cc.cc.lib  # libstdc++.so.6, libgcc_s.so.1
    gfortran.cc.lib   # libgfortran.so.5 (numpy/scipy with Fortran backends)
    glibc

    # Linear algebra — torch CPU, numpy, scipy.
    blas
    lapack

    # Common compression / crypto / FFI — pulled in transitively by Python
    # extension modules in pyarrow, ray, torch, etc.
    zlib
    zstd
    openssl
    libffi
    sqlite

    # OpenMPI runtime libraries — the ORCA shared-library build links its
    # *_mpi binaries against libmpi.so.40.  nixpkgs openmpi 5.x ships the
    # same soname, so it is ABI-compatible at runtime even though ORCA was
    # compiled against 4.1.8.  mpirun itself is added via systemPackages below.
    openmpi

    # Misc.
    curl
    util-linux  # libuuid (some scientific wheels)
  ];

  runtimeLibraryPath = lib.makeLibraryPath runtimeLibs;
  buildLibraryPath = lib.makeLibraryPath (with pkgs; [ blas lapack ]);

in
{

  # For Claude
  nixpkgs.config.allowUnfree = true;

  # For easier rebuilding
  nix.channel.enable = true;
  nix.settings.nix-path = [ "nixpkgs=channel:nixos-unstable" ];

  # Same basic VM shape as the nix.dev tutorial.
  # https://github.com/NixOS/nix.dev/blob/master/source/tutorials/nixos/nixos-configuration-on-vm.md
  # Except no boot loader settings because when I had those set, I couldn't
  # rebuild from within the virtual machine
  # Which then necessitates this:
  boot.loader.grub.enable = false;

  # Headless VM.
  virtualisation.graphics = false;

  # Temporarily needed for this bug:
  # https://github.com/NixOS/nixpkgs/issues/499166
  documentation.doc.enable = false;

  # Lets vendor binaries with hardcoded shebangs (e.g. #!/bin/bash) resolve.
  services.envfs.enable = true;

  virtualisation.diskSize = 64 * 1024; # MiB
  # Ray overhead (GCS, dashboard, main process, 1-2 workers) + ORCA 24-rank
  # MPI job together need ~12 GB.  8 GB triggered an OOM retry loop where
  # multiple dying/spawning workers coexisted and consumed all memory before
  # any calculation started.
  virtualisation.memorySize = 32 * 1024; # MiB
  # 24 cores to match NPROCS in bluephos/setup.py — ORCA passes
  # `--host <hostname>:24` to OpenMPI, which fails on fewer slots without
  # --oversubscribe.
  virtualisation.cores = 24;

  virtualisation.sharedDirectories.vmShare = {
    source = "/home/alexlm/vm-shared";
    target = "/mnt/host";
    securityModel = "none";
  };

  imports = [
    <nixpkgs/nixos/modules/virtualisation/qemu-vm.nix>
  ];

  # SSH server in the VM, key-only auth.
  services.openssh = {
    enable = true;
    settings = {
      PasswordAuthentication = false;
      KbdInteractiveAuthentication = false;
      PermitRootLogin = "no";
    };
  };

  # Port forwarding with host.address = "0.0.0.0" so the VM's SSH is reachable
  # from other machines on the LAN, not just from the host's loopback:
  #
  #   any LAN machine:  ssh -i ~/.ssh/id_alexlm -p 2222 alexlm@10.16.170.233
  #   host machine:     ssh -i ~/.ssh/id_alexlm -p 2222 alexlm@localhost
  virtualisation.forwardPorts = [
    {
      from = "host";
      host.address = "0.0.0.0";
      host.port = 2222;
      guest.port = 22;
    }
  ];

  users.users.alexlm = {
    isNormalUser = true;
    description = "Alex";
    extraGroups = [ "wheel" ];
    openssh.authorizedKeys.keys = [
      "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIN/c+S1Osh+QIBAQBy3iWB3n134WrFcZhdzOROJuf29k alexlovesmolecules@gmail.com"
      "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIP7faEDi8p7cjUMNNfx3Ir/B6FDAPgXzaLod35j/LI3/ alexlm@Alexanders-MacBook-Air.local"
    ];
  };

  security.sudo.wheelNeedsPassword = false;

  # Helps unpatched/generic Linux binaries find dynamic libraries on NixOS.
  programs.nix-ld = {
    enable = true;
    libraries = runtimeLibs;
  };

  environment.sessionVariables = {
    # uv should use the nixpkgs Python rather than downloading a generic build.
    UV_PYTHON_DOWNLOADS = "never";
    UV_PYTHON_PREFERENCE = "only-system";

    # Put uv's cache on the 9p host mount so it shares a filesystem with the
    # project venvs there. Otherwise hardlinks can't cross from ~/.cache (ext4
    # on the VM disk) to /mnt/host (9p), and uv falls back to copying.
    UV_CACHE_DIR = "/mnt/host/uv-cache";

    # Belt-and-suspenders: nix-ld covers most binaries, but some Python wheels
    # bypass it.
    LD_LIBRARY_PATH = runtimeLibraryPath;

    # For source builds during `uv sync` (some scientific extensions still
    # compile native code).
    LIBRARY_PATH = buildLibraryPath;

    # bluephos/setup.py reads os.environ["EBROOTORCA"] to build the binary
    # path as $EBROOTORCA/orca. Point it at the host-mounted ORCA dir.
    EBROOTORCA = orcaHostDir;

    # Thread caps to keep numpy / BLAS / etc. from spawning more threads than
    # the VM has cores when Ray is also managing workers.
    OMP_NUM_THREADS = "1";
    MKL_NUM_THREADS = "1";
    OPENBLAS_NUM_THREADS = "1";
    NUMEXPR_NUM_THREADS = "1";
  };

  environment.systemPackages = with pkgs; [
    bashInteractive  # envfs needs bash on PATH

    # Basic tools.
    vim
    git
    curl
    wget
    unzip
    file
    ripgrep
    fd

    # Build tools — uv may compile some extensions from source.
    pkg-config
    gcc
    gnumake
    gfortran

    # Python (strictly 3.11 per pyproject.toml) + uv.
    uv
    pythonForUv

    # OpenMPI — provides mpirun, which ORCA calls internally to launch its
    # parallel sub-processes.  The shared-library ORCA tarball does NOT bundle
    # mpirun; it must come from the system.
    openmpi

    # NOTE: ORCA is NOT installed here — it's provided via the host bind-mount
    # at ${orcaHostDir}. See the comment near the top of this file for the
    # download/extract steps. The PATH update below makes orca findable.

    # Claude Code (Anthropic's coding agent CLI). pkgs.claude-code is an npm
    # build that runs `claude` from $PATH.
    claude-code
  ];

  # Put ORCA's own directory on PATH so that `orca` and the helper binaries
  # (orca_scf, orca_scfgrad_mpi, …) resolve correctly.
  # mpirun comes from pkgs.openmpi in systemPackages, not from this directory.
  environment.extraInit = ''
    case ":$PATH:" in
      *:${orcaHostDir}:*) ;;
      *) export PATH="${orcaHostDir}:$PATH" ;;
    esac
  '';

  system.stateVersion = "25.11";
}
