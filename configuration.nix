{ config, pkgs, lib, ... }:

let
  # pyproject.toml pins Python to >=3.11,<3.12.
  pythonForUv = pkgs.python311;

  # bluephos/setup.py builds the ORCA binary path as $EBROOTORCA/orca
  # (EasyBuild HPC convention). The nixpkgs orca derivation bundles a
  # compatible OpenMPI internally, so don't put a separate pkgs.openmpi on
  # PATH — that would risk an MPI version mismatch with what ORCA was linked
  # against.
  orcaPackage = pkgs.orca;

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

    # Misc.
    curl
    util-linux  # libuuid (some scientific wheels)
  ];

  runtimeLibraryPath = lib.makeLibraryPath runtimeLibs;
  buildLibraryPath = lib.makeLibraryPath (with pkgs; [ blas lapack ]);

  # R packages used by post-processing scripts in the repo.
  rWithPackages = pkgs.rWrapper.override {
    packages = with pkgs.rPackages; [
      tidyverse   # plot.R, nofilter_toxyz.R, screen_toxyz.R, etc.
      arrow       # parquet I/O
      glue
      DBI
      duckdb      # SQL over parquet in {screen,nofilter}_tocsv.R
      cowplot
      tidymodels
      ggrepel
      robustbase
      readr
      stringr
    ];
  };
in
{

  # For Claude
  nixpkgs.config.allowUnfree = true;

  # Same basic VM shape as the nix.dev tutorial.
  # https://github.com/NixOS/nix.dev/blob/master/source/tutorials/nixos/nixos-configuration-on-vm.md
  boot.loader.systemd-boot.enable = true;
  boot.loader.efi.canTouchEfiVariables = true;

  # Headless VM.
  virtualisation.graphics = false;

  # Temporarily needed for this bug:
  # https://github.com/NixOS/nixpkgs/issues/499166
  documentation.doc.enable = false;

  # Lets vendor binaries with hardcoded shebangs (e.g. #!/bin/bash) resolve.
  services.envfs.enable = true;

  virtualisation.diskSize = 64 * 1024; # MiB
  virtualisation.memorySize = 8 * 1024; # MiB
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

    # Belt-and-suspenders: nix-ld covers most binaries, but some Python wheels
    # bypass it.
    LD_LIBRARY_PATH = runtimeLibraryPath;

    # For source builds during `uv sync` (some scientific extensions still
    # compile native code).
    LIBRARY_PATH = buildLibraryPath;

    # bluephos/setup.py reads os.environ["EBROOTORCA"] to find the orca binary.
    EBROOTORCA = "${orcaPackage}";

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

    # ORCA quantum chemistry package. bluephos/setup.py uses it via ASE's
    # ORCA calculator. The orca derivation bundles a compatible OpenMPI, so
    # no separate openmpi package is added here (that would risk a version
    # mismatch with the OpenMPI ORCA was linked against).
    orcaPackage

    # R + post-processing packages.
    rWithPackages

    # Claude Code (Anthropic's coding agent CLI). pkgs.claude-code is an npm
    # build that runs `claude` from $PATH.
    claude-code
  ];

  system.stateVersion = "25.11";
}
