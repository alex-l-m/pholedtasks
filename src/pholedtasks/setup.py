from functools import lru_cache
import os
import socket
from typing import Any
from typing import Final
from pathlib import Path
from ase import Atoms
from ase.calculators.orca import ORCA, OrcaProfile

# ----------------------------
# TBLite
# ----------------------------

def tblite_setup(multiplicity: int, atoms: Atoms) -> None:
    from tblite.ase import TBLite
    # verbosity=0: the default dumps a per-cycle SCF table to stdout for every
    # single point, which is hundreds of lines per geometry optimization step.
    atoms.calc = TBLite(charge=atoms.info["charge"],
                        multiplicity=multiplicity,
                        verbosity=0)

# ----------------------------
# UMA
# ----------------------------

MODEL = "uma-s-1p2"

def uma_setup(multiplicity: int, atoms: Atoms, predictor: Any) -> None:
    '''Setup function for UMA in batch mode on GPU'''
    from fairchem.core import FAIRChemCalculator
    # Set multiplicity
    atoms.info["spin"] = multiplicity
    # Charge should already have been set during embedding
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

@lru_cache(maxsize=1)
def get_uma_predictor():
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    # I only allocate 1 CPU to UMA jobs
    # Therefore, make sure it only uses one thread
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    predictor = pretrained_mlip.get_predict_unit(MODEL, device="cpu")
    return FAIRChemCalculator(predictor, task_name="omol")

def uma_cpu_setup(multiplicity: int, atoms: Atoms) -> None:
    '''Setup function for UMA on CPU without bacthing'''
    from fairchem.core import FAIRChemCalculator
    # Set multiplicity
    atoms.info["spin"] = multiplicity
    # Charge should already have been set during embedding
    atoms.calc = get_uma_predictor()

# ----------------------------
# ORCA
# ----------------------------

# ORCA "settings" presets.
#
# Each preset maps to the ORCA simple-input string (the "!" line). The same
# string is used for energy-only and force jobs; "EnGrad" is appended at call
# time when forces are requested.
#
# Presets:
# NoTRAH on the two reference presets. TRAH (trust-radius augmented Hessian) is
# automatic in ORCA 5+, and on these open-shell Ir complexes it is what turns a
# struggling SCF into something worse than a failure. Measured on two molecules
# that failed in the first omol campaign, rerunning the single point that failed:
#
#   HUYFIT  triplet SP   with TRAH: 522 cycles -> "converged", <S**2> = 33.78
#                        NoTRAH:     failed at the iteration cap in 66 min
#   TEDJUK  singlet SP   with TRAH: 529 TRAH micro-iterations -> never converged,
#                                   and 11.5 h uncapped without giving up
#                        NoTRAH:     converged in 44 cycles, <S**2> = 0.000
#
# So TRAH was the mechanism behind both failure modes seen in that campaign: 37
# calculations that "converged" to a wrong high-spin state, and 440 that ground
# on and aborted. Without it the SCF either converges properly or gives up
# quickly, and a fast honest failure is worth more than either alternative.
#
#   "omol"  -- OMol25 reference method: wB97M-V / def2-TZVPD.
#              "wB97M-V" auto-enables the VV10 nonlocal correlation in ORCA.
#              For Ir (and other elements past Kr), def2-TZVPD pairs with the
#              def2-ECP automatically, so no separate ECP keyword is needed.
#              RIJCOSX + def2/J + DEFGRID3 + UKS mirror the published OMol25
#              ORCA inputs.
#   "gxtb"  -- g-xTB reference method: wB97M-V / def2-TZVPPD (extra
#              polarization vs OMol25). Use this if you want ORCA reference
#              calculations to validate against g-xTB outputs.
#   "b3lyp" -- B3LYP / LANL2DZ. Cheaper than the reference presets, but not
#              cheap: it predates the RIJCOSX line above, so its exact exchange
#              runs through four-center integrals, and on an 82-atom Ir complex
#              a single triplet gradient still costs minutes. Kept because
#              earlier runs used it. It was called "fast", which it is not --
#              use "quick" if that is what you want.
#   "quick" -- PBE / MINIX, RI-J + def2/J + DEFGRID1 + LooseSCF. The
#              smoke-test preset: ~18 s for the triplet gradient that "b3lyp"
#              needs minutes for (same molecule, both on 24 ranks). Ordinary
#              settings only -- same %pal/MPI launch, same ORCA SCF, same ASE
#              output parsing as every other preset.
#
#              Measured on irppy3_fac, one triplet gradient, 24 ranks:
#                PBE/def2-SV(P)  35.7 s        MINIX is the whole win; basis
#                PBE/MINIX       17.8 s        dominates and everything else
#                LDA/MINIX       16.9 s        is inside the noise (NoPop
#                                              saves ~0.5 s, NoTRAH is worse).
#              MINIX is the minimal basis HF-3c is built on -- 236 functions
#              for these 82 atoms -- and still carries an ECP for Ir. At this
#              size the job no longer scales with ranks (4 ranks was 20.9 s),
#              so the remaining cost is ~2.5 s ORCA startup plus SCF+gradient.
#
#              LooseSCF rather than SloppySCF: identical wall time here, and
#              sloppier convergence risks gradient noise that Sella has to
#              optimize through. A minimal-basis GGA is not a defensible
#              number for anything -- this is for exercising the pipeline.
_ORCA_SIMPLEINPUTS: Final[dict[str, str]] = {
    "omol": "UKS wB97M-V def2-TZVPD RIJCOSX def2/J DEFGRID3 NoTRAH",
    "gxtb": "UKS wB97M-V def2-TZVPPD RIJCOSX def2/J DEFGRID3 NoTRAH",
    "b3lyp": "B3LYP LANL2DZ",
    "quick": "UKS PBE MINIX def2/J DEFGRID1 LooseSCF",
}

# MaxIter 150 bounds what NoTRAH leaves unbounded. Without TRAH a struggling
# SCF stops wandering into wrong states, but it can still iterate for a long
# time, and ORCA's default is high enough that the first campaign reached 876
# cycles on one calculation.
#
# 150 rather than something tighter, from the cycle counts of that campaign
# (orca_tables/maxiter_sweep.csv). Converged calculations sit at p50=13,
# p90=33, p95=47, then jump: p99=581. 150 is past the cliff and inside a real
# gap -- no calculation anywhere converged between 151 and 200 cycles, so the
# exact value is not a knife edge. Against a cap of 50 it costs ~2% more
# compute and saves 14 legitimate results; it still catches all 37 of the
# wrong-spin-state calculations, which each needed more than 200 cycles.
_ORCA_BLOCKS_TEMPLATE: Final[str] = """%pal
  nprocs {nprocs}
end

%maxcore 3000

%scf
  MaxIter 150
end
"""

class HostPinnedOrcaProfile(OrcaProfile):
    """
    ASE's OrcaProfile normally runs: orca <inputfile>
    We want:                            orca <inputfile> "<mpi options>"
    (as a *single* argv item), so ORCA passes it through to mpirun.
    """
    def __init__(self, *, command: str, mpi_options: str):
        super().__init__(command=command)
        self._mpi_options = mpi_options

    def get_calculator_command(self, inputfile):
        # ORCA expects the MPI options as one string argument.
        if self._mpi_options:
            return [inputfile, self._mpi_options]
        return [inputfile]

DEFAULT_ORCA_RUN_ROOT: Final[str] = "orca_runs"

def _orca_setup(multiplicity: int, atoms: Atoms, require_forces: bool, settings: str,
                nprocs: int, run_root: str | Path = DEFAULT_ORCA_RUN_ROOT) -> None:
    """
    Attach an ORCA ASE calculator to `atoms`, writing files under <run_root>/<job_id>/.

    Required inputs:
      - multiplicity: total spin multiplicity (will be cast to int)
      - atoms: ASE Atoms object (runtime checked)
      - require_forces: whether to set up for force calculations
      - settings: which method preset to use. One of:
          "omol" -- OMol25 reference (wB97M-V/def2-TZVPD)
          "gxtb" -- g-xTB reference (wB97M-V/def2-TZVPPD)
          "b3lyp" -- B3LYP/LANL2DZ; cheaper than the references but still
                    minutes per gradient. Formerly called "fast".
          "quick" -- PBE/MINIX, RI-J + DEFGRID1 + LooseSCF; the fast
                    smoke-test preset, ~18 s per triplet gradient. Neither
                    it nor "b3lyp" is consistent with either MLIP's
                    training data.
      - nprocs: number of MPI ranks to give ORCA (the %pal block and the
        `--host <host>:<nprocs>` slot count are both filled from this).
      - run_root: parent directory for the per-job run directories. Relative
        paths resolve against the *worker's* cwd, which under Ray is a
        throwaway copy of the working dir under /tmp that is deleted when the
        cluster shuts down -- pass an absolute path to keep the ORCA outputs.

    Assumptions:
      - ORCA binary is available at: $EBROOTORCA/orca (and environment is correctly set).
      - atoms.info contains a "name" attribute which does not contain slashes
      - atoms.info contains a "_geomscreen_outcols" attribute with at least one element, and the first element is unique, and does not contain slashes

    Serialization note:
      - The calculator object is constructed inside this function.
    """
    if settings not in _ORCA_SIMPLEINPUTS:
        raise ValueError(
            f"Unknown ORCA settings preset {settings!r}; "
            f"expected one of {sorted(_ORCA_SIMPLEINPUTS)}"
        )

    nprocs_i = int(nprocs)
    if nprocs_i < 1:
        raise ValueError(f"nprocs must be >= 1, got {nprocs!r}")

    mult_i = int(multiplicity)

    geometry_name = atoms.info["name"]
    assert "/" not in geometry_name

    outcol_name = atoms.info["_geomscreen_outcols"][0]
    assert "/" not in outcol_name

    job_id = f"{geometry_name}_{outcol_name}"

    run_dir = Path(run_root) / job_id
    if run_dir.exists():
        raise RuntimeError(f"Run directory {run_dir} already exists")
    # ASE creates the leaf directory itself but not missing parents.
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    orca_exec_path = str(Path(os.environ["EBROOTORCA"]) / "orca")

    host = socket.gethostname()

    # Give OpenMPI explicit slots on *this* node.
    # This prevents cross-node MPI
    # --oversubscribe could go here, but it's not necessary as long as Slurm
    # divides the node into 1 CPU tasks (sbatch --ntasks-per-node=192,
    # --cpus-per-task=1)
    #
    # --mca pml ob1: take UCX out of the message path entirely. Every ORCA job
    # here is pinned to a single host, so its ranks only ever talk over shared
    # memory, and the UCX PML buys nothing. It does cost something: on Trillium
    # the OpenMPI 4.1.5 + UCX 1.14.1 stack segfaults inside UCX's diagnostic
    # VFS thread (ucs_vfs_fuse_thread_func -> ucs_vfs_sock_get_address, which
    # calls getpwuid via nss_sss) under the concurrent forks of many ORCA
    # ranks. Selecting ob1 makes OpenMPI use its BTLs instead, and on one host
    # that is shared memory plus loopback.
    #
    # The shared-memory BTL is deliberately NOT named here: it is `vader` in
    # OpenMPI 4.1 and `sm` in 5.0, so pinning it would work on one and break on
    # the other. Letting ob1 choose keeps this correct on both.
    #
    # --mca osc ^ucx: suppress harmless "OSC UCX component priority set inside
    # component query failed" warnings.  ORCA uses two-sided MPI (point-to-point
    # and collectives), not one-sided, so UCX's OSC module is unused.  Without
    # this, nprocs MPI ranks × many geometry steps fills orca.err with kilobytes
    # of noise.  Benign on clusters too — UCX OSC is simply not selected.
    mpi_options = f"--host {host}:{nprocs_i} --mca pml ob1 --mca osc ^ucx"

    orca_profile = HostPinnedOrcaProfile(
            command=orca_exec_path,
            mpi_options=mpi_options,
    )

    simple_input = _ORCA_SIMPLEINPUTS[settings]
    if require_forces:
        simple_input = f"{simple_input} EnGrad"

    orca_blocks = _ORCA_BLOCKS_TEMPLATE.format(nprocs=nprocs_i)

    atoms.calc = ORCA(
        profile=orca_profile,
        directory=str(run_dir),
        charge=atoms.info["charge"],
        mult=mult_i,
        orcasimpleinput=simple_input,
        orcablocks=orca_blocks,
    )

def orca_energy_setup(settings: str, nprocs: int, multiplicity: int, atoms: Atoms, *,
                      run_root: str | Path = DEFAULT_ORCA_RUN_ROOT) -> None:
    _orca_setup(multiplicity, atoms, require_forces=False, settings=settings,
                nprocs=nprocs, run_root=run_root)

def orca_force_setup(settings: str, nprocs: int, multiplicity: int, atoms: Atoms, *,
                     run_root: str | Path = DEFAULT_ORCA_RUN_ROOT) -> None:
    _orca_setup(multiplicity, atoms, require_forces=True, settings=settings,
                nprocs=nprocs, run_root=run_root)

# *_from_info variants pull nprocs out of atoms.info instead of taking it as a
# (partial-bound) function argument
def orca_energy_setup_from_info(settings: str, multiplicity: int, atoms: Atoms, *,
                                run_root: str | Path = DEFAULT_ORCA_RUN_ROOT) -> None:
    nprocs = atoms.info["nprocs"]
    _orca_setup(multiplicity, atoms, require_forces=False, settings=settings,
                nprocs=nprocs, run_root=run_root)

def orca_force_setup_from_info(settings: str, multiplicity: int, atoms: Atoms, *,
                               run_root: str | Path = DEFAULT_ORCA_RUN_ROOT) -> None:
    nprocs = atoms.info["nprocs"]
    _orca_setup(multiplicity, atoms, require_forces=True, settings=settings,
                nprocs=nprocs, run_root=run_root)
