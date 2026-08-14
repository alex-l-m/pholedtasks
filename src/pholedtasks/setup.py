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
#   "omol"  -- OMol25 reference method: wB97M-V / def2-TZVPD.
#              "wB97M-V" auto-enables the VV10 nonlocal correlation in ORCA.
#              For Ir (and other elements past Kr), def2-TZVPD pairs with the
#              def2-ECP automatically, so no separate ECP keyword is needed.
#              RIJCOSX + def2/J + DEFGRID3 + UKS mirror the published OMol25
#              ORCA inputs.
#   "gxtb"  -- g-xTB reference method: wB97M-V / def2-TZVPPD (extra
#              polarization vs OMol25). Use this if you want ORCA reference
#              calculations to validate against g-xTB outputs.
#   "fast"  -- B3LYP / LANL2DZ. Much cheaper, useful for smoke tests and
#              quick sanity checks. NOT consistent with either MLIP's training
#              data -- do not mix these energies with UMA/g-xTB results.
_ORCA_SIMPLEINPUTS: Final[dict[str, str]] = {
    "omol": "UKS wB97M-V def2-TZVPD RIJCOSX def2/J DEFGRID3",
    "gxtb": "UKS wB97M-V def2-TZVPPD RIJCOSX def2/J DEFGRID3",
    "fast": "B3LYP LANL2DZ",
}

_ORCA_BLOCKS_TEMPLATE: Final[str] = """%pal
  nprocs {nprocs}
end

%maxcore 3000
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

def _orca_setup(multiplicity: int, atoms: Atoms, require_forces: bool, settings: str, nprocs: int) -> None:
    """
    Attach an ORCA ASE calculator to `atoms`, writing files under ./orca_runs/<job_id>/.

    Required inputs:
      - multiplicity: total spin multiplicity (will be cast to int)
      - atoms: ASE Atoms object (runtime checked)
      - require_forces: whether to set up for force calculations
      - settings: which method preset to use. One of:
          "omol" -- OMol25 reference (wB97M-V/def2-TZVPD)
          "gxtb" -- g-xTB reference (wB97M-V/def2-TZVPPD)
          "fast" -- cheap smoke-test method (B3LYP/LANL2DZ); not consistent
                    with either MLIP's training data.
      - nprocs: number of MPI ranks to give ORCA (the %pal block and the
        `--host <host>:<nprocs>` slot count are both filled from this).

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

    run_dir = Path("orca_runs") / job_id
    if run_dir.exists():
        raise RuntimeError(f"Run directory {run_dir} already exists")

    orca_exec_path = str(Path(os.environ["EBROOTORCA"]) / "orca")

    host = socket.gethostname()

    # Give OpenMPI explicit slots on *this* node.
    # This prevents cross-node MPI
    # --oversubscribe could go here, but it's not necessary as long as Slurm
    # divides the node into 1 CPU tasks (sbatch --ntasks-per-node=192,
    # --cpus-per-task=1)
    #
    # --mca osc ^ucx: suppress harmless "OSC UCX component priority set inside
    # component query failed" warnings.  ORCA uses two-sided MPI (point-to-point
    # and collectives), not one-sided, so UCX's OSC module is unused.  Without
    # this, nprocs MPI ranks × many geometry steps fills orca.err with kilobytes
    # of noise.  Benign on clusters too — UCX OSC is simply not selected.
    mpi_options = f"--host {host}:{nprocs_i} --mca osc ^ucx"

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

def orca_energy_setup(settings: str, nprocs: int, multiplicity: int, atoms: Atoms) -> None:
    _orca_setup(multiplicity, atoms, require_forces=False, settings=settings, nprocs=nprocs)

def orca_force_setup(settings: str, nprocs: int, multiplicity: int, atoms: Atoms) -> None:
    _orca_setup(multiplicity, atoms, require_forces=True, settings=settings, nprocs=nprocs)

# *_from_info variants pull nprocs out of atoms.info instead of taking it as a
# (partial-bound) function argument
def orca_energy_setup_from_info(settings: str, multiplicity: int, atoms: Atoms) -> None:
    nprocs = atoms.info["nprocs"]
    _orca_setup(multiplicity, atoms, require_forces=False, settings=settings, nprocs=nprocs)

def orca_force_setup_from_info(settings: str, multiplicity: int, atoms: Atoms) -> None:
    nprocs = atoms.info["nprocs"]
    _orca_setup(multiplicity, atoms, require_forces=True, settings=settings, nprocs=nprocs)
