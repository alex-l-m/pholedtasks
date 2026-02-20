import os
import socket
from functools import lru_cache
from typing import Final
from pathlib import Path
from ase import Atoms
from ase.calculators.orca import ORCA, OrcaProfile
import torch
from fairchem.core import pretrained_mlip, FAIRChemCalculator
from fairchem.core.calculate import InferenceBatcher

# ----------------------------
# UMA
# ----------------------------

MODEL = "uma-s-1p1"
DEVICE = "cuda"

# @lru_cache(maxsize=1)
# def get_uma_predictor():
#     # I only allocate 1 CPU to UMA jobs
#     # Therefore, make sure it only uses one thread
#     torch.set_num_threads(1)
#     torch.set_num_interop_threads(1)
#     predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)
#     return FAIRChemCalculator(predictor, task_name="omol")

@lru_cache(maxsize=1)
def get_uma_batcher() -> InferenceBatcher:
    predictor = pretrained_mlip.get_predict_unit("uma-s-1p1", device="cpu")
    batcher = InferenceBatcher(predictor, concurrency_backend_options={'max_workers': 8})
    return batcher

#def uma_setup(multiplicity: int, atoms: Atoms) -> None:
#    # Set multiplicity
#    atoms.info["spin"] = multiplicity
#    # Charge should already have been set during embedding
#    atoms.calc = get_uma_predictor()

def uma_batch_setup(multiplicity: int, atoms: Atoms, predictor: BatchServerPredictUnit) -> None:
    # Set multiplicity
    atoms.info["spin"] = multiplicity
    # Charge should already have been set during embedding
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

# ----------------------------
# ORCA
# ----------------------------

NPROCS: Final[int] = 24
_ORCA_SIMPLEINPUT_NOFORCE: Final[str] = "B3LYP LANL2DZ"
_ORCA_SIMPLEINPUT_FORCE: Final[str] = "B3LYP LANL2DZ EnGrad"
_ORCA_BLOCKS: Final[str] = f"""%pal
  nprocs {NPROCS}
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

def _orca_setup(multiplicity: int, atoms: Atoms, require_forces: bool) -> None:
    """
    Attach an ORCA ASE calculator to `atoms`, writing files under ./orca_runs/<job_id>/.

    Required inputs:
      - multiplicity: total spin multiplicity (will be cast to int)
      - atoms: ASE Atoms object (runtime checked)
      - require_forces: whether to set up for force calculations

    Assumptions:
      - ORCA binary is available at: $EBROOTORCA/orca (and environment is correctly set).
      - atoms.info contains a "name" attribute which does not contain slashes
      - atoms.info contains a "_geomscreen_outcols" attribute with at least one element, and the first element is unique, and does not contain slashes

    Serialization note:
      - The calculator object is constructed inside this function.
    """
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
    mpi_options = f"--host {host}:{NPROCS}"

    orca_profile = HostPinnedOrcaProfile(
            command=orca_exec_path,
            mpi_options=mpi_options,
    )

    simple_input = _ORCA_SIMPLEINPUT_FORCE if require_forces else _ORCA_SIMPLEINPUT_NOFORCE
    atoms.calc = ORCA(
        profile=orca_profile,
        directory=str(run_dir),
        charge=atoms.info["charge"],
        mult=mult_i,
        orcasimpleinput=simple_input,
        orcablocks=_ORCA_BLOCKS,
    )

def orca_energy_setup(multiplicity: int, atoms: Atoms) -> None:
    _orca_setup(multiplicity, atoms, require_forces=False)

def orca_force_setup(multiplicity: int, atoms: Atoms) -> None:
    _orca_setup(multiplicity, atoms, require_forces=True)
