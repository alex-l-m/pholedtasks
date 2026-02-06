import os
import shutil
from functools import lru_cache
from typing import Final
from pathlib import Path
from ase import Atoms
from ase.calculators.orca import ORCA, OrcaProfile
import torch
from fairchem.core import pretrained_mlip, FAIRChemCalculator

# ----------------------------
# UMA
# ----------------------------

MODEL = "uma-s-1p1"
DEVICE = "cpu"

@lru_cache(maxsize=1)
def get_uma_predictor():
    # I only allocate 1 CPU to UMA jobs
    # Therefore, make sure it only uses one thread
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)
    return FAIRChemCalculator(predictor, task_name="omol")

def uma_setup(multiplicity: int, atoms: Atoms) -> None:
    # Set multiplicity
    atoms.info["spin"] = multiplicity
    # Charge should already have been set during embedding
    atoms.calc = get_uma_predictor()

# ----------------------------
# ORCA
# ----------------------------

_ORCA_SIMPLEINPUT: Final[str] = "B3LYP LANL2DZ"
_ORCA_BLOCKS: Final[str] = """%pal
  nprocs 24
end

%maxcore 3000
"""

def orca_setup(multiplicity: int, atoms: Atoms) -> None:
    """
    Attach an ORCA ASE calculator to `atoms`, writing files under ./orca_runs/<job_id>/.

    Required inputs:
      - multiplicity: total spin multiplicity (will be cast to int)
      - atoms: ASE Atoms object (runtime checked)

    Assumptions:
      - ORCA binary is available at: $EBROOTORCA/orca (and environment is correctly set).
      - atoms.info["name"] exists (or we fall back to chemical formula), and DOES NOT contain slashes.
      - The tuple (geometry_name, charge, multiplicity) is unique for the whole run.
        This is important because we delete any pre-existing run directory for that job_id.
      - Energy-only intent: we are NOT requesting gradients here. Do not expect forces.

    Serialization note:
      - The calculator object is constructed inside this function.
    """
    mult_i = int(multiplicity)

    geometry_name = atoms.info.get("name", atoms.get_chemical_formula())
    job_id = f"{geometry_name}_m{mult_i}"

    run_dir = Path("orca_runs") / job_id
    if run_dir.exists():
        # Assumption: job_id is unique within the run, and you control `geometry_name`,
        # so deleting an existing directory is safe and intentional.
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    orca_command = str(Path(os.environ["EBROOTORCA"]) / "orca")
    orca_profile = OrcaProfile(command=orca_command)

    atoms.calc = ORCA(
        profile=orca_profile,
        directory=str(run_dir),
        charge=atoms.info["charge"],
        mult=mult_i,
        orcasimpleinput=_ORCA_SIMPLEINPUT,
        orcablocks=_ORCA_BLOCKS,
    )
