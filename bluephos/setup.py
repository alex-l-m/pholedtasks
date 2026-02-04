# uma_actions.py
from functools import lru_cache
from ase import Atoms
from fairchem.core import pretrained_mlip, FAIRChemCalculator

MODEL = "uma-s-1p1"
DEVICE = "cpu"

@lru_cache(maxsize=1)
def get_calc():
    predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)
    return FAIRChemCalculator(predictor, task_name="omol")

def uma_setup(multiplicity: int, atoms: Atoms) -> None:
    atoms.info["charge"] = 0
    atoms.info["spin"] = multiplicity
    atoms.calc = get_calc()
