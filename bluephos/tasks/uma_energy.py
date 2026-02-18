import io
from functools import lru_cache
import pandas as pd
from ase import Atoms
import ase.io
from fairchem.core import pretrained_mlip
from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
from fairchem.core.units.mlip_unit import MLIPPredictUnit
from dplutils.pipeline import PipelineTask

def _read_extxyz_string(s: str) -> Atoms:
    # enforce single-frame semantics like geomscreen does
    return ase.io.read(io.StringIO(s), format="extxyz", index=0)

MODEL = "uma-s-1p1"
DEVICE = "cuda"

@lru_cache(maxsize=1)
def _get_uma_predictor() -> MLIPPredictUnit:
    predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)
    return predictor

def _uma_setup(
        multiplicity: int,
        predictor: MLIPPredictUnit,
        atoms: Atoms,
) -> AtomicData:
    '''Setup function for UMA, for using AtomicData for batching'''
    # Set spin
    atoms.info['spin'] = multiplicity
    # Charges are assumed to be already set by the embedding function and
    # stored in the extxyz file, so no need to set them
    return AtomicData.from_ase(atoms, task_name='omol', r_data_keys=['charge', 'spin'])

def _atoms2energies(
        multiplicity: int,
        predictor: MLIPPredictUnit,
        atoms_list: list[Atoms],
) -> list[float]:
    atomicdata_list = [_uma_setup(multiplicity, predictor, atoms) \
            for atoms in atoms_list]
    batch = atomicdata_list_to_batch(atomicdata_list)
    energies = [float(i) for i in predictor.predict(batch)['energy']]
    return energies

def uma_energy_task(
        multiplicity: int,
        geom_incol: str,
        energy_outcol: str,
        **kwargs
) -> PipelineTask:
    '''Return a dplutils PipelineTask that computes energies using UMA for a
    batch of geometries in a DataFrame, with given multiplicity. The geometries
    should be in the form of extxyz strings in the column specified by
    geom_incol. The calculated energies will be stored in the column specified
    by energy_outcol. All additional keyword arguments are passed to the
    PipelineTask constructor.'''
    def task_function(intbl: pd.DataFrame) -> pd.DataFrame:
        # Get predictor
        predictor = _get_uma_predictor()

        # Read geometries
        extxyz_strings = intbl[geom_incol].tolist()
        atoms_list = [_read_extxyz_string(extxyz_string) \
                for extxyz_string in extxyz_strings]

        energies = _atoms2energies(multiplicity, predictor, atoms_list)
        intbl[energy_outcol] = energies
        return intbl
    return PipelineTask(
        name=energy_outcol,
        func=task_function,
        **kwargs
    )
