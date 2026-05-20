from functools import partial
import pandas as pd
import ray
from ase import Atoms
from dplutils.pipeline import PipelineGraph
from dplutils.cli import cli_run
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.action import geometry_energy, energy
from bluephos.setup import orca_force_setup, orca_energy_setup

def embed_smiles(smiles: str) -> Atoms:
    from rdkit.Chem.rdDistGeom import EmbedMolecule
    from rdkit.Chem.rdmolfiles import MolFromSmiles
    from rdkit.Chem.rdmolops import AddHs
    rdkit_mol = MolFromSmiles(smiles)
    rdkit_mol = AddHs(rdkit_mol)
    EmbedMolecule(rdkit_mol)
    pos = rdkit_mol.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in rdkit_mol.GetAtoms()]
    ase_mol = Atoms(positions=pos, symbols=elem)
    return ase_mol

ground_setup = partial(orca_energy_setup, "fast", 1)
triplet_setup = partial(orca_force_setup, "fast", 3)

ray.init()

graph = PipelineGraph([
    embed_task(embed_smiles, "smiles", "initial_geom"),
    ase_task((triplet_setup, geometry_energy), "initial_geom", ("triplet_geom", "triplet_energy")),
    ase_task((ground_setup, energy), "triplet_geom", "ground_energy"),
    ])

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv("test_data/organic_phos_smiles_energy.csv", chunksize=1),
)

cli_run(executor)
