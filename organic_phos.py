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

def embed_smiles(mol_id: str, smiles: str) -> Atoms:
    from rdkit.Chem.rdDistGeom import EmbedMolecule
    from rdkit.Chem.rdmolfiles import MolFromSmiles
    from rdkit.Chem.rdmolops import AddHs
    rdkit_mol = MolFromSmiles(smiles)
    rdkit_mol = AddHs(rdkit_mol)
    rc = EmbedMolecule(rdkit_mol, randomSeed=42)
    if rc == -1:
        raise RuntimeError(f"RDKit could not embed {mol_id!r} ({smiles!r})")
    pos = rdkit_mol.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in rdkit_mol.GetAtoms()]
    ase_mol = Atoms(positions=pos, symbols=elem)
    # ORCA setup reads atoms.info["charge"]; organic molecules here are neutral.
    # name propagates through extxyz so ORCA job dirs get human-readable IDs.
    ase_mol.info["charge"] = 0
    ase_mol.info["name"] = mol_id
    return ase_mol

ground_setup = partial(pyscf_energy_setup, "fast", 1)
triplet_setup = partial(pyscf_force_setup, "fast", 3)

# Exclude Nix build artifacts and large binaries from Ray's working-dir upload.
# Without this, Ray walks the "result" symlink (NixOS system closure) and tries
# to package hundreds of MB of system files before each task.
#
# UV_NO_SYNC + UV_PROJECT_ENVIRONMENT: Ray starts workers by running
# `uv run python` inside a temp copy of the working dir.  uv then tries to
# run `uv sync` from the lockfile, which fails because the editable installs
# (geomscreen, octahedral-embed) are specified as relative paths
# ("../geomscreen") that don't exist under Ray's temp dir.  Pointing uv at
# the already-built .venv on disk (UV_PROJECT_ENVIRONMENT) and disabling sync
# (UV_NO_SYNC) lets workers reuse the pre-built environment as-is.
ray.init(runtime_env={
    "excludes": ["result", "nixos.qcow2"],
    "env_vars": {
        "UV_NO_SYNC": "1",
        "UV_PROJECT_ENVIRONMENT": "/mnt/host/oled-dft/.venv",
    },
})

graph = PipelineGraph([
    embed_task(embed_smiles, ("mol_id", "smiles"), "initial_geom"),
    ase_task((triplet_setup, geometry_energy), "initial_geom", ("triplet_geom", "triplet_energy"), num_cpus=24),
    ase_task((ground_setup, energy), "triplet_geom", "ground_energy", num_cpus=24),
    ])

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv("organic_phos_smiles_energy.csv", chunksize=1),
)

cli_run(executor)
