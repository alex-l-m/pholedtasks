from functools import partial
import pandas as pd
import ray
from ase import Atoms
from dplutils.pipeline import PipelineGraph
from dplutils.cli import cli_run
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.action import geometry_energy, energy
from bluephos.setup import tblite_setup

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

# ground_setup = partial(orca_energy_setup, "fast", 1)
# triplet_setup = partial(orca_force_setup, "fast", 3)
ground_setup = partial(tblite_setup, "fast", 1)
triplet_setup = partial(tblite_setup, "fast", 3)

# object_store_memory: Ray defaults to ~30 % of system RAM.  The pipeline
# passes only small extxyz strings, so 256 MB is plenty; the default would
# reserve ~2.3 GB and cause OOM kills before any calculation starts.
#
# include_dashboard=False: skips the dashboard web UI process (~100 MB RSS).
#
# runtime_env.excludes: prevents Ray from packaging the "result" symlink
# (NixOS system closure, hundreds of MB) and the VM disk image.
#
# UV_NO_SYNC + UV_PROJECT_ENVIRONMENT: Ray runs workers with `uv run python`
# in a temp copy of the repo.  uv sync fails there because the editable
# installs (geomscreen, octahedral-embed) use relative "../" paths that don't
# exist in the temp dir.  Pointing workers at the pre-built .venv directly
# and disabling sync avoids this.
ray.init(
    object_store_memory=256 * 1024 * 1024,
    include_dashboard=False,
    runtime_env={
        "excludes": ["result", "nixos.qcow2"],
        "env_vars": {
            "UV_NO_SYNC": "1",
            "UV_PROJECT_ENVIRONMENT": "/mnt/host/oled-dft/.venv",
        },
    },
)

graph = PipelineGraph([
    embed_task(embed_smiles, ("mol_id", "smiles"), "initial_geom"),
    ase_task((triplet_setup, geometry_energy), "initial_geom", ("triplet_geom", "triplet_energy"), num_cpus=24),
    ase_task((ground_setup, energy), "triplet_geom", "ground_energy", num_cpus=24),
    ])

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv("organic_phos_smiles_energy.csv", chunksize=1),
)

cli_run(executor)
