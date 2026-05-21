from functools import partial
from glob import glob
import pandas as pd
import ray
from ase import Atoms
from dplutils.pipeline import PipelineGraph
from dplutils.cli import cli_run
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.action import geometry_energy, energy
from bluephos.setup import orca_energy_setup, orca_force_setup

# Results are extracted with physics_toxyz.R and physics_tocsv.R

# bluephos.embed.read_mol2 centers on the iridium atom; these are organic
# molecules with no Ir, so we use a plain mol2 reader.
# rdkit's MolFromMol2File is a Boost.Python.function and can't be pickled as
# a global -- import inside the function so ray can serialize it.
def read_mol2(inpath: str, mol_id: str, charge: int) -> Atoms:
    from rdkit.Chem.rdmolfiles import MolFromMol2File
    mol = MolFromMol2File(inpath, sanitize=False, removeHs=False, cleanupSubstructures=False)
    assert mol is not None, f"failed to parse {inpath}"
    atoms = Atoms(
        positions=mol.GetConformer().GetPositions(),
        symbols=[a.GetSymbol() for a in mol.GetAtoms()],
    )
    atoms.info["name"] = mol_id
    atoms.info["charge"] = int(charge)
    return atoms

ground_setup = partial(orca_energy_setup, "fast", 24, 1)
triplet_setup = partial(orca_force_setup, "fast", 24, 3)

# Launch with `.venv/bin/python organic_phos_tblite.py` (not `uv run`).
# Ray's uv hook wraps every worker launch with `uv run --python ...` when a
# parent process is `uv run`, adding seconds per worker. Running the driver
# via the venv's python directly lets workers reuse sys.executable.
#
# object_store_memory: Ray defaults to ~30 % of system RAM; the pipeline only
# passes small extxyz strings, and the default reservation triggers OOM kills.
# include_dashboard=False: skips the dashboard process (~100 MB RSS).
# runtime_env.working_dir: lets workers import the in-repo `bluephos` package
# and resolve relative mol2 paths. excludes keeps the upload small (the
# "result" symlink is the NixOS system closure).
ray.init(
    object_store_memory=256 * 1024 * 1024,
    include_dashboard=False,
    runtime_env={
        "working_dir": ".",
        "excludes": ["result", "nixos.qcow2", "*.parquet"],
    },
)

graph = PipelineGraph([
    embed_task(read_mol2, ("mol2_path", "mol_id", "formal_charge"), "initial_geom"),
    ase_task((triplet_setup, geometry_energy), "initial_geom", ("triplet_geom", "triplet_energy"), num_cpus=24),
    ase_task((ground_setup, energy), "triplet_geom", "ground_energy", num_cpus=24),
])

# Rerun: skip rows whose mol_id already appears in any prior parquet output.
def unseen_input():
    seen = {m for p in glob("*.parquet") for m in pd.read_parquet(p, columns=["mol_id"])["mol_id"]}
    df = pd.read_csv("organic_phos_mol2.csv")
    todo = df[~df["mol_id"].isin(seen)]
    for i in range(len(todo)):
        yield todo.iloc[[i]]

executor = RayStreamGraphExecutor(graph, generator=unseen_input)

cli_run(executor)
