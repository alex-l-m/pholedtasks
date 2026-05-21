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
from bluephos.embed import read_mol2

# Row batch size used by the dplutils pipeline tasks (and CSV chunk size).
B = 1

# ground_setup = partial(orca_energy_setup, "fast", 1)
# triplet_setup = partial(orca_force_setup, "fast", 3)
ground_setup = partial(tblite_setup, 1)
triplet_setup = partial(tblite_setup, 3)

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
    embed_task(read_mol2, ("mol2_path", "mol_id", "charge"), "initial_geom"),
    ase_task((triplet_setup, geometry_energy), "initial_geom", ("triplet_geom", "triplet_energy"), num_cpus=24),
    ase_task((ground_setup, energy), "triplet_geom", "ground_energy", num_cpus=24),
    ])

def emitted_keys() -> set[tuple]:
    seen = set()
    for path in Path(OUTDIR).glob(f"*.parquet"):
        seen.update(pd.read_parquet(path, columns=["mol_id"])["mol_id"])
    return seen

def unseen_input():
    seen = emitted_keys()
    for df in pd.read_csv(infile, chunksize=B):
        keep = [key not in seen for key in df["mol_id"]]
        if any(keep):
            yield df.loc[keep].copy()

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv("organic_phos_mol2.csv", chunksize=B),

)

cli_run(executor)
