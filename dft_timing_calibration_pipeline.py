"""ORCA-DFT MPI-scaling pipeline: one molecule, several rank counts, one node.

This is a stripped-down single-node variant of ``dft_pipeline.py`` purpose-built
for measuring ORCA's MPI scaling on a Trillium node. Instead of running
``--nprocs N`` jobs back-to-back across separate Slurm allocations, we put
every (mol, nprocs) pair in one manifest and let the Ray pipeline run them
concurrently on a single 192-core node. The user sizes the manifest so the
per-row ``nprocs`` values sum to the node's core count.

Manifest convention
-------------------
``<input-dir>/manifest.csv`` must have columns
``mol_id, mol2_path, formal_charge, nprocs``. ``mol2_path`` is interpreted
relative to ``<input-dir>`` (absolute paths are honored as-is). Each row
becomes one ORCA job; ``mol_id`` must be unique per row even when several
rows point at the same mol2 file (the ORCA run directory is derived from
``mol_id`` -- duplicates would clash).

Why ``num_cpus=1`` on the ase_task
----------------------------------
Ray's ``num_cpus`` is a *scheduler* reservation: it controls how many Ray
tasks the scheduler is willing to run concurrently on a node, not how many
OS threads/processes the task actually consumes. ORCA's MPI ranks are
forked by ``mpirun`` and live entirely outside Ray's accounting, so the
scheduler has no way to "know" that a 96-rank job is using 96 cores.

For this scaling test we *want* every row scheduled at once, so they all
start running ORCA in parallel and collectively saturate the node. Setting
``num_cpus=1`` is the simplest way to express that: every task is "just 1
CPU" to Ray, and our manifest carries the contract that the actual MPI
counts sum to <= node cores.

(The natural alternative -- ``num_cpus = row.nprocs`` -- isn't expressible:
``PipelineTask`` fixes ``num_cpus`` at construction time, not per row.
Using ``max(nprocs)`` would force Ray to serialize rows; building a separate
task per row would mean a per-row pipeline graph)

Why no ``--njobs/--jobnum`` partitioning
----------------------------------------
This pipeline is for a small, fixed manifest sized to one node -- there is
nothing to partition.
"""

from functools import partial
from pathlib import Path

import pandas as pd
import ray
from bluephos.action import energy, geometry_energy
from bluephos.setup import orca_energy_setup_from_info, orca_force_setup_from_info
from bluephos.embed import read_mol2
from dplutils.cli import cli_run, get_argparser
from dplutils.pipeline import PipelineGraph
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task


def parse_args():
    ap = get_argparser()
    ap.add_argument("--input-dir", required=True, type=Path,
                    help="directory containing manifest.csv and mol2 files")
    ap.add_argument("--settings", required=True, choices=("fast", "omol", "gxtb"),
                    help="ORCA preset: 'fast' = B3LYP/LANL2DZ smoke test, "
                         "'omol' = wB97M-V/def2-TZVPD (OMol25 ref), "
                         "'gxtb' = wB97M-V/def2-TZVPPD (g-xTB ref)")
    return ap.parse_args()


def main():
    args = parse_args()
    input_dir = args.input_dir

    # See dft_pipeline.py for why these particular ray.init kwargs.
    ray.init(
        object_store_memory=256 * 1024 * 1024,
        include_dashboard=False,
        runtime_env={
            "working_dir": ".",
            "excludes": [".venv", ".git", "__pycache__", "result", "nixos.qcow2", "*.parquet"],
        },
    )

    # partial() binds (settings, multiplicity); ase_task fills in atoms.
    # `nprocs` is *not* bound here -- it comes from atoms.info, which is
    # populated per-row by `read_mol2(..., nprocs=row["nprocs"])`.
    ground_setup = partial(orca_energy_setup_from_info, args.settings, 1)
    triplet_setup = partial(orca_force_setup_from_info, args.settings, 3)

    # num_cpus=1 (NOT per-row nprocs): see module docstring. Don't change
    # this without understanding the Ray/MPI accounting note above.
    graph = PipelineGraph([
        embed_task(read_mol2,
                   ("mol2_path", "mol_id", "formal_charge", "nprocs"),
                   "initial_geom"),
        ase_task((triplet_setup, geometry_energy), "initial_geom",
                 ("triplet_geom", "triplet_energy"), num_cpus=1),
        ase_task((ground_setup, energy), "triplet_geom", "ground_energy",
                 num_cpus=1),
    ])

    def manifest_chunks():
        df = pd.read_csv(input_dir / "manifest.csv")
        df["mol2_path"] = df["mol2_path"].apply(
            lambda p: str(Path(p) if Path(p).is_absolute() else input_dir / p)
        )
        for i in range(len(df)):
            yield df.iloc[i:i + 1]

    executor = RayStreamGraphExecutor(graph, generator=manifest_chunks)
    cli_run(executor, args=args)


if __name__ == "__main__":
    main()
