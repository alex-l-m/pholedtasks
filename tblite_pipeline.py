"""tblite phosphorescence pipeline, generalized over input datasets.

Generalizes ``organic_phos_tblite.py`` along three axes that the previous script
hard-coded:

* the input manifest is selected by ``--input-dir`` (rather than always reading
  ``organic_phos_mol2.csv``);
* restart skips look in ``-o``/``--out-dir`` instead of the cwd, so different
  outputs don't shadow each other across runs;
* ``--njobs`` / ``--jobnum`` partition the work deterministically by a stable
  hash of ``mol_id`` so several jobs can chew through one dataset in parallel
  without coordination.

``--list`` short-circuits the run: it prints the rows this job *would* process
(after batching + resume filtering) and exits, without touching Ray.

Manifest convention
-------------------
``<input-dir>/manifest.csv`` must have columns ``mol_id, mol2_path,
formal_charge``. ``mol2_path`` is interpreted relative to ``<input-dir>``
(absolute paths are honored as-is).
"""

import hashlib
import sys
from functools import partial
from pathlib import Path

import pandas as pd
import ray
from ase import Atoms
from bluephos.action import energy, geometry_energy
from bluephos.setup import tblite_setup
from bluephos.embed import read_mol2
from dplutils.cli import cli_run, get_argparser
from dplutils.pipeline import PipelineGraph
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task



# Python's built-in hash() is salted per interpreter run, so it would assign
# the same mol_id to different jobs on different invocations. blake2s is
# deterministic and fast; 64 bits is plenty of entropy for the modulus.
def hash_bucket(mol_id: str, njobs: int) -> int:
    digest = hashlib.blake2s(mol_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % njobs


def load_manifest(input_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(input_dir / "manifest.csv")
    missing = {"mol_id", "mol2_path", "formal_charge"} - set(df.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")
    df["mol2_path"] = df["mol2_path"].apply(
        lambda p: str(Path(p) if Path(p).is_absolute() else input_dir / p)
    )
    return df


def already_done(out_dir: Path) -> set:
    if not out_dir.exists():
        return set()
    seen: set = set()
    for p in out_dir.glob("*.parquet"):
        seen.update(pd.read_parquet(p, columns=["mol_id"])["mol_id"])
    return seen


def select_inputs(args) -> pd.DataFrame:
    df = load_manifest(args.input_dir)
    in_bucket = df["mol_id"].astype(str).apply(
        lambda m: hash_bucket(m, args.njobs) == args.jobnum
    )
    df = df[in_bucket]
    seen = already_done(Path(args.out_dir))
    return df[~df["mol_id"].isin(seen)].reset_index(drop=True)


def parse_args():
    ap = get_argparser()
    ap.add_argument("--input-dir", required=True, type=Path,
                    help="directory containing manifest.csv and mol2 files")
    ap.add_argument("--njobs", type=int, default=1,
                    help="total number of partitioned jobs (default 1 = no partitioning)")
    ap.add_argument("--jobnum", type=int, default=0,
                    help="this job's 0-indexed bucket (must satisfy 0 <= jobnum < njobs)")
    ap.add_argument("--list", action="store_true", dest="list_only",
                    help="print the rows this job would process and exit; don't run")
    args = ap.parse_args()
    if args.njobs < 1:
        ap.error("--njobs must be >= 1")
    if not (0 <= args.jobnum < args.njobs):
        ap.error(f"--jobnum must be in [0, {args.njobs})")
    return args


def main():
    args = parse_args()
    todo = select_inputs(args)

    if args.list_only:
        todo.to_csv(sys.stdout, index=False)
        return

    # Skip the expensive ray.init when there's nothing to do. --info still
    # works because cli_run prints pipeline info without needing the cluster.
    if len(todo) == 0 and not args.info:
        print("nothing to do (all rows for this job already in out-dir)", file=sys.stderr)
        return

    # Launch with `.venv/bin/python tblite_pipeline.py` (not `uv run`).
    # Ray's uv hook wraps every worker launch with `uv run --python ...` when a
    # parent process is `uv run`, adding seconds per worker. Running the driver
    # via the venv's python directly lets workers reuse sys.executable.
    #
    # object_store_memory: Ray defaults to ~30 % of system RAM; the pipeline
    # only passes small extxyz strings, and the default reservation triggers
    # OOM kills. include_dashboard=False: skips the dashboard process
    # (~100 MB RSS). runtime_env.working_dir: lets workers import the in-repo
    # `bluephos` package and resolve relative mol2 paths. excludes keeps the
    # upload small (the "result" symlink is the NixOS system closure).
    ray.init(
        object_store_memory=256 * 1024 * 1024,
        include_dashboard=False,
        runtime_env={
            "working_dir": ".",
            "excludes": ["result", "nixos.qcow2", "*.parquet"],
        },
    )

    ground_setup = partial(tblite_setup, 1)
    triplet_setup = partial(tblite_setup, 3)
    graph = PipelineGraph([
        embed_task(read_mol2, ("mol2_path", "mol_id", "formal_charge"), "initial_geom"),
        ase_task((triplet_setup, geometry_energy), "initial_geom",
                 ("triplet_geom", "triplet_energy"), num_cpus=24),
        ase_task((ground_setup, energy), "triplet_geom", "ground_energy", num_cpus=24),
    ])

    def todo_generator():
        for i in range(len(todo)):
            yield todo.iloc[[i]]

    executor = RayStreamGraphExecutor(graph, generator=todo_generator)
    cli_run(executor, args=args)


if __name__ == "__main__":
    main()
