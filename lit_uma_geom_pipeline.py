"""UMA-on-GPU pipeline for the literature OLED benchmark.

For each molecule in ``mol2/manifest.csv``, compute singlet (mult=1) and
triplet (mult=3) UMA energies at three geometries:

    1. crystal: as read from the .mol2 file
    2. ground:  optimize at mult=1 starting from the crystal
    3. triplet: optimize at mult=3 starting from the ground geometry

All ASE work runs through the FAIRChem UMA calculator, batched via a single
Ray Serve deployment that reserves all GPUs on the node.

The script takes no arguments and is hard-coded to read ``mol2/manifest.csv``
+ ``mol2/<basename>.mol2`` files (the layout produced by
``build_lit_manifest.py``).

Pipeline shape
--------------
Tasks are passed to ``PipelineGraph`` as a list, which makes
``networkx.path_graph`` connect them into a linear chain (see
``dplutils/pipeline/graph.py``). With one sink, ``PipelineExecutor.writeto``
emits flat ``<run_id>-<n>.parquet`` files (no ``task=`` hive partition), and
every parquet carries every column produced anywhere in the chain. Listing
order therefore matters: each task's ``incol`` must already have been written
by an earlier task in the list.

Output columns
--------------
The headline columns ``initial_geom``, ``triplet_geom``, ``triplet_energy``,
and ``ground_energy`` follow the convention ``physics_tocsv.R`` and
``physics_toxyz.R`` project to:

* ``initial_geom`` (+ ``initial_geom_status``) comes from the embed task.
* ``triplet_geom`` and ``triplet_energy`` are the two outputs of the mult=3
  optimization, so the status column is ``triplet_geom__triplet_energy_status``
  (joined with ``__`` by geomscreen for multi-output tasks).
* ``ground_energy`` is the mult=1 single-point energy *at* ``triplet_geom``,
  matching the vertical-excitation pattern used by ``dft_pipeline.py``.

The remaining four energies and the singlet-optimized geometry are emitted as
additional columns (``initial_geom_ground_energy``,
``initial_geom_triplet_energy``, ``ground_geom``, ``ground_geom_ground_energy``,
``ground_geom_triplet_energy``). ``physics_tocsv.R`` and ``physics_toxyz.R``
ignore them; downstream R scripts can pick them up by name.

Resource model
--------------
Assumes one Trillium GPU node (96 CPUs, 4 GPUs); see ``trillium_gpu_test.sh``
and ``batch_test.py`` for the same shape. The Ray Serve deployment takes all
four GPUs (4 replicas * 1 GPU + 8 CPUs each = 32 CPUs reserved), leaving
~64 CPUs for ``fairchem_task`` workers (each requests ``num_cpus=1``).
"""

import sys
from functools import partial
from pathlib import Path

import pandas as pd
import ray
from fairchem.core import pretrained_mlip

from dplutils import cli
from dplutils.pipeline import PipelineGraph
from dplutils.pipeline.ray import RayStreamGraphExecutor

from geomscreen import embed_task, fairchem_task, start_fairchem_batch_server

from bluephos.action import energy, geometry_energy
from bluephos.embed import read_mol2
from bluephos.setup import MODEL, uma_setup


INPUT_DIR = Path("mol2")

# Row batch size for the dplutils pipeline tasks.
B = 32

# Threads per worker for the ThreadPoolExecutor inside each fairchem_task.
# Matches batch_test.py.
CLIENT_MAX_WORKERS = 16

# Name of the Ray Serve deployment created by start_fairchem_batch_server.
SERVER_NAME = "predict-server"


def load_manifest() -> pd.DataFrame:
    """Read mol2/manifest.csv, resolve mol2 paths, normalize the charge column.

    The manifest convention from build_lit_manifest.py uses ``formal_charge``
    (matching dft_pipeline.py / tblite_pipeline.py); physics_tocsv.R projects
    to ``charge``. Rename here so the parquet carries the column under the
    name the R script expects, without changing the on-disk manifest format.
    """
    df = pd.read_csv(INPUT_DIR / "manifest.csv")
    df["mol2_path"] = df["mol2_path"].apply(
        lambda p: str(Path(p) if Path(p).is_absolute() else INPUT_DIR / p)
    )
    df = df.rename(columns={"formal_charge": "charge"})
    return df


def already_done(out_dir: Path) -> set:
    """mol_ids that have completed the full chain (= present in any parquet)."""
    if not out_dir.exists():
        return set()
    seen: set = set()
    for p in out_dir.glob("*.parquet"):
        seen.update(pd.read_parquet(p, columns=["mol_id"])["mol_id"])
    return seen


def build_graph() -> PipelineGraph:
    # Common kwargs for every fairchem_task. num_gpus=0 because the GPUs are
    # held by the Ray Serve deployment (fairchem_task asserts this).
    fc = dict(
        server=SERVER_NAME,
        client_max_workers=CLIENT_MAX_WORKERS,
        num_cpus=1,
        num_gpus=0,
        batch_size=B,
    )
    return PipelineGraph([
        # Crystal geometry from the .mol2 file.
        embed_task(
            read_mol2,
            ("mol2_path", "mol_id", "charge"),
            "initial_geom",
            num_cpus=1,
            batch_size=B,
        ),
        # Singlet and triplet energies at the crystal geometry.
        fairchem_task(
            (partial(uma_setup, 1), energy),
            "initial_geom", "initial_geom_ground_energy", **fc,
        ),
        fairchem_task(
            (partial(uma_setup, 3), energy),
            "initial_geom", "initial_geom_triplet_energy", **fc,
        ),
        # Ground-state geometry: mult=1 optimization from the crystal.
        fairchem_task(
            (partial(uma_setup, 1), geometry_energy),
            "initial_geom", ("ground_geom", "ground_geom_ground_energy"), **fc,
        ),
        # Triplet energy at the ground-state geometry.
        fairchem_task(
            (partial(uma_setup, 3), energy),
            "ground_geom", "ground_geom_triplet_energy", **fc,
        ),
        # Triplet-state geometry: mult=3 optimization from the ground geometry.
        # The output column names triplet_geom / triplet_energy are what
        # physics_toxyz.R / physics_tocsv.R project to.
        fairchem_task(
            (partial(uma_setup, 3), geometry_energy),
            "ground_geom", ("triplet_geom", "triplet_energy"), **fc,
        ),
        # Singlet energy at the triplet-state geometry. The column is named
        # ``ground_energy`` to match physics_tocsv.R's vertical-excitation
        # naming convention (singlet @ triplet-optimized geometry).
        fairchem_task(
            (partial(uma_setup, 1), energy),
            "triplet_geom", "ground_energy", **fc,
        ),
    ])


args = cli.get_argparser().parse_args()
graph = build_graph()

# --info just prints pipeline info; no cluster or GPU server needed.
if args.info:
    executor = RayStreamGraphExecutor(graph, generator=lambda: iter([]))
    cli.cli_run(executor, args=args)
    return

df = load_manifest()
seen = already_done(Path(args.out_dir))
todo = df[~df["mol_id"].isin(seen)].reset_index(drop=True)
if len(todo) == 0:
    print("nothing to do (all rows already in out-dir)", file=sys.stderr)
    return

# Single Trillium GPU node. Matches batch_test.py + trillium_gpu_test.sh.
ray.init(
    address="local",
    num_cpus=96,
    num_gpus=4,
    include_dashboard=False,
)

# Reserve all four GPUs for batched UMA inference. Each fairchem_task in
# the graph forwards its per-row predictions here.
gpu_predict_unit = pretrained_mlip.get_predict_unit(MODEL, device="cuda")
start_fairchem_batch_server(
    gpu_predict_unit,
    server=SERVER_NAME,
    serve_cpus=8,
    serve_gpus=1,
    num_replicas=4,
    max_batch_size=512,
    batch_wait_timeout_s=0.1,
)

def todo_generator():
    for start in range(0, len(todo), B):
        yield todo.iloc[start:start + B]

executor = RayStreamGraphExecutor(graph, generator=todo_generator)
cli.cli_run(executor, args=args)
