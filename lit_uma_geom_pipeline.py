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
"""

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

# Threads per worker for the ThreadPoolExecutor inside each fairchem_task.
# Matches batch_test.py.
CLIENT_MAX_WORKERS = 16

# Name of the Ray Serve deployment created by start_fairchem_batch_server.
SERVER_NAME = "predict-server"


# Read mol2/manifest.csv
df = pd.read_csv(INPUT_DIR / "manifest.csv")
df["mol2_path"] = df["mol2_path"].apply(
    lambda p: INPUT_DIR / p
)


graph = PipelineGraph([
    # Crystal geometry from the .mol2 file.
    embed_task(
        read_mol2,
        ("mol2_path", "mol_id", "charge"),
        "crystal_geom",
        num_cpus=1,
    ),
    # Singlet and triplet energies at the crystal geometry.
    fairchem_task(
        (partial(uma_setup, 1), energy),
        "crystal_geom", "crystal_geom_ground_energy",
        server=SERVER_NAME,
        client_max_workers=CLIENT_MAX_WORKERS,
        num_cpus=1,
        num_gpus=0,
    ),
    fairchem_task(
        (partial(uma_setup, 3), energy),
        "crystal_geom", "crystal_geom_triplet_energy",
        server=SERVER_NAME,
        client_max_workers=CLIENT_MAX_WORKERS,
        num_cpus=1,
        num_gpus=0,
    ),
    # Ground-state geometry: mult=1 optimization from the crystal.
    fairchem_task(
        (partial(uma_setup, 1), geometry_energy),
        "crystal_geom", ("ground_geom", "ground_geom_ground_energy"),
        server=SERVER_NAME,
        client_max_workers=CLIENT_MAX_WORKERS,
        num_cpus=1,
        num_gpus=0,
    ),
    # Triplet energy at the ground-state geometry.
    fairchem_task(
        (partial(uma_setup, 3), energy),
        "ground_geom", "ground_geom_triplet_energy",
        server=SERVER_NAME,
        client_max_workers=CLIENT_MAX_WORKERS,
        num_cpus=1,
        num_gpus=0,
    ),
    # Triplet-state geometry: mult=3 optimization from the ground geometry.
    fairchem_task(
        (partial(uma_setup, 3), geometry_energy),
        "ground_geom", ("triplet_geom", "triplet_geom_triplet_energy"),
        server=SERVER_NAME,
        client_max_workers=CLIENT_MAX_WORKERS,
        num_cpus=1,
        num_gpus=0,
    ),
    # Singlet energy at the triplet-state geometry.
    fairchem_task(
        (partial(uma_setup, 1), energy),
        "triplet_geom", "triplet_geom_ground_energy",
        server=SERVER_NAME,
        client_max_workers=CLIENT_MAX_WORKERS,
        num_cpus=1,
        num_gpus=0,
    ),
])


# Single Trillium GPU node. Matches batch_test.py + trillium_gpu_test.sh.
ray.init(
    address="local",
    num_cpus=96,
    num_gpus=4,
    include_dashboard=False,
)

# Reserve all four GPUs for batched UMA inference. Each fairchem_task in
# the graph forwards its per-row predictions here.
start_fairchem_batch_server(
    pretrained_mlip.get_predict_unit(MODEL, device="cuda"),
    server=SERVER_NAME,
    serve_cpus=8,
    serve_gpus=1,
    num_replicas=4,
    max_batch_size=512,
    batch_wait_timeout_s=0.1,
)

cli.cli_run(RayStreamGraphExecutor(graph, generator=lambda: (df.iloc[[i]] for i in range(len(df)))))
