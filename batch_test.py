"""GPU batch test for UMA inference via geomscreen's Ray Serve batch server.

This script is intended to run on a *single node with one GPU* (e.g. Trillium).

New geomscreen API (batched)
----------------------------
The newer `geomscreen.fairchem_task` no longer takes a `batcher=` argument.
Instead:

1) Start a Ray Serve batching server once (driver-side) using
   `geomscreen.start_fairchem_batch_server(...)`. This reserves the GPU.
2) Use `geomscreen.fairchem_task(..., validator=..., server=...)` for pipeline
   tasks. These tasks connect to the Serve app and feed it batched requests.
"""

from functools import lru_cache, partial

import pandas as pd
import ray
from fairchem.core import pretrained_mlip

from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor

from geomscreen import embed_task, fairchem_task, start_fairchem_batch_server

from bluephos.embed import ligand2homoleptic
from bluephos.action import energy
from bluephos.setup import uma_setup

MODEL = "uma-s-1p1"


@lru_cache(maxsize=1)
def get_validator_predict_unit():
    """Local CPU predict unit used only for FAIRChem's validation.

    All *inference* runs through the Ray Serve batch server (GPU).
    """
    return pretrained_mlip.get_predict_unit(MODEL, device="cpu")

# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
cpu_batch_size = 1024
# Batch size for GPU-side tasks.
# This mainly controls Ray task granularity; the Serve batch server aggregates
# per-row inference calls across workers.
gpu_batch_size = 1024

SERVER_NAME = "predict-server"

graph = PipelineGraph([
    embed_task(ligand2homoleptic,
        ("ligand_SMILES", "isomer", "ligand_identifier"),
        "initial_geom", num_cpus=1, batch_size=cpu_batch_size),
    # UMA
    # Calculate gap directly from the initial geometry
    # IMPORTANT: `fairchem_task` must use num_gpus=0 because the GPU is reserved
    # by the Ray Serve batching server.
    fairchem_task(
        (partial(uma_setup, 1), energy),
        "initial_geom", "unoptimized_uma_ground_energy",
        validator=get_validator_predict_unit,
        server=SERVER_NAME,
        # Bound per-worker concurrency feeding the batch server.
        # Default is min(os.cpu_count(), 16); on shared nodes that can oversubscribe.
        client_max_workers=8,
        num_cpus=1, num_gpus=0, batch_size=gpu_batch_size),
    fairchem_task(
        (partial(uma_setup, 3), energy),
        "initial_geom", "unoptimized_uma_triplet_energy",
        validator=get_validator_predict_unit,
        server=SERVER_NAME,
        client_max_workers=8,
        num_cpus=1, num_gpus=0, batch_size=gpu_batch_size),
    ])

infile = 'combined_sorted_ligands.csv.gz'

ray_context = ray.init(
        address='local',
        num_cpus=24,
        num_gpus=1,
        include_dashboard=False,
)

# Start the FAIRChem Ray Serve batch server once (reserves the GPU).
gpu_predict_unit = pretrained_mlip.get_predict_unit(MODEL, device="cuda")
start_fairchem_batch_server(
    gpu_predict_unit,
    server=SERVER_NAME,
    serve_cpus=8,
    serve_gpus=1,
    max_batch_size=512,
    batch_wait_timeout_s=0.1,
)

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=1024)
)

cli.cli_run(executor)
