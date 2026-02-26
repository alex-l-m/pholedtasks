import os
from functools import partial
from glob import glob
import pandas as pd
import ray
from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import embed_task, fairchem_task
from bluephos.embed import ligand2homoleptic
from bluephos.action import energy
from bluephos.setup import get_uma_batcher, uma_setup

os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")

# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
cpu_batch_size = 1024
# Batch size for GPU
# Doesn't really matter that much because the FAIRChem batching server will
# aggregate anyway
gpu_batch_size = 1024
graph = PipelineGraph([
    embed_task(ligand2homoleptic,
        ("ligand_SMILES", "isomer", "ligand_identifier"),
        "initial_geom", num_cpus=1, batch_size=cpu_batch_size),
    # UMA
    # Calculate gap directly from the initial geometry
    # GPU count set to zero because the GPU is used for the batching server,
    # not the dplutils task
    fairchem_task(
        (partial(uma_setup, 1), energy),
        "initial_geom", "unoptimized_uma_ground_energy",
        batcher=get_uma_batcher,
        num_cpus=1, num_gpus=0, batch_size=gpu_batch_size),
    fairchem_task(
        (partial(uma_setup, 3), energy),
        "initial_geom", "unoptimized_uma_triplet_energy",
        batcher=get_uma_batcher,
        num_cpus=1, num_gpus=0, batch_size=gpu_batch_size),
    ])

infile = 'combined_sorted_ligands.csv.gz'

ray_context = ray.init(
        address='local',
        num_cpus=24,
        num_gpus=1,
        include_dashboard=False,
)

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=1024)
)

cli.cli_run(executor)
