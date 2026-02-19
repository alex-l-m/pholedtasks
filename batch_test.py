import pandas as pd
import ray
from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import embed_task, filter_task
from bluephos.embed import ligand2homoleptic
from bluephos.tasks.uma_energy import uma_energy_task

# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
cpu_batch_size = 32
# Larger batch size for GPU tasks
gpu_batch_size = 1024
graph = PipelineGraph([
    embed_task(ligand2homoleptic,
        ("ligand_SMILES", "isomer", "ligand_identifier"),
        "initial_geom", num_cpus=1, batch_size=cpu_batch_size),
    filter_task(lambda st: st == "ok", "initial_geom_status"),
    # UMA
    # Calculate gap directly from the initial geometry
    uma_energy_task(1, "initial_geom", "unoptimized_uma_ground_energy",
        num_cpus=1, num_gpus=1, batch_size=gpu_batch_size),
    uma_energy_task(3, "initial_geom", "unoptimized_uma_triplet_energy",
        num_cpus=1, num_gpus=1, batch_size=gpu_batch_size),
    ])

infile = 'combined_sorted_ligands.csv.gz'

ray_context = ray.init(
        address='local',
        num_cpus=12,
        num_gpus=1,
        include_dashboard=False,
)

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=cpu_batch_size)
)

cli.cli_run(executor)
