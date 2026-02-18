import pandas as pd
from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import embed_task
from bluephos.embed import ligand2homoleptic
from bluephos.tasks.uma_energy import uma_energy_task

B = 1000
# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
graph = PipelineGraph([
    embed_task(ligand2homoleptic, ("ligand_SMILES", "isomer", "ligand_identifier"), "initial_geom", num_cpus=1, batch_size=B),
    # UMA
    # Calculate gap directly from the initial geometry
    uma_energy_task(1, "initial_geom", "unoptimized_uma_ground_energy", num_cpus=1, num_gpus=1, batch_size=B),
    uma_energy_task(3, "initial_geom", "unoptimized_uma_triplet_energy", num_cpus=1, num_gpus=1, batch_size=B),
    ])

infile = 'combined_sorted_ligands.csv.gz'

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=B),
)

cli.cli_run(executor)
