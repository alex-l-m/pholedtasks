from functools import partial
import pandas as pd
from dplutils.pipeline import PipelineTask, PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import fairchem_task, embed_task, threshold_task
from bluephos.setup import uma_batch_setup, get_uma_batcher
from bluephos.action import energy, optimize_geometry, geometry_energy
from bluephos.embed import ligand2homoleptic

# Adjustment: exp_emission = 0.919066657989799 + 0.516870287753789 * opt_st_gap
intercept = 0.919066657989799
slope = 0.516870287753789
loose_energy_cutoff = 2.4
energy_cutoff = 2.8
B = 256
def unopt_gap(df: pd.DataFrame) -> pd.DataFrame:
    unadjusted_gap = df["unoptimized_uma_triplet_energy"] - df["unoptimized_uma_ground_energy"]
    gap = intercept + slope * unadjusted_gap
    df["unoptimized_uma_gap"] = gap
    return df
unopt_gap_task = PipelineTask("unoptimized_uma_gap", unopt_gap, batch_size=B)
def opt_gap(df: pd.DataFrame) -> pd.DataFrame:
    unadjusted_gap = df["optimized_uma_triplet_energy"] - df["optimized_uma_ground_energy"]
    gap = intercept + slope * unadjusted_gap
    df["optimized_uma_gap"] = gap
    return df
opt_gap_task = PipelineTask("optimized_uma_gap", opt_gap, batch_size=B)
# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
graph = PipelineGraph([
    embed_task(ligand2homoleptic, ("ligand_SMILES", "isomer", "ligand_identifier"), "initial_geom", num_cpus=1, batch_size=B),
    # UMA
    # Calculate gap directly from the initial geometry
    fairchem_task((partial(uma_batch_setup, 1), energy), "initial_geom", "unoptimized_uma_ground_energy", num_cpus=4, num_gpus=1, batch_size=B, batcher=get_uma_batcher),
    fairchem_task((partial(uma_batch_setup, 3), energy), "initial_geom", "unoptimized_uma_triplet_energy", num_cpus=4, num_gpus=1, batch_size=B, batcher=get_uma_batcher),
    unopt_gap_task,
    threshold_task("unoptimized_uma_gap", loose_energy_cutoff, keep_lower_than=False),
    # Optimize in the triplet geometry to estimate a vertical excitation energy
    fairchem_task((partial(uma_batch_setup, 3), optimize_geometry), "initial_geom", "uma_optimized_geom", num_cpus=4, num_gpus=1, batch_size=B, batcher=get_uma_batcher),
    fairchem_task((partial(uma_batch_setup, 1), energy), "uma_optimized_geom", "optimized_uma_ground_energy", num_cpus=4, num_gpus=1, batch_size=B, batcher=get_uma_batcher),
    fairchem_task((partial(uma_batch_setup, 3), energy), "uma_optimized_geom", "optimized_uma_triplet_energy", num_cpus=4, num_gpus=1, batch_size=B, batcher=get_uma_batcher),
    opt_gap_task,
    threshold_task("optimized_uma_gap", energy_cutoff, keep_lower_than=False),
    ])

graph.add_edge(unopt_gap_task, threshold_task("unoptimized_uma_gap", loose_energy_cutoff, keep_lower_than=True))
graph.add_edge(opt_gap_task, threshold_task("optimized_uma_gap", energy_cutoff, keep_lower_than=True))

infile = 'combined_sorted_ligands.csv.gz'

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=B),
)

cli.cli_run(executor)
