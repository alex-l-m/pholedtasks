from functools import partial
import pandas as pd
from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.setup import uma_setup, orca_energy_setup, orca_force_setup
from bluephos.action import energy, optimize_geometry, geometry_energy
from bluephos.embed import test_octahedral_embed

# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
B = 32
graph = PipelineGraph([
    embed_task(test_octahedral_embed, ("structure_path", "mol_id", "formal_charge"), "initial_geom", num_cpus=1, batch_size=B),
    # UMA
    # Calculate gap directly from the initial geometry
    ase_task((partial(uma_setup, 1), energy), "initial_geom", "unoptimized_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((partial(uma_setup, 3), energy), "initial_geom", "unoptimized_uma_triplet_energy", num_cpus=1, batch_size=B),
    # Optimize in the triplet geometry to estimate a vertical excitation energy
    ase_task((partial(uma_setup, 3), optimize_geometry), "initial_geom", "uma_optimized_geom", num_cpus=1, batch_size=1),
    ase_task((partial(uma_setup, 1), energy), "uma_optimized_geom", "optimized_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((partial(uma_setup, 3), energy), "uma_optimized_geom", "optimized_uma_triplet_energy", num_cpus=1, batch_size=B),
    ])

infile = 'tris_bidentate.csv'

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=B),
)

cli.cli_run(executor)
