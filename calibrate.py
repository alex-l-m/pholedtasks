from functools import partial
import pandas as pd
from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.setup import uma_cpu_setup
from bluephos.action import energy, geometry_energy
from bluephos.embed import test_octahedral_embed, read_mol2

# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
B = 32
graph = PipelineGraph([
    embed_task(read_mol2, ("structure_path", "mol_id", "formal_charge"), "crystal_geom", num_cpus=1, batch_size=B),
    embed_task(test_octahedral_embed, ("structure_path", "mol_id", "formal_charge", "isomer"), "embed_geom", num_cpus=1, batch_size=B),
    # UMA
    # Calculate gap directly from the crystal geometry
    ase_task((partial(uma_cpu_setup, 1), energy), "crystal_geom", "unoptimized_crystal_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((partial(uma_cpu_setup, 3), energy), "crystal_geom", "unoptimized_crystal_uma_triplet_energy", num_cpus=1, batch_size=B),
    # Calculate gap directly from the generated geometry
    ase_task((partial(uma_cpu_setup, 1), energy), "embed_geom", "unoptimized_embed_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((partial(uma_cpu_setup, 3), energy), "embed_geom", "unoptimized_embed_uma_triplet_energy", num_cpus=1, batch_size=B),
    # Optimize in the triplet geometry to estimate a vertical excitation energy
    ase_task((partial(uma_cpu_setup, 3), geometry_energy), "crystal_geom", ("optimized_crystal_geom", "optimized_crystal_uma_triplet_energy"), num_cpus=8, batch_size=1),
    ase_task((partial(uma_cpu_setup, 3), geometry_energy), "embed_geom", ("optimized_embed_geom", "optimized_embed_uma_triplet_energy"), num_cpus=8, batch_size=1),
    ase_task((partial(uma_cpu_setup, 1), energy), "optimized_crystal_geom", "optimized_crystal_uma_ground_energy", num_cpus=8, batch_size=B),
    ase_task((partial(uma_cpu_setup, 1), energy), "optimized_embed_geom", "optimized_embed_uma_ground_energy", num_cpus=8, batch_size=B),
    ])

infile = 'isomer_test_table.csv'

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=B),
)

cli.cli_run(executor)
