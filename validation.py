from functools import partial
import pandas as pd
from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.setup import uma_setup, orca_energy_setup, orca_force_setup
from bluephos.action import energy, optimize_geometry, geometry_energy
from bluephos.embed import read_mol2

# Batch size for the fast tasks, to avoid execution being mostly
# task setup overhead
B = 32
graph = PipelineGraph([
    embed_task(read_mol2, ("structure_path", "mol_id", "formal_charge"), "initial_geom", num_cpus=1, batch_size=B),
    # UMA
    # Calculate gap directly from the initial geometry
    ase_task((partial(uma_setup, 1), energy), "initial_geom", "unoptimized_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((partial(uma_setup, 3), energy), "initial_geom", "unoptimized_uma_triplet_energy", num_cpus=1, batch_size=B),
    # Optimize in the triplet geometry to estimate a vertical excitation energy
    ase_task((partial(uma_setup, 3), optimize_geometry), "initial_geom", "uma_optimized_geom", num_cpus=1, batch_size=1),
    ase_task((partial(uma_setup, 1), energy), "uma_optimized_geom", "optimized_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((partial(uma_setup, 3), energy), "uma_optimized_geom", "optimized_uma_triplet_energy", num_cpus=1, batch_size=B),
    # ORCA
    # Calculate gap from the UMA triplet geometry
    ase_task((partial(orca_energy_setup, "unopt", 1), energy), "uma_optimized_geom", "uma_geom_orca_ground_energy", num_cpus=24, batch_size=1),
    ase_task((partial(orca_energy_setup, "unopt", 3), energy), "uma_optimized_geom", "uma_geom_orca_triplet_energy", num_cpus=24, batch_size=1),
    # Triplet geometry and gap
    ase_task((partial(orca_force_setup, "optimize", 3), geometry_energy), "uma_optimized_geom", ("orca_optimized_geom", "optimized_orca_triplet_energy"), num_cpus=24, batch_size=1),
    ase_task((partial(orca_energy_setup, "opt", 1), energy), "orca_optimized_geom", "optimized_orca_ground_energy", num_cpus=24, batch_size=1),
    ase_task((partial(orca_energy_setup, "opt", 3), energy), "orca_optimized_geom", "optimized_orca_triplet_energy", num_cpus=24, batch_size=1),
    ])

ap = cli.get_argparser()
ap.add_argument("infile", help="Input CSV file")
args = ap.parse_args()
infile = args.infile

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=B),
)

cli.cli_run(executor, args)
