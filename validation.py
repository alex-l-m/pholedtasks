from functools import partial
import pandas as pd
import ray
from fairchem.core import pretrained_mlip, FAIRChemCalculator
from dplutils.pipeline import PipelineGraph
from dplutils import cli
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.setup import uma_setup
from bluephos.action import energy, optimize_geometry
from bluephos.embed import read_mol2

# Load the pretrained model
ground_setup = partial(uma_setup, 1)
triplet_setup = partial(uma_setup, 3)

# Batch size for the fast tasks, to avoid execution being mostly task setup overhead
B = 32
graph = PipelineGraph([
    embed_task(read_mol2, ("structure_path", "mol_id", "formal_charge"), "initial_geom", num_cpus=1, batch_size=B),
    # UMA
    # Calculate gap directly from the initial geometry
    ase_task((ground_setup, energy), "initial_geom", "unoptimized_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((triplet_setup, energy), "initial_geom", "unoptimized_uma_triplet_energy", num_cpus=1, batch_size=B),
    # Optimize in the triplet geometry to estimate a vertical excitation energy
    ase_task((triplet_setup, optimize_geometry), "initial_geom", "uma_optimized_geom", num_cpus=1, batch_size=1),
    ase_task((ground_setup, energy), "uma_optimized_geom", "optimized_uma_ground_energy", num_cpus=1, batch_size=B),
    ase_task((triplet_setup, energy), "uma_optimized_geom", "optimized_uma_triplet_energy", num_cpus=1, batch_size=B),
    ])

ap = cli.get_argparser()
ap.add_argument("infile", help="Input CSV file")
args = ap.parse_args()
infile = args.infile

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv(infile, chunksize=B),
)

cli.cli_run(executor, args)
