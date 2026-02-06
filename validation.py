from functools import partial
import pandas as pd
import ray
from fairchem.core import pretrained_mlip, FAIRChemCalculator
from dplutils.pipeline import PipelineGraph
from dplutils.cli import cli_run
from dplutils.pipeline.ray import RayStreamGraphExecutor
from geomscreen import ase_task, embed_task
from bluephos.setup import uma_setup
from bluephos.action import energy
from bluephos.embed import read_mol2

# Load the pretrained model
ground_setup = partial(uma_setup, 1)
triplet_setup = partial(uma_setup, 3)

ray.init()

# Batch size for the fast tasks, to avoid execution being mostly task setup overhead
data_batch = 1000
# Batch size for tasks that take a few seconds
fast_compute_batch = 10
graph = PipelineGraph([
    embed_task(read_mol2, ["structure_path", "formal_charge"], "initial_geom", num_cpus=1, batch_size=data_batch),
    ase_task((ground_setup, energy), "initial_geom", "ground_energy", num_cpus=1, batch_size=fast_compute_batch),
    ase_task((triplet_setup, energy), "initial_geom", "triplet_energy", num_cpus=1, batch_size=fast_compute_batch),
    ])

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv("property_db.csv", chunksize=data_batch),
)

cli_run(executor)
