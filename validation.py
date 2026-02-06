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
B = 32
graph = PipelineGraph([
    embed_task(read_mol2, ("structure_path", "mol_id", "formal_charge"), "initial_geom", num_cpus=1, batch_size=B),
    ase_task((ground_setup, energy), "initial_geom", "ground_energy", num_cpus=1, batch_size=B),
    ase_task((triplet_setup, energy), "initial_geom", "triplet_energy", num_cpus=1, batch_size=B),
    ])

executor = RayStreamGraphExecutor(graph,
        generator=lambda: pd.read_csv("property_db.csv", chunksize=B),
)

cli_run(executor)
