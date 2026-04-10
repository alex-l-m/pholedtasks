from glob import glob

from functools import partial

import pandas as pd
import ray
from fairchem.core import pretrained_mlip

from dplutils import cli
from dplutils.pipeline import PipelineGraph, PipelineTask
from dplutils.pipeline.ray import RayStreamGraphExecutor

from geomscreen import embed_task, fairchem_task, start_fairchem_batch_server

from bluephos.action import energy, geometry_energy
from bluephos.embed import ligand2homoleptic
from bluephos.setup import MODEL, uma_setup

# Row batch size used by the dplutils pipeline tasks (and CSV chunk size).
B = 32

# Threads for ThreadPoolExecutor in the FAIRChem tasks
client_max_workers = 16


# Name of the Ray Serve deployment created by start_fairchem_batch_server().
SERVER_NAME = "predict-server"


graph = PipelineGraph(
    [
        embed_task(
            ligand2homoleptic,
            ("ligand_SMILES", "isomer", "ligand_identifier"),
            "initial_geom",
            num_cpus=1,
            batch_size=B,
        ),
        # UMA (batched via Ray Serve)
        # Calculate gap directly from the initial geometry.
        # IMPORTANT: fairchem_task enforces num_gpus=0 because the GPU is
        # reserved by the Ray Serve batch server.
        fairchem_task(
            (partial(uma_setup, 1), energy),
            "initial_geom",
            "unoptimized_uma_ground_energy",
            server=SERVER_NAME,
            client_max_workers=client_max_workers,
            num_cpus=1,
            num_gpus=0,
            batch_size=B,
        ),
        fairchem_task(
            (partial(uma_setup, 3), energy),
            "initial_geom",
            "unoptimized_uma_triplet_energy",
            server=SERVER_NAME,
            client_max_workers=client_max_workers,
            num_cpus=1,
            num_gpus=0,
            batch_size=B,
        ),
        # Optimize in the triplet geometry to estimate a vertical excitation energy.
        fairchem_task(
            (partial(uma_setup, 3), geometry_energy),
            "initial_geom",
            ("uma_optimized_geom",
             "optimized_uma_triplet_energy"),
            server=SERVER_NAME,
            client_max_workers=client_max_workers,
            num_cpus=1,
            num_gpus=0,
            batch_size=B,
        ),
        fairchem_task(
            (partial(uma_setup, 1), energy),
            "uma_optimized_geom",
            "optimized_uma_ground_energy",
            server=SERVER_NAME,
            client_max_workers=client_max_workers,
            num_cpus=1,
            num_gpus=0,
            batch_size=B,
        ),
    ]
)

infile = 'combined_sorted_ligands.csv.gz'

ray.init(address="auto")

# Start the FAIRChem Ray Serve batch server once (reserves the GPU).
gpu_predict_unit = pretrained_mlip.get_predict_unit(MODEL, device="cuda")
start_fairchem_batch_server(
    gpu_predict_unit,
    server=SERVER_NAME,
    serve_cpus=8,
    serve_gpus=1,
    num_replicas=2*4,
    max_batch_size=512,
    batch_wait_timeout_s=0.01,
)

KEY_COLS = ["ligand_SMILES", "isomer", "ligand_identifier"]
OUTDIR = "."

def emitted_keys() -> set[tuple]:
    seen = set()
    paths = glob(f"*.parquet") + glob(f"*/*.parquet")
    for path in paths:
        seen.update(pd.read_parquet(path, columns=KEY_COLS).itertuples(index=False, name=None))
    return seen


def unseen_input():
    seen = emitted_keys()
    print(f"Already seen {len(seen)}")
    for df in pd.read_csv(infile, chunksize=B):
        keep = [key not in seen for key in df[KEY_COLS].itertuples(index=False, name=None)]
        if any(keep):
            yield df.loc[keep].copy()


executor = RayStreamGraphExecutor(
    graph,
    generator=unseen_input,
)
cli.cli_run(executor)
