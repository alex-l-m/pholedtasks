from pathlib import Path

from functools import partial

import pandas as pd
import ray
from fairchem.core import pretrained_mlip

from dplutils import cli
from dplutils.pipeline import PipelineGraph, PipelineTask
from dplutils.pipeline.ray import RayStreamGraphExecutor

from geomscreen import embed_task, fairchem_task, start_fairchem_batch_server, threshold_task

from bluephos.action import energy, optimize_geometry
from bluephos.embed import ligand2homoleptic
from bluephos.setup import MODEL, uma_setup

# Adjustment: exp_emission = intercept + slope * opt_st_gap
intercept = 0.8793642628311716
slope = 0.5431927184560211

# Same adjustment but for the unoptimized results
unopt_intercept = 0.48455308732580143
unopt_slope = 0.6593477051199103

# Energy cutoffs for the fast and slow UMA filtering steps Based
# on preliminary testing, even if I set them the same, I should
# keep an acceptable fraction of the target molecules
loose_energy_cutoff = 2.8
energy_cutoff = 2.8

# Row batch size used by the dplutils pipeline tasks (and CSV chunk size).
B = 32

# Threads for ThreadPoolExecutor in the FAIRChem tasks
client_max_workers = 16


# Name of the Ray Serve deployment created by start_fairchem_batch_server().
SERVER_NAME = "predict-server"


def unopt_gap(df: pd.DataFrame) -> pd.DataFrame:
    unadjusted_gap = df["unoptimized_uma_triplet_energy"] - df["unoptimized_uma_ground_energy"]
    gap = unopt_intercept + unopt_slope * unadjusted_gap
    df["unoptimized_uma_gap"] = gap
    return df


unopt_gap_task = PipelineTask("unoptimized_uma_gap", unopt_gap, batch_size=B)


def opt_gap(df: pd.DataFrame) -> pd.DataFrame:
    unadjusted_gap = df["optimized_uma_triplet_energy"] - df["optimized_uma_ground_energy"]
    gap = intercept + slope * unadjusted_gap
    df["optimized_uma_gap"] = gap
    return df


opt_gap_task = PipelineTask("optimized_uma_gap", opt_gap, batch_size=B)


# - "ge" branch (keep_lower_than=False) continues the screening
# - "lt" branch captures filtered-out rows so they still get written out
unopt_ge = threshold_task("unoptimized_uma_gap", loose_energy_cutoff, keep_lower_than=False)
unopt_lt = threshold_task("unoptimized_uma_gap", loose_energy_cutoff, keep_lower_than=True)
opt_ge = threshold_task("optimized_uma_gap", energy_cutoff, keep_lower_than=False)
opt_lt = threshold_task("optimized_uma_gap", energy_cutoff, keep_lower_than=True)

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
        unopt_gap_task,
        unopt_ge,
        # Optimize in the triplet geometry to estimate a vertical excitation energy.
        fairchem_task(
            (partial(uma_setup, 3), optimize_geometry),
            "initial_geom",
            "uma_optimized_geom",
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
        fairchem_task(
            (partial(uma_setup, 3), energy),
            "uma_optimized_geom",
            "optimized_uma_triplet_energy",
            server=SERVER_NAME,
            client_max_workers=client_max_workers,
            num_cpus=1,
            num_gpus=0,
            batch_size=B,
        ),
        opt_gap_task,
        opt_ge,
    ]
)

# Keep filtered-out rows (low gap) as terminal branches.
graph.add_edge(unopt_gap_task, unopt_lt)
graph.add_edge(opt_gap_task, opt_lt)

infile = 'combined_sorted_ligands.csv.gz'

# Ray must be initialized before starting the Serve batch server.
ray.init(
    address='local',
    num_cpus=96,
    num_gpus=4,
    include_dashboard=False,
)

# Start the FAIRChem Ray Serve batch server once (reserves the GPU).
gpu_predict_unit = pretrained_mlip.get_predict_unit(MODEL, device="cuda")
start_fairchem_batch_server(
    gpu_predict_unit,
    server=SERVER_NAME,
    serve_cpus=8,
    serve_gpus=1,
    num_replicas=4,
    max_batch_size=512,
    batch_wait_timeout_s=0.1,
)

KEY_COLS = ["ligand_SMILES", "isomer", "ligand_identifier"]
OUTDIR = "."

def emitted_keys() -> set[tuple]:
    seen = set()
    for task in graph.sink_tasks:
        for path in Path(OUTDIR).glob(f"task={task.name}/*.parquet"):
            seen.update(pd.read_parquet(path, columns=KEY_COLS).itertuples(index=False, name=None))
    return seen


def unseen_input():
    seen = emitted_keys()
    for df in pd.read_csv(infile, chunksize=B):
        keep = [key not in seen for key in df[KEY_COLS].itertuples(index=False, name=None)]
        if any(keep):
            yield df.loc[keep].copy()


executor = RayStreamGraphExecutor(
    graph,
    generator=unseen_input,
)
cli.cli_run(executor)
