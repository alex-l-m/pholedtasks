#!/bin/bash
#SBATCH --account=rrg-ovoznyy
#SBATCH --job-name=lit-uma-geom
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --partition=debug
#SBATCH --time=00:30:00

module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cuda/12.6 r/4.5.0

source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

# Don't use GPU for Sella, to keep things simple
export SELLA_DISABLE_GPU=1

# Set Sella cache, since the default is in the home directory, which seems not
# to be writable from the login node
export JAX_COMPILATION_CACHE_DIR=/scratch/alexlm/sella_cache

python build_lit_manifest.py

# This pipeline is meant to run in a single job without restarting
# Therefore, delete output from any previous run
rm -rf lit_uma_geom

python -u lit_uma_geom_pipeline.py -o lit_uma_geom

Rscript lit_uma_geom_tocsv.R lit_uma_geom
Rscript lit_uma_geom_toxyz.R lit_uma_geom
