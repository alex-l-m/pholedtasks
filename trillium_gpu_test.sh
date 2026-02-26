#!/bin/bash
#SBATCH --job-name=ir-ray
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --partition=debug
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cuda/12.6
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

python -u batch_test.py
