#!/bin/bash
#SBATCH --job-name=ir-ray
#SBATCH --nodes=1
#SBATCH --gpus=h100:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=1
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

ray start --head --disable-usage-stats --num-cpus 12 --num-gpus 1
python -u batch_test.py
