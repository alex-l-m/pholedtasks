#!/bin/bash
#SBATCH --account=rrg-ovoznyy
#SBATCH --job-name=dft-irppy3-scaling
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=24:00:00

# Runs scaling_pipeline.py on a single 192-core Trillium node. The manifest
# at irppy3_scaling/manifest.csv has one row per ORCA MPI rank count; rows'
# nprocs values sum to 192 so the whole node is in use, with several ORCA
# jobs of different sizes running concurrently.

module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 orca/6.1.1

source .venv/bin/activate

# BLAS thread-cap envs: ORCA spawns one MPI rank per CPU; without these the
# underlying BLAS would also thread, oversubscribing the node. Same set used
# by the other dft_*.sh scripts in this repo.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u dft_timing_calibration_pipeline.py \
  --input-dir irppy3_mol2 \
  --settings omol \
  -o dft_timing_calibration_out
