#!/bin/bash
#SBATCH --account=rrg-ovoznyy
#SBATCH --job-name=ir-ray
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --partition=debug
#SBATCH --time=01:00:00
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 orca/6.1.1
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

ray start --head --disable-usage-stats --num-cpus 192
python -u sp_test.py property_db.csv
