#!/bin/bash
#SBATCH --account=rrg-ovoznyy
#SBATCH --job-name=ir-ray
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --partition=debug
#SBATCH --time=01:00:00
module load StdEnv/2023 gcc/12.3 orca/6.1.1
source .venv/bin/activate
ray start --head --disable-usage-stats --num-cpus 192
python validation.py finished_uma.csv
