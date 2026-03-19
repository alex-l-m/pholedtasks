#!/bin/bash
#SBATCH --job-name=ir-ray
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --partition=debug

set -euo pipefail

module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cuda/12.6

source "$SLURM_SUBMIT_DIR/.venv/bin/activate"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

CPUS_PER_NODE=96
GPUS_PER_NODE=4
export CPUS_PER_NODE GPUS_PER_NODE

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head_node="${nodes[0]}"
port=6379
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
ip_head="${head_node_ip}:${port}"
export RAY_ADDRESS="$ip_head"

echo "Nodes: ${nodes[*]}"
echo "Head: $head_node"
echo "ip_head: $ip_head"
echo "CPUS_PER_NODE: $CPUS_PER_NODE"

export RAY_TMP_DIR="${SLURM_TMPDIR:-/scratch/$USER/ray/$SLURM_JOB_ID}"
mkdir -p "$RAY_TMP_DIR"

srun --export=ALL --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
  bash -c '
    set -euo pipefail
    source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
    mkdir -p "$RAY_TMP_DIR"

    exec ray symmetric-run \
      --address "$RAY_ADDRESS" \
      --min-nodes "$SLURM_JOB_NUM_NODES" \
      --num-cpus "$CPUS_PER_NODE" \
      --num-gpus "$GPUS_PER_NODE" \
      --temp-dir "$RAY_TMP_DIR" \
      -- \
      python -u "$SLURM_SUBMIT_DIR/nofilter.py"
  '
