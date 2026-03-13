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

# Optional for commands run directly in this batch script.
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

srun --export=ALL --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
  bash -c '
    set -euo pipefail

    # This is the important part: activate the same venv again on each task.
    source "$SLURM_SUBMIT_DIR/.venv/bin/activate"

    # Keep Ray off /tmp/ray.
    node_tmp="${SLURM_TMPDIR:-/scratch/$USER/ray/$SLURM_JOB_ID/$SLURMD_NODENAME}"
    mkdir -p "$node_tmp"

    echo "== $SLURMD_NODENAME =="
    echo "ray path: $(which ray)"
    ray --version
    python -c "import ray; print(\"python ray:\", ray.__version__)"

    exec ray symmetric-run \
      --address "$RAY_ADDRESS" \
      --min-nodes "$SLURM_JOB_NUM_NODES" \
      --num-cpus "$CPUS_PER_NODE" \
      --num-gpus "$GPUS_PER_NODE" \
      --temp-dir "$node_tmp" \
      -- \
      python -u "$SLURM_SUBMIT_DIR/screen.py"
  '