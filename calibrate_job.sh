#!/bin/bash
#SBATCH --account=rrg-ovoznyy
#SBATCH --job-name=ir-ray-calibrate
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --partition=debug
#SBATCH --time=00:30:00

module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 orca/6.1.1

source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Ray docs suggest explicitly specifying resources to avoid Ray using more than SLURM gave you.
CPUS_PER_NODE=192
GPUS_PER_NODE=0

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "Nodes: $nodes"
head_node="${nodes[0]}"
port=6379
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
ip_head="${head_node_ip}:${port}"
echo "Head: ${head_node}"
echo "ip_head: ${ip_head}"
echo "CPUS_PER_NODE: ${CPUS_PER_NODE}"

# Run Ray on all nodes + run python only on the head node.
# Use python -u to avoid buffered stdout weirdness under Slurm.
srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
  ray symmetric-run \
    --address "$ip_head" \
    --min-nodes "$SLURM_JOB_NUM_NODES" \
    --num-cpus "$CPUS_PER_NODE" \
    --num-gpus "$GPUS_PER_NODE" \
    -- \
    python -u calibrate.py
