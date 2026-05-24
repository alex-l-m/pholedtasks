#!/bin/bash
#SBATCH --account=rrg-ovoznyy
#SBATCH --job-name=dft-irppy3-scaling
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --partition=debug
#SBATCH --time=01:00:00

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

# Disable UCX's diagnostic VFS-fuse helper thread. In the OpenMPI 4.1.5 +
# UCX 1.14.1 stack on Trillium, that thread calls getpwuid() via nss_sss
# and segfaults under the concurrent forks of many ORCA MPI ranks (see
# ucs_vfs_fuse_thread_func -> ucs_vfs_sock_get_address in the .err files
# from prior runs). VFS is only a diagnostic socket under /tmp/ucx; turning
# it off has no impact on MPI performance.
export UCX_VFS_ENABLE=n

python -u dft_timing_calibration_pipeline.py \
  --input-dir irppy3_mol2 \
  --settings fast \
  -o dft_timing_calibration
