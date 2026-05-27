"""Generate N Trillium CPU submit scripts for the literature benchmark
database, dividing the work via dft_pipeline.py's ``--njobs N --jobnum i``
hash partitioning.

Usage:
    .venv/bin/python gen_lit_batch.py 10
    .venv/bin/python gen_lit_batch.py 100

Each generated script claims a whole 192-core node and runs ORCA jobs at
``--nprocs 24``, so up to 8 molecules from its bucket are in flight at once.
Outputs go to ``dft_lit_out/`` (shared across all jobs) -- dft_pipeline.py's
restart logic uses the parquet ``mol_id`` column to skip work already done,
so resubmitting a failed bucket is safe.
"""

import argparse
from pathlib import Path

TEMPLATE = """\
#!/bin/bash
#SBATCH --account=rrg-ovoznyy
#SBATCH --job-name=dft-lit-{jobnum:0{pad}d}of{njobs}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=24:00:00

module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 orca/6.1.1

source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u dft_pipeline.py \\
  --input-dir lit_uma_geom-out-xyz \\
  --settings omol \\
  --nprocs 24 \\
  --njobs {njobs} \\
  --jobnum {jobnum} \\
  -o dft_lit_out
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("njobs", type=int,
                    help="number of submit scripts to generate (passed as "
                         "--njobs to dft_pipeline.py; jobnum will range "
                         "0..njobs-1)")
    ap.add_argument("--out-dir", type=Path, default=Path("lit_submit"),
                    help="where to write the submit scripts "
                         "(default: ./lit_submit)")
    args = ap.parse_args()
    if args.njobs < 1:
        ap.error("njobs must be >= 1")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pad = len(str(args.njobs - 1)) if args.njobs > 1 else 1
    for j in range(args.njobs):
        path = args.out_dir / f"dft_lit_{j:0{pad}d}of{args.njobs}.sh"
        path.write_text(TEMPLATE.format(njobs=args.njobs, jobnum=j, pad=pad))
        path.chmod(0o755)
    print(f"wrote {args.njobs} script(s) to {args.out_dir}/")


if __name__ == "__main__":
    main()
