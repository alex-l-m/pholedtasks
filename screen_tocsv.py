'''Make a .csv file out of all of the screen.py parquets in the working directory'''

from glob import glob
import pandas as pd

inpaths = glob('task=*/*.parquet')
outpath = 'gpu-screen-pipeline-out.csv.gz'

cols = [
    'ligand_SMILES',
    'ligand_identifier',
    'isomer',
    'unoptimized_uma_ground_energy',
    'unoptimized_uma_triplet_energy',
    'unoptimized_uma_gap',
    'optimized_uma_ground_energy',
    'optimized_uma_triplet_energy',
    'optimized_uma_gap',
]

pd.concat(
    pd.read_parquet(inpath, columns=cols, engine='pyarrow')
    for inpath in inpaths
).to_csv(outpath, index=False)
