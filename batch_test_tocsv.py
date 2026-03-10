'''Make a .csv file out of all of the parquets in the working directory'''

from glob import glob
import pandas as pd

inpaths = glob('*.parquet')
outpath = 'gpu-opt-pipeline-out.csv.gz'

pd.concat(pd.read_parquet(inpath, columns=['ligand_identifier', 'isomer', 'unoptimized_uma_ground_energy', 'unoptimized_uma_triplet_energy', 'optimized_uma_ground_energy', 'optimized_uma_triplet_energy'], engine='pyarrow') for inpath in inpaths).to_csv(outpath, index=False)
