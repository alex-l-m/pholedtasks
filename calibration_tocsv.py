'''Make a .csv file out of all of the parquets in the working directory'''

from glob import glob
import pandas as pd

inpaths = glob('*.parquet')
outpath = 'lit-calibration-pipeline-out.csv.gz'
pd.concat(pd.read_parquet(inpath, columns=['mol_id', 'isomer',
        'crystal_geom_status', 'embed_geom_status',
        'crystal_geom_error', 'embed_geom_error',
        'unoptimized_embed_uma_ground_energy', 'unoptimized_embed_uma_triplet_energy',
        'unoptimized_embed_uma_ground_energy_status', 'unoptimized_embed_uma_triplet_energy_status',
        'unoptimized_embed_uma_ground_energy_error', 'unoptimized_embed_uma_triplet_energy_error',
        'unoptimized_crystal_uma_ground_energy', 'unoptimized_crystal_uma_triplet_energy',
        'unoptimized_crystal_uma_ground_energy_status', 'unoptimized_crystal_uma_triplet_energy_status',
        'unoptimized_crystal_uma_ground_energy_error', 'unoptimized_crystal_uma_triplet_energy_error',
        'optimized_crystal_uma_triplet_energy', 'optimized_embed_uma_triplet_energy',
        'optimized_crystal_uma_ground_energy', 'optimized_embed_uma_ground_energy',
        'optimized_crystal_uma_ground_energy_status', 'optimized_embed_uma_ground_energy_status',
        'optimized_crystal_uma_ground_energy_error', 'optimized_embed_uma_ground_energy_error',
        ], engine='pyarrow') for inpath in inpaths).to_csv(outpath, index=False)
