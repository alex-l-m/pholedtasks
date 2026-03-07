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
        'crystal_optimized_triplet_energy', 'embed_optimized_triplet_energy',
        'crystal_optimized_ground_energy', 'embed_optimized_ground_energy',
        'crystal_optimized_ground_energy_status', 'embed_optimized_ground_energy_status',
        'crystal_optimized_ground_energy_error', 'embed_optimized_ground_energy_error',
        ], engine='pyarrow') for inpath in inpaths).to_csv(outpath, index=False)
