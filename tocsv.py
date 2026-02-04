'''Make a .csv file out of all of the parquets in the working directory'''

from glob import glob
import pandas as pd

inpaths = glob('*.parquet')

pd.concat(pd.read_parquet(inpath) for inpath in inpaths).to_csv('out.csv', index=False)
