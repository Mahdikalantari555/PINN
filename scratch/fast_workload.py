"""Limited repeatable workload for fast-anything scan: read pixel CSVs + build sequences."""
import sys, glob, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
sys.path.insert(0, str(ROOT / "scratch"))
import train_real_pinn as trp

PIXEL_DIR = ROOT / "scratch/results/local_run/pixel_timeseries"
TENSOR = ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"

def main():
    # Read a bounded sample: 2 fields x L30+S30 = 4 files
    files = sorted(glob.glob(str(PIXEL_DIR / "*.csv")))[:4]
    dfs = []
    for fp in files:
        df = pd.read_csv(fp, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    print(f"read {len(files)} files, rows={len(all_df)}")

    # Build sequences for 1 field, few pixels (the slow path in train_real_pinn)
    subsets = trp.load_pixel_subset(n_fields=1, n_pixels_per_field=3, max_dates=60)
    seqs = trp.build_sequences(subsets, L=15)
    print(f"sequences={len(seqs)}")

if __name__ == "__main__":
    main()
