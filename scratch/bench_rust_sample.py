"""Read-only benchmark: pandas vs (unavailable) polars on 4 pixel CSVs + sequence build.
Does not touch production code. polars/maturin are NOT installed in geo env;
this script only measures the current pandas path and reports install commands."""
import sys, time, glob, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
sys.path.insert(0, str(ROOT / "scratch"))
import train_real_pinn as trp

PIXEL_DIR = ROOT / "scratch/results/local_run/pixel_timeseries"
TENSOR = ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"

files = sorted(glob.glob(str(PIXEL_DIR / "*.csv")))[:4]  # 2 fields x L30+S30
print("sample files:", [os.path.basename(f) for f in files])

# ---- pandas read timing ----
t0 = time.time()
dfs = []
for fp in files:
    df = pd.read_csv(fp, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    dfs.append(df)
t_read = time.time() - t0
all_df = pd.concat(dfs, ignore_index=True)
n_rows = len(all_df)
print(f"pandas read 4 files: {t_read:.3f}s, rows={n_rows}")
for f, d in zip(files, dfs):
    field = os.path.basename(f).split("_")[1]
    med = float(d["NDVI"].median())
    print(f"  {os.path.basename(f)}: rows={len(d)} median_NDVI={med:.6f}")

# ---- sequence build timing (1 field, all its pixels) ----
subsets = trp.load_pixel_subset(n_fields=1, n_pixels_per_field=None, max_dates=None)
# limit to 4 files worth by using load on first field only
t0 = time.time()
seqs = trp.build_sequences(subsets, L=15)
t_build = time.time() - t0
print(f"build_sequences 1 field: {t_build:.3f}s, sequences={len(seqs)}")
if seqs:
    print("sample X shape:", seqs[0]["X"].shape, "y len:", len(seqs[0]["y_ndvi"]))

print("\nInstall commands (not run):")
print("  /home/mahdi/micromamba/envs/geo/bin/pip install polars  (or micromamba install -c conda-forge polars)")
print("  /home/mahdi/micromamba/envs/geo/bin/pip install maturin")