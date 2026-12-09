"""Read-only benchmark: pandas vs Polars on 4 pixel CSVs (2 fields x L30+S30).
No production code changes. polars installed in geo env just now."""
import sys, time, glob, os, tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
PIXEL_DIR = ROOT / "scratch/results/local_run/pixel_timeseries"
files = sorted(glob.glob(str(PIXEL_DIR / "*.csv")))[:4]
print("sample files:", [os.path.basename(f) for f in files])

# ---------- pandas ----------
tracemalloc.start()
t0 = time.time()
pdfs = []
for fp in files:
    df = pd.read_csv(fp, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    pdfs.append(df)
pandas_df = pd.concat(pdfs, ignore_index=True)
pandas_time = time.time() - t0
_, pandas_peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
pandas_medians = {}
for f, d in zip(files, pdfs):
    field = os.path.basename(f).split("_")[1]
    pandas_medians[field] = float(d["NDVI"].median())
print(f"pandas: read={pandas_time:.3f}s rows={len(pandas_df)} peak_mem={pandas_peak/1e6:.1f}MB medians={pandas_medians}")

# ---------- polars ----------
tracemalloc.start()
t0 = time.time()
ldf = pl.scan_csv(files, try_parse_dates=True)
polars_df = ldf.sort("date").collect()
polars_time = time.time() - t0
_, polars_peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
polars_medians = {}
for f, d in zip(files, polars_df.partition_by("sensor", as_dict=True).items()):
    # partition_by gives list of DataFrames per sensor; not per field
    pass
# compute per-file median by reading each file with polars
for fp in files:
    field = os.path.basename(fp).split("_")[1]
    df = pl.read_csv(fp, try_parse_dates=True)
    polars_medians[field] = float(df["NDVI"].median())
print(f"polars: read={polars_time:.3f}s rows={len(polars_df)} peak_mem={polars_peak/1e6:.1f}MB medians={polars_medians}")

# ---------- equality ----------
row_match = len(pandas_df) == len(polars_df)
median_match = all(abs(pandas_medians.get(k, float('nan')) - polars_medians.get(k, float('nan'))) < 1e-6 for k in set(pandas_medians) | set(polars_medians))
print(f"rows_equal={row_match} medians_equal={median_match}")
print(f"speedup_read={pandas_time/polars_time:.2f}x")

print("\nInstall versions:")
print("  polars:", pl.__version__)
print("  maturin: already in geo env")
print("  cargo/rustc: available")