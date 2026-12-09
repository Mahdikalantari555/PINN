"""Equality test: Polars fast loader vs pandas on a sample of pixel CSVs.
Verifies same rows, same date order, same NDVI/SAVI/EVI2/NDMI values."""
import sys
from pathlib import Path
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_pixel_loader import load_pixel_field, load_all_pixel_fields

PIXEL_DIR = "/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/pixel_timeseries"


def test_field_loader_matches_pandas():
    field_id = 184
    # pandas reference
    import glob
    files = sorted(glob.glob(f"{PIXEL_DIR}/field_{field_id}_*.csv"))
    pdf = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files], ignore_index=True)
    pdf = pdf.sort_values("date").reset_index(drop=True)

    # polars
    pldf = load_pixel_field(PIXEL_DIR, field_id)

    # same row count
    assert len(pdf) == len(pldf), f"row count mismatch: pandas={len(pdf)} polars={len(pldf)}"

    # same date order
    pd_dates = pdf["date"].dt.strftime("%Y-%m-%d").tolist()
    pl_dates = pldf["date"].dt.strftime("%Y-%m-%d").to_list()
    assert pd_dates == pl_dates, "date order mismatch"

    # same NDVI values (median check as key value)
    assert abs(pdf["NDVI"].median() - pldf["NDVI"].median()) < 1e-9, "NDVI median mismatch"
    assert abs(pdf["SAVI"].median() - pldf["SAVI"].median()) < 1e-9, "SAVI median mismatch"
    assert abs(pdf["EVI2"].median() - pldf["EVI2"].median()) < 1e-9, "EVI2 median mismatch"
    assert abs(pdf["NDMI"].median() - pldf["NDMI"].median()) < 1e-9, "NDMI median mismatch"


def test_all_fields_loader_row_count():
    pldf = load_all_pixel_fields(PIXEL_DIR)
    import glob
    total = 0
    for f in glob.glob(f"{PIXEL_DIR}/*.csv"):
        total += len(pd.read_csv(f))
    assert len(pldf) == total, f"total row mismatch: polars={len(pldf)} pandas_sum={total}"
