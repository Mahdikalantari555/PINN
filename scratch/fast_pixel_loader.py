"""Fast per-pixel CSV loader using Polars (Rust core), drop-in replacement for pandas reads.

Output schema identical to pixel_timeseries CSVs:
  pixel_id, row, col, date, sensor, NDVI, SAVI, EVI2, NDMI

Does NOT modify train_real_pinn.py or pixel_timeseries.py. Intended for pinn-core integration:
call load_pixel_field(dir_path, field_id) or load_all_pixel_fields(dir_path).
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Optional

import polars as pl


def load_pixel_field(pixel_dir: str | Path, field_id: int) -> pl.DataFrame:
    """Load all CSVs for one field (L30+S30), sensor-labelled, sorted by date."""
    files = sorted(glob.glob(str(Path(pixel_dir) / f"field_{field_id}_*.csv")))
    if not files:
        return pl.DataFrame()
    return (
        pl.scan_csv(files, try_parse_dates=True)
        .sort("date")
        .collect()
    )


def load_all_pixel_fields(pixel_dir: str | Path) -> pl.DataFrame:
    """Load every per-pixel CSV (32 fields x L30+S30) with a stable row order."""
    files = sorted(glob.glob(str(Path(pixel_dir) / "*.csv")))
    if not files:
        return pl.DataFrame()
    return (
        pl.scan_csv(files, try_parse_dates=True)
        .sort("date")
        .collect()
    )


def to_pandas(df: pl.DataFrame):
    """Convert to pandas for torch/numpy downstream (no copy if already pandas-compatible)."""
    return df.to_pandas()
