"""Build the committed Stage-0 fixture: a few real pixels from every archive product.

The fixture exists so that the array contract (dtype, transform, nodata, band set,
thermal-unit chain, Fmask encoding, 30 m vs 29.9055 m grids) can be regression-tested
in the repository without shipping data. It is not a dataset and must never be read
as one: see ``reject_fixture_path``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

ARCHIVE_DEFAULT = Path("/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025")
FIXTURE_MARKER = "stage0_sample"
MAX_TOTAL_BYTES = 500 * 1024

# (fixture dir, product, source scene dir, window size in source pixels)
SCENES = [
    ("L30_20250627_native30m", "L30", "2025-06-27__39RTQ__HLS.L30.T39R", 16),
    ("L30_20200105_grid29p9055m", "L30", "2020-01-05__39RTQ__HLS.L30.T39R", 16),
    ("S30_20200106_native30m", "S30", "2020-01-06__39RTQ__HLS.S30.T39R", 16),
    ("S1_20200103_rtc10m", "S1", "2020-01-03__S1A_IW_GRDH_", 48),
]
# Same ground area for every scene: rows 40.. and cols 60.. of the 30 m grid,
# tripled on the 10 m S1 grid.
ROW0, COL0 = 40, 60


def reject_fixture_path(path: str | Path) -> None:
    """Fail closed if a pipeline tries to load the fixture as data."""
    candidate = Path(path).expanduser()
    # Resolve symlink aliases before checking path components.
    if FIXTURE_MARKER in candidate.resolve(strict=False).parts:
        raise ValueError(
            f"{path} is the committed Stage-0 fixture (a few pixels), not data; "
            "load the zarr or the archive instead"
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _offset_for(product: str) -> tuple[int, int]:
    """Window origin on the product grid (the 10 m S1 grid is 3x finer)."""
    factor = 3 if product == "S1" else 1
    return ROW0 * factor, COL0 * factor


def _csv_long(band: str, values: np.ndarray, row0: int, col0: int) -> list[str]:
    """Long format ``band,row,col,value``: readable without rasterio, comparable to the TIF."""
    return [f"{band},{row0 + i},{col0 + j},{float(v):.9g}"
            for i, row in enumerate(values) for j, v in enumerate(row)]


def build(archive: Path, out: Path, *, replace_existing: bool = False) -> dict:
    """Build only at the dedicated fixture path; replacement must be explicit."""
    if not archive.is_dir():
        raise ValueError(f"archive root is not a directory: {archive}")
    expected = Path(__file__).resolve().parents[1] / "fixtures" / FIXTURE_MARKER
    requested = Path(out).expanduser()
    if requested.is_symlink():
        raise ValueError(f"refusing symlink fixture output: {requested}")
    resolved = requested.resolve(strict=False)
    if resolved != expected.resolve(strict=False):
        raise ValueError(f"fixture output must be exactly {expected}; got {resolved}")
    if resolved.exists():
        if not replace_existing:
            raise FileExistsError(f"{resolved} exists; pass --replace to replace this fixture only")
        if resolved.is_symlink() or not resolved.is_dir():
            raise ValueError(f"refusing to replace non-directory fixture target: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)
    out = resolved
    provenance: dict = {
        "fixture": True,
        "not_a_data_source": True,
        "marker": FIXTURE_MARKER,
        "purpose": "array-contract regression fixture; not a dataset",
        "source_archive": str(archive),
        "window_rule": f"rows {ROW0}.., cols {COL0}.. on the 30 m grid; x3 on 10 m S1",
        "licence": {"HLS": "NASA/USGS, public domain",
                    "Sentinel-1 RTC": "Copernicus, CC-BY-4.0 (as published on MPC)"},
        "scenes": [],
    }
    for name, product, scene_dir, size in SCENES:
        src = archive / product / scene_dir
        if not src.is_dir():
            raise FileNotFoundError(f"missing source scene: {src}")
        dst = out / name
        dst.mkdir()
        row0, col0 = _offset_for(product)
        entry = {
            "dir": name,
            "product": product,
            "source_scene": str(src.relative_to(archive)),
            "window": {"row0": row0, "col0": col0, "rows": size, "cols": size},
            "files": {},
            "csv_rows": 0,
        }
        bands = sorted(f.stem for f in src.glob("*.tif"))
        csv_lines: list[str] = []
        for band in bands:
            win = Window(col0, row0, size, size)
            with rasterio.open(src / f"{band}.tif") as ds:
                a = ds.read(1, window=win)
                if a.shape != (size, size):
                    raise ValueError(f"{band}: window produced {a.shape}, expected {(size, size)}")
                profile = ds.profile.copy()
                profile.update(width=size, height=size, transform=ds.window_transform(win))
                for key in ("blockxsize", "blockysize", "tiled"):
                    profile.pop(key, None)
            target = dst / f"{band}.tif"
            with rasterio.open(target, "w", **profile) as ds:
                ds.write(a, 1)
            entry["files"][band] = {"sha256": _sha256(target), "dtype": str(a.dtype),
                                    "nodata": profile.get("nodata"),
                                    "pixel_m": profile["transform"].a}
            if band != "fmask":
                csv_lines.extend(_csv_long(band, a, row0, col0))
        (dst / "values.csv").write_text(
            "band,row,col,value\n" + "\n".join(csv_lines) + "\n", encoding="utf-8")
        entry["files"]["values.csv"] = {"sha256": _sha256(dst / "values.csv")}
        entry["csv_rows"] = len(csv_lines)
        for meta in ("MTL.json",):
            if (src / meta).is_file():
                shutil.copy2(src / meta, dst / meta)
                entry["files"][meta] = {"sha256": _sha256(dst / meta)}
        entry["source_file_sha256"] = {f.name: _sha256(f) for f in sorted(src.glob("*.tif"))}
        entry["note"] = ("MTL.json is the source scene metadata, not the window's; "
                         "the archive does not record the thermal scale anywhere else")
        provenance["scenes"].append(entry)
    (out / "README.md").write_text(_readme(provenance), encoding="utf-8")
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return provenance


def _readme(prov: dict) -> str:
    native = next(s for s in prov["scenes"] if s["dir"].endswith("native30m"))
    off = next(s for s in prov["scenes"] if "29p9055m" in s["dir"])
    px_native = native["files"]["red"]["pixel_m"]
    px_off = off["files"]["red"]["pixel_m"]
    d_north = native["window"]["row0"] * (px_native - px_off)
    d_east = -off["window"]["col0"] * (px_native - px_off)
    lines = [
        "# Stage-0 fixture: a few real pixels, not a dataset",
        "",
        "**This directory is a regression fixture, not data.** It exists so the array contract of",
        "the local MPC archive can be tested in CI without shipping the archive:",
        "",
        "- band set, dtype, `nodata`, CRS and transform per product",
        "- the two HLS pixel sizes (`30.0000 m` vs `29.9055 m`) side by side",
        "- the `lwir11` unit chain (`stored = DN x 1e-4`, `degC = DN x 0.01`)",
        "- Fmask encoding including the categorical (not ordinal) AOT codes",
        "- Sentinel-1 RTC gamma-0 linear power on the 10 m grid",
        "",
        "Do not compute statistics here. 16 x 16 pixels (48 x 48 for Sentinel-1) cannot",
        "describe cloud fraction, valid fraction, AOT distribution or any scene-level",
        "quantity. Any number derived from this directory is meaningless except as a",
        "unit/contract check.",
        "",
        "## Load it only through the guard",
        "",
        "```python",
        "from synthetic_piml_lab.make_stage0_fixture import reject_fixture_path",
        "reject_fixture_path(path)  # raises ValueError for anything under stage0_sample/",
        "```",
        "",
        "## Contents",
        "",
        "| directory | product | source scene | window |",
        "|---|---|---|---|",
    ]
    for scene in prov["scenes"]:
        w = scene["window"]
        lines.append(
            f"| `{scene['dir']}` | {scene['product']} | `{scene['source_scene']}` | "
            f"rows {w['row0']}..{w['row0'] + w['rows'] - 1}, cols {w['col0']}..{w['col0'] + w['cols'] - 1} |"
        )
    lines += [
        "",
        "`values.csv` in each directory is the same numbers in long format",
        "(`band,row,col,value`) for reading without `rasterio`.",
        "",
        "## The two HLS grids do not line up",
        "",
        f"The 30 m windows are the same ground (`{px_native:.4f} m`). The `{px_off:.4f} m` window is",
        "**not**: the archive kept the scene origin and shrank the pixel, so the same row/col",
        f"sits {abs(d_north):.2f} m {'north' if d_north > 0 else 'south'} and "
        f"{abs(d_east):.2f} m {'east' if d_east > 0 else 'west'} of the 30 m window. That is deviation `D1` in",
        "`Research/42_Stage0_Pixel_Level_Audit_HLS_S1_FA.md`, visible here in two 16 x 16",
        "arrays of the same nominal location. Do not stack them without resampling.",
        "",
        "## Provenance",
        "",
        "`provenance.json` records the source scene, window, per-file SHA-256, per-band dtype,",
        "`nodata` and pixel size, plus the SHA-256 of every source GeoTIFF the window was cut",
        "from. Values are copied, never resampled or rescaled: what is here is bit-identical",
        "to the archive window.",
        "",
        "Rebuild (read-only on the archive):",
        "",
        "```bash",
        "cd /home/mahdi/RS/Thesis/PINN",
        "PYTHONPATH=scratch /home/mahdi/micromamba/envs/geo/bin/python -X utf8 \\",
        "  -m synthetic_piml_lab.make_stage0_fixture",
        "```",
        "",
        "## Licence",
        "",
        "- HLS (L30/S30): NASA/USGS, public domain.",
        "- Sentinel-1 RTC: Copernicus data, CC-BY-4.0 as published on the MPC.",
        "",
        "## What this is not",
        "",
        "Not a training set, not a validation set, not a substitute for the zarr, and not",
        "evidence for any L1/L2/L3 claim. See `Research/42_Stage0_Pixel_Level_Audit_HLS_S1_FA.md`",
        "for what the full archive does and does not support.",
        "",
    ]
    return "\n".join(lines)


def total_bytes(fixture: Path) -> int:
    """Committed size of the fixture, computed from disk (never a stored claim)."""
    return sum(p.stat().st_size for p in Path(fixture).rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE_DEFAULT)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "fixtures" / FIXTURE_MARKER)
    parser.add_argument("--replace", action="store_true",
                        help="explicitly replace the existing Stage-0 fixture")
    args = parser.parse_args(argv)
    prov = build(args.archive, args.out, replace_existing=args.replace)
    total = total_bytes(args.out)
    print(f"fixture: {args.out}")
    print(f"scenes: {len(prov['scenes'])}  files: {sum(len(s['files']) for s in prov['scenes'])}")
    print(f"total: {total} bytes ({total / 1024:.1f} KiB, budget {MAX_TOTAL_BYTES / 1024:.0f} KiB)")
    if total > MAX_TOTAL_BYTES:
        print("ERROR: fixture exceeds the committed size budget", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
