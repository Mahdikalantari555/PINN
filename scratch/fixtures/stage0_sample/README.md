# Stage-0 fixture: a few real pixels, not a dataset

**This directory is a regression fixture, not data.** It exists so the array contract of
the local MPC archive can be tested in CI without shipping the archive:

- band set, dtype, `nodata`, CRS and transform per product
- the two HLS pixel sizes (`30.0000 m` vs `29.9055 m`) side by side
- the `lwir11` unit chain (`stored = DN x 1e-4`, `degC = DN x 0.01`)
- Fmask encoding including the categorical (not ordinal) AOT codes
- Sentinel-1 RTC gamma-0 linear power on the 10 m grid

Do not compute statistics here. 16 x 16 pixels (48 x 48 for Sentinel-1) cannot
describe cloud fraction, valid fraction, AOT distribution or any scene-level
quantity. Any number derived from this directory is meaningless except as a
unit/contract check.

## Load it only through the guard

```python
from synthetic_piml_lab.make_stage0_fixture import reject_fixture_path
reject_fixture_path(path)  # raises ValueError for anything under stage0_sample/
```

## Contents

| directory | product | source scene | window |
|---|---|---|---|
| `L30_20250627_native30m` | L30 | `L30/2025-06-27__39RTQ__HLS.L30.T39R` | rows 40..55, cols 60..75 |
| `L30_20200105_grid29p9055m` | L30 | `L30/2020-01-05__39RTQ__HLS.L30.T39R` | rows 40..55, cols 60..75 |
| `S30_20200106_native30m` | S30 | `S30/2020-01-06__39RTQ__HLS.S30.T39R` | rows 40..55, cols 60..75 |
| `S1_20200103_rtc10m` | S1 | `S1/2020-01-03__S1A_IW_GRDH_` | rows 120..167, cols 180..227 |

`values.csv` in each directory is the same numbers in long format
(`band,row,col,value`) for reading without `rasterio`.

## The two HLS grids do not line up

The 30 m windows are the same ground (`30.0000 m`). The `29.9055 m` window is
**not**: the archive kept the scene origin and shrank the pixel, so the same row/col
sits 3.78 m north and 5.67 m west of the 30 m window. That is deviation `D1` in
`Research/42_Stage0_Pixel_Level_Audit_HLS_S1_FA.md`, visible here in two 16 x 16
arrays of the same nominal location. Do not stack them without resampling.

## Provenance

`provenance.json` records the source scene, window, per-file SHA-256, per-band dtype,
`nodata` and pixel size, plus the SHA-256 of every source GeoTIFF the window was cut
from. Values are copied, never resampled or rescaled: what is here is bit-identical
to the archive window.

Rebuild (read-only on the archive; the existing fixture is replaced only when you pass the explicit `--replace` flag):

```bash
cd /home/mahdi/RS/Thesis/PINN
PYTHONPATH=scratch /home/mahdi/micromamba/envs/geo/bin/python -X utf8 \
  -m synthetic_piml_lab.make_stage0_fixture --replace
```

## Licence

- HLS (L30/S30): NASA/USGS, public domain.
- Sentinel-1 RTC: Copernicus data, CC-BY-4.0 as published on the MPC.

## What this is not

Not a training set, not a validation set, not a substitute for the zarr, and not
evidence for any L1/L2/L3 claim. See `Research/42_Stage0_Pixel_Level_Audit_HLS_S1_FA.md`
for what the full archive does and does not support.
