#!/usr/bin/env bash
# Refresh the 32-field Stage-1 weather archive with the audited u2 contract:
# daily mean 10 m wind in m s^-1 (wind_speed_unit=ms) -> u2 = 0.7479 * u10mean.
# Old payloads under scratch/results/weather_stage1/ are never modified.
# Fail closed: any hash/coverage/unit mismatch aborts before a tensor is built.
set -euo pipefail
cd /home/mahdi/RS/Thesis/PINN

PY=/home/mahdi/micromamba/envs/geo/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OLD=scratch/results/weather_stage1
NEW=scratch/results/radiant_real_train/weather_stage1_u2_ms_v1
CENTROIDS=/tmp/opencode/pinn_centroids_u2.tsv
TENSOR_OUT=scratch/results/radiant_real_train/stage1_tensor

mkdir -p "$NEW" /tmp/opencode

# 1. Reuse the exact centroids of the already verified pass (no new geometry source).
"$PY" -X utf8 - "$OLD" "$CENTROIDS" <<'PYEOF'
import json, sys
old, out = sys.argv[1], sys.argv[2]
m = json.load(open(f"{old}/archive_era5_batch_manifest.json", encoding="utf-8"))
with open(out, "w", encoding="utf-8") as fh:
    for r in m["records"]:
        fh.write(f"{r['field']}\t{r['lat']:.6f}\t{r['lon']:.6f}\n")
print(f"[centroids] {len(m['records'])} fields -> {out}")
PYEOF

# 2. Carry over the pass whose fetch contract is unchanged, rewriting paths.
"$PY" -X utf8 - "$OLD" "$NEW" <<'PYEOF'
import json, shutil, sys
from pathlib import Path
old, new = Path(sys.argv[1]), Path(sys.argv[2])
for pass_name in ("archive_era5_land",):
    m = json.load(open(old / f"{pass_name}_batch_manifest.json", encoding="utf-8"))
    records = []
    for r in m["records"]:
        src = Path(r["file"])
        if not src.is_absolute():
            src = Path.cwd() / src
        dst = new / f"field_{r['field']}" / pass_name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rr = dict(r)
        rr["file"] = str(dst)
        records.append(rr)
        pm = src.parent / "provenance_manifest.json"
        if pm.exists():
            meta = json.load(open(pm, encoding="utf-8"))
            for q in meta.get("records", []):
                if q.get("file"):
                    q["file"] = str(dst.parent / Path(q["file"]).name)
            (dst.parent / "provenance_manifest.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8")
    mm = dict(m)
    mm["records"] = records
    (new / f"{pass_name}_batch_manifest.json").write_text(
        json.dumps(mm, indent=2), encoding="utf-8")
    print(f"[carry] {pass_name}: {len(records)} fields")
PYEOF

# 3. Re-fetch the passes that carried the wrong wind statistic/unit.
#    previous-runs wind is now requested in m/s too (auditor H4).
B=scratch/local_tools/weather_fetch_batch.py
"$PY" -X utf8 "$B" --centroids "$CENTROIDS" --mode archive \
  --pass-name archive_era5 --start 2020-01-01 --end 2025-12-31 \
  --archive-models era5 \
  --archive-daily temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,et0_fao_evapotranspiration,shortwave_radiation_sum,wind_speed_10m_mean \
  --out-dir "$NEW" --timeout 240 --chunk-size 8

"$PY" -X utf8 "$B" --centroids "$CENTROIDS" --mode archive \
  --pass-name archive_ecmwf_ifs --start 2020-01-01 --end 2025-12-31 \
  --archive-models ecmwf_ifs \
  --archive-daily temperature_2m_mean,precipitation_sum,et0_fao_evapotranspiration,shortwave_radiation_sum,wind_speed_10m_mean \
  --out-dir "$NEW" --timeout 240 --chunk-size 8

"$PY" -X utf8 "$B" --centroids "$CENTROIDS" --mode previous-runs \
  --pass-name previous_runs_ecmwf_ifs --start 2025-10-01 --end 2025-12-31 \
  --out-dir "$NEW" --timeout 300 --chunk-size 8

# 4. Fail-closed integrity verification (hashes, coverage, units, forecast boundary).
"$PY" -X utf8 - "$NEW" <<'PYEOF'
import sys
sys.path.insert(0, "scratch/local_tools")
from stage1_tensor import verify_fetch_manifests, forecast_boundary, build_daily
recs = verify_fetch_manifests(sys.argv[1])
print(f"[verify] fields={len(recs)} forecast_boundary={forecast_boundary(recs)}")
u2 = [float(build_daily(r)["u2"].max()) for r in recs.values()]
print(f"[verify] max u2 across fields={max(u2):.3f} m/s (range check [0,25])")
assert max(u2) < 25.0, "u2 range violation — unit error"
PYEOF

# 5. Rebuild the Stage-1 tensor from the corrected forcing.
"$PY" -X utf8 scratch/local_tools/stage1_tensor.py \
  --csv scratch/results/local_run/timeseries/field_timeseries.csv \
  --weather-dir "$NEW" --out-dir "$TENSOR_OUT"

echo "[done] corrected weather: $NEW ; tensor: $TENSOR_OUT"
