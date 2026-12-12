#!/usr/bin/env python3
"""Fail-closed verification of the corrected 32-field Stage-1 weather archive.

Checks the u2 contract end to end on the fetched payloads, on top of the hash,
coverage and unit checks in ``stage1_tensor.verify_fetch_manifests``:

* every wind column is the daily 10 m mean, in m s-1, requested with
  ``wind_speed_unit=ms``; no daily wind maximum remains in the causal passes;
* ``u2`` equals the FAO-56 Eq. 47 conversion of that mean (factor 0.7479);
* the daily grid is complete and finite;
* compared with the earlier archive (when present), every driver except wind is
  unchanged, so the refresh altered the wind statistic/unit only.

Writes a JSON report and exits 1 when any check fails. Nothing here is a
validation of the reanalysis itself; it verifies the fetch contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

AUX = Path(__file__).resolve().parent
sys.path.insert(0, str(AUX.parent / "local_tools"))
from stage1_tensor import DAILY_MAP, PASSES, build_daily, forecast_boundary, verify_fetch_manifests  # noqa: E402

OLD_DEFAULT = Path("scratch/results/weather_stage1")
WIND_UNIT = "m/s"                      # label returned by the API for wind_speed_unit=ms
CAUSAL_PASSES = ("archive_era5", "archive_ecmwf_ifs")   # daily passes that request wind
EXPECTED_DAYS = {"2020-01-01": 2192}


def u2_factor(height_m=10.0):
    """FAO-56 Eq. 47 conversion factor from wind at `height_m` to 2 m."""
    return 4.87 / math.log(67.8 * float(height_m) - 5.42)


def _load(record):
    return json.loads(Path(record["file"]).read_text(encoding="utf-8"))


def check_wind_contract(pass_name, records, batch_url):
    """Wind columns are 10 m daily means in m s-1, requested with wind_speed_unit=ms."""
    problems = []
    if "wind_speed_unit=ms" not in batch_url:
        problems.append(f"{pass_name}: batch URL does not request wind_speed_unit=ms")
    for fid, record in records.items():
        payload = _load(record)
        units = payload.get("daily_units", {})
        winds = [v for v in payload.get("daily", {}) if v.startswith("wind_speed")]
        if pass_name == "archive_era5" and "wind_speed_10m_mean" not in winds:
            problems.append(f"{pass_name} field {fid}: wind_speed_10m_mean absent")
        for name in winds:
            if not name.endswith("_mean"):
                problems.append(f"{pass_name} field {fid}: {name} is not a daily mean")
            if units.get(name) != WIND_UNIT:
                problems.append(f"{pass_name} field {fid}: {name} unit {units.get(name)!r}, expected {WIND_UNIT!r}")
    return problems


def check_u2_and_grid(recs):
    """u2 equals Eq. 47 applied to the 10 m mean; the daily grid is complete and finite."""
    problems, stats = [], {}
    for fid, passes in recs.items():
        daily = build_daily(passes)
        u10, u2 = daily["wind10_mean_ms"], daily["u2"]
        if len(daily["dates"]) != 2192 or str(daily["dates"][0]) != "2020-01-01" or str(daily["dates"][-1]) != "2025-12-31":
            problems.append(f"field {fid}: daily grid {daily['dates'][0]}..{daily['dates'][-1]} n={len(daily['dates'])}")
        deviation = float(np.max(np.abs(u2 - 0.7479 * u10)))
        if deviation > 1e-3:
            problems.append(f"field {fid}: u2 differs from 0.7479 * u10_mean by up to {deviation:.3e} m s-1")
        raw = passes["archive_era5"]["payload"]["daily"]
        for var in DAILY_MAP:
            if any(v is None for v in raw[var]):
                problems.append(f"field {fid}: null {var} in the causal grid")
        stats[str(fid)] = {"u10_mean_ms": float(u10.mean()), "u10_max_ms": float(u10.max()),
                           "u2_mean_ms": float(u2.mean()), "u2_max_ms": float(u2.max()),
                           "max_abs_dev_from_0_7479": deviation,
                           "et0_mean_mm": float(daily["et0"].mean())}
    return problems, stats


def compare_with_previous_archive(recs, old_dir):
    """Informational: drivers other than wind equal the earlier archive; wind changed."""
    out = {"old_dir": str(old_dir), "compared_fields": 0, "unchanged": {}, "max_abs_diff": {}, "wind": {}}
    if not Path(old_dir, "archive_era5_batch_manifest.json").exists():
        out["status"] = "not compared: earlier archive absent"
        return out
    shared, diff, old_wind, new_wind = {}, {}, [], []
    for fid, passes in recs.items():
        match = [r for r in json.loads(Path(old_dir, "archive_era5_batch_manifest.json").read_text())["records"]
                 if int(r["field"]) == int(fid)]
        if not match:
            continue
        old_path = Path(match[0]["file"])
        old_path = old_path if old_path.is_absolute() else Path.cwd() / old_path
        old = json.loads(old_path.read_text())["daily"]
        new = passes["archive_era5"]["payload"]["daily"]
        out["compared_fields"] += 1
        for var in DAILY_MAP:
            if var == "wind_speed_10m_mean" or var not in old or var not in new:
                continue
            a, b = np.asarray(old[var], float), np.asarray(new[var], float)
            if a.shape != b.shape:
                diff[var] = float("nan")
                continue
            d = float(np.max(np.abs(a - b)))
            diff[var] = max(diff.get(var, 0.0), d)
            shared[var] = shared.get(var, 0) + int(np.array_equal(a, b))
        if "wind_speed_10m_max" in old:
            # Earlier pipeline: daily maximum in km/h converted to m s-1, then Eq. 47.
            old_wind.append(float(np.mean(np.asarray(old["wind_speed_10m_max"], float) / 3.6 * u2_factor())))
        new_wind.append(float(np.mean(np.asarray(new["wind_speed_10m_mean"], float) * u2_factor())))
    out["max_abs_diff"] = diff
    out["fields_identical_per_variable"] = shared
    out["unchanged"] = {var: shared.get(var, 0) == out["compared_fields"] for var in diff}
    if old_wind and new_wind:
        out["wind"] = {"previous_u2_mean_ms": float(np.mean(old_wind)),
                       "corrected_u2_mean_ms": float(np.mean(new_wind)),
                       "previous_over_corrected": float(np.mean(old_wind) / np.mean(new_wind))}
    out["status"] = "compared"
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weather-dir", type=Path, required=True)
    p.add_argument("--old-dir", type=Path, default=OLD_DEFAULT)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args(argv)

    recs = verify_fetch_manifests(args.weather_dir)      # aborts on hash/coverage/unit failure
    by_pass = {name: {fid: passes[name] for fid, passes in recs.items()} for name in PASSES}
    problems = []
    for name in CAUSAL_PASSES:
        url = json.loads((args.weather_dir / f"{name}_batch_manifest.json").read_text())["url"]
        problems += check_wind_contract(name, by_pass[name], url)
    grid_problems, stats = check_u2_and_grid(recs)
    problems += grid_problems
    # All 32 farm points inside one grid cell would mean one shared forcing for every partition.
    shared = {}
    for var in ("temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean"):
        columns = [by_pass["archive_era5"][fid]["payload"]["daily"][var] for fid in recs]
        shared[var] = int(len({json.dumps(c) for c in columns}))
    report = {
        "schema_version": "radiant-stage1-weather-verification-v1",
        "status": "PASS" if not problems else "FAIL", "problems": problems,
        "weather_dir": str(args.weather_dir), "n_fields": len(recs),
        "field_ids": sorted(int(f) for f in recs),
        "batch_manifest_sha256": {name: hashlib.sha256((args.weather_dir / f"{name}_batch_manifest.json").read_bytes()).hexdigest()
                                  for name in PASSES},
        "wind_unit_label": WIND_UNIT, "u2_factor_eq47_at_10m": u2_factor(),
        "daily_grid": {"start": "2020-01-01", "end": "2025-12-31", "days": 2192},
        "forecast_boundary": forecast_boundary(recs),
        "distinct_series_across_fields": shared,
        "elevation_m_of_first_field": by_pass["archive_era5"][min(recs)]["payload"].get("elevation"),
        "per_field": stats,
        "max_u2_all_fields_ms": max(s["u2_max_ms"] for s in stats.values()),
        "comparison_with_previous_archive": compare_with_previous_archive(recs, args.old_dir),
        "claim": ("fetch-contract verification of reanalysis forcing (units, statistic, coverage, hashes); "
                  "not a validation of the reanalysis against field measurements"),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[weather-verify] {report['status']} | fields={len(recs)} | max u2={report['max_u2_all_fields_ms']:.3f} m s-1 "
          f"| Eq.47 factor={u2_factor():.4f} | distinct series across fields: {shared} -> {args.report}")
    for problem in problems:
        print(f"[weather-verify] FAIL {problem}")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
