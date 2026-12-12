#!/usr/bin/env python3
"""Cross-check the delivered daily ET0 against FAO-56 computed here from the same forcing.

Reads the corrected 32-field Stage-1 archive and its humidity pass, recomputes
daily grass reference ET0 with the registered kernel plus the FAO-56 terms in
``local_tools.fao56_daily``, and compares it with ``et0_fao_evapotranspiration``
as delivered by the archive API. The acceptance rule is fixed in
``Research/physics_registry/stage1_fao56_et0_crosscheck_v1.md`` and was written
before the first comparison run.

This is a consistency check of forcing units and scales. It does not validate
the reanalysis against field measurements. Exit status is 1 when the primary
comparison fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCRATCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRATCH))
from local_tools.common import sha256_file  # noqa: E402
from local_tools.fao56_daily import (  # noqa: E402
    daily_et0_terms, vapour_pressure_from_dewpoint, vapour_pressure_from_relative_humidity, wind_speed_at_2m)
from local_tools.stage1_tensor import build_daily, verify_fetch_manifests  # noqa: E402

HUMIDITY_PASS = "archive_era5_humidity"
HUMIDITY_UNITS = {"relative_humidity_2m_max": "%", "relative_humidity_2m_min": "%", "dew_point_2m_mean": "°C"}
PASSES_WITH_MANIFEST = ("archive_era5", "archive_era5_land", "archive_ecmwf_ifs", "previous_runs_ecmwf_ifs", HUMIDITY_PASS)
PRIMARY = "ea_from_dew_point"
# Pre-specified acceptance rule (dossier, "Falsification and acceptance tests").
MAX_ABS_RELATIVE_BIAS = 0.10
MIN_DAILY_CORRELATION = 0.90
MAX_RMSE_FRACTION_OF_MEAN = 0.20
YEARLY_RELATIVE_BIAS_RANGE = (-0.15, 0.15)


def consistency_metrics(recomputed, delivered, dates):
    """Bias, correlation and RMSE of the recomputed against the delivered daily ET0."""
    r = np.asarray(recomputed, dtype=float)
    d = np.asarray(delivered, dtype=float)
    if r.ndim != 1 or r.shape != d.shape or r.size == 0 or len(dates) != r.size:
        raise ValueError("recomputed and delivered ET0 must be equal-length 1-D arrays with one date per day")
    years = np.array([str(x)[:4] for x in dates])
    rmse = float(np.sqrt(np.mean((r - d) ** 2)))
    bias = float(r.mean() / d.mean() - 1.0)
    correlation = float(np.corrcoef(r, d)[0, 1])
    yearly = {str(y): float(r[years == y].mean() / d[years == y].mean() - 1.0) for y in np.unique(years)}
    passed = (abs(bias) <= MAX_ABS_RELATIVE_BIAS and correlation >= MIN_DAILY_CORRELATION
              and rmse / float(d.mean()) <= MAX_RMSE_FRACTION_OF_MEAN
              and all(YEARLY_RELATIVE_BIAS_RANGE[0] <= v <= YEARLY_RELATIVE_BIAS_RANGE[1] for v in yearly.values()))
    return {"n_days": int(r.size), "mean_recomputed_mm": float(r.mean()), "mean_delivered_mm": float(d.mean()),
            "relative_bias": bias, "daily_correlation": correlation, "rmse_mm": rmse,
            "rmse_fraction_of_mean": rmse / float(d.mean()), "yearly_relative_bias": yearly, "passed": bool(passed)}


def day_of_year(dates):
    """1 on 1 January of each date's own year (FAO-56 J)."""
    starts = np.array([np.datetime64(f"{str(d)[:4]}-01-01", "D").astype(int) for d in dates])
    return dates.astype("datetime64[D]").astype(int) - starts + 1


def load_humidity(weather_dir, recs):
    """Humidity pass for every field; aborts on a hash, unit or date-axis mismatch."""
    manifest_path = Path(weather_dir) / f"{HUMIDITY_PASS}_batch_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    by_field = {int(r["field"]): r for r in manifest.get("records", [])}
    if sorted(by_field) != sorted(recs):
        raise SystemExit(f"[FATAL] {HUMIDITY_PASS}: fields differ from the causal pass")
    out = {}
    for fid, passes in recs.items():
        path = Path(by_field[fid]["file"])
        path = path if path.is_absolute() else Path.cwd() / path
        if not path.exists() or sha256_file(path) != by_field[fid]["sha256"]:
            raise SystemExit(f"[FATAL] {HUMIDITY_PASS} field {fid}: file missing or SHA256 mismatch")
        daily = json.loads(path.read_text())["daily"]
        units = json.loads(path.read_text())["daily_units"]
        for var, unit in HUMIDITY_UNITS.items():
            if units.get(var) != unit or any(v is None for v in daily.get(var, [])):
                raise SystemExit(f"[FATAL] {HUMIDITY_PASS} field {fid}: {var} unit {units.get(var)!r} or null values")
        if daily["time"] != passes["archive_era5"]["payload"]["daily"]["time"]:
            raise SystemExit(f"[FATAL] {HUMIDITY_PASS} field {fid}: date axis differs from archive_era5")
        out[fid] = daily
    return out, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def compare_field(passes, humidity, latitude, previous_wind_max_kmh=None):
    """Recomputed ET0 variants for one field and their agreement with the delivered value."""
    daily = build_daily(passes)
    payload = passes["archive_era5"]["payload"]["daily"]
    tmax, tmin, rs, wind10 = daily["tmax"], daily["tmin"], daily["rad"], daily["wind10_mean_ms"]
    common = dict(latitude_deg=latitude, day_of_year=day_of_year(daily["dates"]),
                  elevation_m=passes["archive_era5"]["payload"]["elevation"], tmax_c=tmax, tmin_c=tmin, rs_mj_m2_day=rs)
    dew = vapour_pressure_from_dewpoint(humidity["dew_point_2m_mean"])
    variants = {
        PRIMARY: daily_et0_terms(ea_kpa=dew, wind_speed_10m_m_s=wind10, **common),
        "ea_from_rh_max_min": daily_et0_terms(
            ea_kpa=vapour_pressure_from_relative_humidity(tmax, tmin, humidity["relative_humidity_2m_max"],
                                                          humidity["relative_humidity_2m_min"]),
            wind_speed_10m_m_s=wind10, **common),
        "no_wind_floor": daily_et0_terms(ea_kpa=dew, wind_speed_10m_m_s=wind10, min_u2_m_s=0.0, **common),
    }
    if previous_wind_max_kmh is not None:
        # Earlier fetch contract: the daily maximum in km/h, converted, then used as the mean.
        variants["previous_wind_contract"] = daily_et0_terms(
            ea_kpa=dew, wind_speed_10m_m_s=np.asarray(previous_wind_max_kmh, dtype=float) / 3.6, **common)
    primary = variants[PRIMARY]
    notes = {"u2_below_floor_days": int((wind_speed_at_2m(wind10, 10.0) < 0.5).sum()),
             "rs_above_rso_clipped_days": int((rs > primary["rso_mj_m2_day"]).sum()),
             "payload_tmean_minus_fao56_tmean_max_abs_c": float(np.max(np.abs(payload["temperature_2m_mean"] - primary["tmean_c"]))),
             "elevation_m": common["elevation_m"]}
    return {name: consistency_metrics(terms["et0_mm_day"], daily["et0"], daily["dates"])
            for name, terms in variants.items()}, notes


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weather-dir", type=Path, default=Path("scratch/results/radiant_real_train/weather_stage1_u2_ms_v1"))
    p.add_argument("--previous-dir", type=Path, default=Path("scratch/results/weather_stage1"),
                   help="earlier archive, used only for the wind-contract sensitivity variant")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args(argv)

    recs = verify_fetch_manifests(args.weather_dir)
    humidity, humidity_sha = load_humidity(args.weather_dir, recs)
    previous_path = Path(args.previous_dir, "archive_era5_batch_manifest.json")
    previous = {int(r["field"]): r for r in json.loads(previous_path.read_text())["records"]} if previous_path.exists() else {}

    def previous_wind(fid):
        if fid not in previous:
            return None
        path = Path(previous[fid]["file"])
        path = path if path.is_absolute() else Path.cwd() / path
        values = json.loads(path.read_text())["daily"].get("wind_speed_10m_max")
        return values if values is not None and len(values) == 2192 else None

    fields = {}
    for fid, passes in sorted(recs.items()):
        metrics, notes = compare_field(passes, humidity[fid], float(passes["archive_era5"]["lat"]), previous_wind(fid))
        fields[str(fid)] = {"latitude": float(passes["archive_era5"]["lat"]), "metrics": metrics, "notes": notes}
    passed = all(f["metrics"][PRIMARY]["passed"] for f in fields.values())
    report = {
        "schema_version": "radiant-et0-crosscheck-v1", "status": "PASS" if passed else "FAIL",
        "comparison": ("daily FAO-56 Penman-Monteith computed here vs et0_fao_evapotranspiration delivered "
                       "by the archive API (a 24-hour aggregation of hourly values)"),
        "primary_variant": PRIMARY,
        "acceptance_rule": {"max_abs_relative_bias": MAX_ABS_RELATIVE_BIAS, "min_daily_correlation": MIN_DAILY_CORRELATION,
                            "max_rmse_fraction_of_mean": MAX_RMSE_FRACTION_OF_MEAN,
                            "yearly_relative_bias_range": list(YEARLY_RELATIVE_BIAS_RANGE),
                            "source": "Research/physics_registry/stage1_fao56_et0_crosscheck_v1.md (fixed before the run)"},
        "weather_dir": str(args.weather_dir), "n_fields": len(recs),
        "batch_manifest_sha256": {name: hashlib.sha256((args.weather_dir / f"{name}_batch_manifest.json").read_bytes()).hexdigest()
                                  for name in PASSES_WITH_MANIFEST},
        "fields": fields,
        "claim": ("consistency of the delivered ET0 with FAO-56 Eq. 6 computed from the same forcing and the corrected u2; "
                  "not a validation of reanalysis ET0 against field measurements"),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    first = fields[sorted(fields)[0]]
    for name, row in first["metrics"].items():
        yearly = {k: round(v, 3) for k, v in row["yearly_relative_bias"].items()}
        print(f"[et0] {name:24} bias={row['relative_bias']:+.4f} r={row['daily_correlation']:.4f} "
              f"rmse/mean={row['rmse_fraction_of_mean']:.3f} yearly={yearly} passed={row['passed']}")
    print(f"[et0] {report['status']} | fields={len(recs)} passing={sum(f['metrics'][PRIMARY]['passed'] for f in fields.values())}"
          f" | notes(field {sorted(fields)[0]})={first['notes']} -> {args.report}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
