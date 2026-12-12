#!/usr/bin/env python
"""
Build the verified Stage-1 input tensor for PISSM diagnostics (read-only inputs).

Joins masked HLS observations (``field_timeseries.csv``) to causal daily weather
(verified Open-Meteo fetch manifests). Writes ``tensor.npz`` + ``tensor_manifest.json``
under a git-ignored output directory. Fail-closed: bad hash, missing file, all-null
driver, or a forecast row before the verified coverage boundary aborts non-zero.

Claim boundary: **[Stage-1 inputs — L2 ceiling]**; no model fitting, no metrics,
no stress claim. ``s_prior`` is NaN until a soil-water balance is fitted.

Known deviations from the OpenSpec design (owner decisions 2026-12-07, Research/22_):
- previous-runs coverage starts at the **verified first non-null timestamp** (2025-10-01T00:00),
  not the declared 2024-03-01; earlier dates are `absent`, never true_forecast_risk.
- previous-runs leading edges are **per lead**: a longer lead has no valid time before its
  own first date (Research/22_ §3: day-1 is complete, day-7 shorter), so those cells stay
  `absent` (NaN). Missing values after a lead's first valid day still abort.
- causal humidity/VPD is **absent** (archive fetch has no humidity variable); only
  forecast VPD/RH exist, so no causal ``f_W`` is computed.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

try:
    from .common import atomic_savez_compressed, write_text, git_sha, sha256_file, utc_now, write_json
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import atomic_savez_compressed, write_text, git_sha, sha256_file, utc_now, write_json

PASSES = ("archive_era5", "archive_era5_land", "archive_ecmwf_ifs", "previous_runs_ecmwf_ifs")
# Auditor H4: a unit label is not optional metadata for wind. FAO-56 Eq. 47
# needs m s-1; accepting km/h silently would corrupt u2 and every ET term.
MS_WIND_UNITS = frozenset({"m/s", "ms", "m s-1"})
TB, TOPT, TCEIL = 9.0, 32.0, 45.0  # Keating cardinal temperatures (Research/14_)
AGDD_CAP = TCEIL - TB
SHARED_COLS = ("red", "nir08", "swir16", "SAVI", "EVI2", "NDMI", "valid_frac")
OBS_COLS = ("SAVI", "EVI2", "NDMI", "valid_frac")
FC_BASE = ("temperature_2m", "relative_humidity_2m", "vapour_pressure_deficit",
           "et0_fao_evapotranspiration", "shortwave_radiation", "precipitation",
           "wind_speed_10m")
DAILY_MAP = {"temperature_2m_max": "tmax", "temperature_2m_min": "tmin",
             "temperature_2m_mean": "tmean", "precipitation_sum": "precip",
             "et0_fao_evapotranspiration": "et0", "shortwave_radiation_sum": "rad",
             "wind_speed_10m_mean": "wind10_mean_ms"}


def keating_ft(t):
    """Keating bell-shaped thermal modifier, zero outside [Tb, Tceil], peak 1 at Topt."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    inside = (t > TB) & (t < TCEIL)
    x = t[inside]
    out[inside] = ((x - TB) / (TOPT - TB)) * (
        (TCEIL - x) / (TCEIL - TOPT)) ** ((TCEIL - TOPT) / (TOPT - TB))
    return out


def _validate_time_axis(times, record, section, pname, fid):
    """Reject duplicate, unordered, gapped, or manifest-inconsistent time axes."""
    if not times:
        raise SystemExit(f"[FATAL] {pname} field {fid}: empty {section} time axis")
    unit = "h" if section == "hourly" else "D"
    try:
        stamps = np.asarray(times, dtype=f"datetime64[{unit}]")
        first = np.datetime64(str(record["date_min"]), unit)
        last = np.datetime64(str(record["date_max"]), unit)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"[FATAL] {pname} field {fid}: invalid {section} timestamps: {exc}")
    if np.isnat(stamps).any():
        raise SystemExit(f"[FATAL] {pname} field {fid}: NaT in {section} timestamps")
    if stamps[0] != first or stamps[-1] != last:
        raise SystemExit(
            f"[FATAL] {pname} field {fid}: {section} coverage disagrees with manifest "
            f"({stamps[0]}..{stamps[-1]} vs {first}..{last})"
        )
    if stamps.size > 1 and np.any(np.diff(stamps).astype(f"timedelta64[{unit}]").astype(int) != 1):
        raise SystemExit(f"[FATAL] {pname} field {fid}: non-contiguous or unordered {section} timestamps")


def verify_fetch_manifests(weather_dir, fields=None, expected_fields=32):
    """Return {field: {pass: record}} after checking hashes, files, coverage, units.

    Aborts on any missing/mismatched input. Covers all four verified passes; the
    forecast boundary is taken from the manifest (not hardcoded).
    """
    weather_dir = Path(weather_dir)
    by_field = {}
    for pname in PASSES:
        mp = weather_dir / f"{pname}_batch_manifest.json"
        if not mp.exists():
            raise SystemExit(f"[FATAL] missing batch manifest: {mp}")
        bm = json.loads(mp.read_text())
        records = bm.get("records", [])
        if bm.get("n_locations") != expected_fields or len(records) != expected_fields:
            raise SystemExit(f"[FATAL] {pname}: expected {expected_fields} records, got {bm.get('n_locations')}")
        record_ids = [int(r["field"]) for r in records]
        if len(set(record_ids)) != len(record_ids):
            raise SystemExit(f"[FATAL] {pname}: duplicate field IDs in batch manifest")
        if fields is None:
            current_ids = set(record_ids)
            if by_field and current_ids != set(by_field):
                raise SystemExit(f"[FATAL] {pname}: field IDs differ from previously verified passes")
        for r in records:
            fid = int(r["field"])
            if fields is not None and fid not in fields:
                continue
            fp = Path(r["file"])
            if not fp.is_absolute():
                fp = Path.cwd() / fp
            if not fp.exists():
                raise SystemExit(f"[FATAL] {pname} field {fid}: missing {fp}")
            if sha256_file(fp) != r["sha256"]:
                raise SystemExit(f"[FATAL] {pname} field {fid}: SHA256 mismatch {fp}")
            payload = json.loads(fp.read_text())
            section = "daily" if pname.startswith("archive") else "hourly"
            sec = payload.get(section, {})
            times = sec.get("time", [])
            _validate_time_axis(times, r, section, pname, fid)
            units = payload.get(f"{section}_units", {})
            for var in sec:
                if var == "time":
                    continue
                vals = sec[var]
                if not isinstance(vals, list) or len(vals) != len(times):
                    raise SystemExit(
                        f"[FATAL] {pname} field {fid}: {var} length does not match time axis"
                    )
                if not any(x is not None for x in vals):
                    raise SystemExit(f"[FATAL] {pname} field {fid}: all-null variable {var}")
                unit_label = units.get(var)
                if not isinstance(unit_label, str) or not unit_label.strip():
                    raise SystemExit(f"[FATAL] {pname} field {fid}: missing/empty unit for {var}")
                if var.startswith("wind_speed_10m"):
                    if unit_label.strip().lower() not in MS_WIND_UNITS:
                        raise SystemExit(
                            f"[FATAL] {pname} field {fid}: {var} unit {unit_label!r}; "
                            f"expected m s-1 (fail closed, no silent km/h conversion)"
                        )
            if pname == "archive_era5" and "wind_speed_10m_mean" not in sec:
                raise SystemExit(
                    f"[FATAL] {pname} field {fid}: missing wind_speed_10m_mean; "
                    "a daily maximum or a km/h column is not the u2 forcing"
                )
            by_field.setdefault(fid, {})[pname] = dict(r, file=str(fp), payload=payload)
    missing = [fid for fid, passes in by_field.items() if len(passes) != len(PASSES)]
    if fields is not None:
        missing.extend(fid for fid in fields if fid not in by_field)
    if missing:
        raise SystemExit(f"[FATAL] fields with incomplete passes: {missing}")
    return by_field


def forecast_boundary(recs):
    """Require one consistent first non-null forecast timestamp across all fields."""
    by_field = {}
    key = f"{FC_BASE[0]}_previous_day1"
    for fid, rec in recs.items():
        data = rec["previous_runs_ecmwf_ifs"]["payload"]["hourly"]
        stamps = [str(t) for t, value in zip(data["time"], data[key]) if value is not None]
        if not stamps:
            raise SystemExit(f"[FATAL] field {fid}: no non-null previous-runs timestamps")
        by_field[fid] = min(stamps)
    unique = sorted(set(by_field.values()))
    if len(unique) != 1:
        raise SystemExit(f"[FATAL] inconsistent forecast boundary across fields: {by_field}")
    return unique[0]


def build_daily(rec):
    """Complete daily driver grid from the full-coverage era5 pass; no filling."""
    sec = rec["archive_era5"]["payload"]["daily"]
    times = sec["time"]
    out = {"dates": np.array([str(t)[:10] for t in times], dtype="<U10")}
    for var, key in DAILY_MAP.items():
        vals = np.array(sec[var], dtype=float)
        if not np.isfinite(vals).all():
            raise SystemExit(f"[FATAL] non-finite causal driver {var}")
        out[key] = vals
    u2 = out["wind10_mean_ms"] * (4.87 / math.log(67.8 * 10.0 - 5.42))
    if not np.isfinite(u2).all() or np.any(u2 < 0) or np.any(u2 > 25.0):
        raise SystemExit("[FATAL] u2 outside [0, 25] m s-1 — unit/statistic error, fail closed")
    out["u2"] = u2
    out["ft"] = keating_ft(out["tmean"])
    out["agdd"] = np.cumsum(np.clip(out["tmean"] - TB, 0.0, AGDD_CAP))
    out["s_prior"] = np.full(len(times), np.nan)  # no soil-water balance yet
    return out


def build_forecast(rec):
    """Daily means per valid date × lead from previous-runs hourly values.

    Longer leads have no valid hourly time early in the covered window (day-1 is
    complete, day-7 shorter; Research/22_ §3). Those leading-edge cells are left
    as NaN (genuinely absent), not filled. Once a lead has its first finite day,
    any later gap aborts so a partial lead is never silently accepted.
    """
    data = rec["previous_runs_ecmwf_ifs"]["payload"]["hourly"]
    times = np.array([str(t)[:10] for t in data["time"]], dtype="<U10")
    valid_dates = np.unique(times)
    leads = np.arange(1, 8)
    out = {"dates": valid_dates, "lead": leads}
    for base in FC_BASE:
        grid = np.full((len(valid_dates), len(leads)), np.nan)
        for j, lead in enumerate(leads):
            key = f"{base}_previous_day{int(lead)}"
            if key not in data:
                raise SystemExit(f"[FATAL] previous-runs missing required variable {key}")
            vals = np.array(data[key], dtype=float)
            for i, day in enumerate(valid_dates):
                sel = vals[times == day]
                sel = sel[np.isfinite(sel)]
                if sel.size:
                    grid[i, j] = float(np.mean(sel))
            finite = np.isfinite(grid[:, j])
            if not finite.any():
                raise SystemExit(f"[FATAL] forecast variable {key} has no finite value")
            first = int(np.flatnonzero(finite)[0])
            gaps = np.flatnonzero(~finite[first:])
            if gaps.size:
                first_day = str(valid_dates[first + int(gaps[0])])
                raise SystemExit(
                    f"[FATAL] forecast variable {key} has a gap after its first valid day "
                    f"at {first_day} (lead {lead})"
                )
        out[base.replace("2m", "").replace("_", "") or base] = grid
    return out


def _median_finite(values):
    a = np.array([float(v) for v in values if np.isfinite(float(v))], dtype=float)
    return float(np.median(a)) if a.size else float("nan")


def collapse_observations(rows):
    """Collapse same-day L30/S30 rows into one row with source tags (no double count)."""
    by_date = {}
    seen = set()
    for r in rows:
        date = str(r["date"])[:10]
        sensor = str(r["sensor"])
        key = (date, sensor)
        if key in seen:
            raise SystemExit(f"[FATAL] duplicate observation for date/sensor: {key}")
        if sensor not in {"L30", "S30"}:
            raise SystemExit(f"[FATAL] unsupported observation sensor: {sensor}")
        seen.add(key)
        by_date.setdefault(date, []).append(r)
    out = {"dates": np.array(sorted(by_date), dtype="<U10")}
    for col in OBS_COLS:
        out[col] = np.array([_median_finite([x[col] for x in by_date[d]])
                             for d in out["dates"]], dtype=float)
    if not np.isfinite(out["valid_frac"]).all():
        raise SystemExit("[FATAL] at least one observation date has no finite valid_frac")
    if np.any((out["valid_frac"] < 0) | (out["valid_frac"] > 1)):
        raise SystemExit("[FATAL] valid_frac must be a fraction in [0, 1]")
    out["sources"] = np.array(["|".join(sorted({str(x["sensor"]) for x in by_date[d]}))
                               for d in out["dates"]], dtype="<U16")
    out["sensor_count"] = np.array([len({str(x["sensor"]) for x in by_date[d]}) for d in out["dates"]], dtype=int)
    for sensor, col in (("L30", "BT_K"), ("S30", "RENDVI")):
        out[col] = np.array([_median_finite([x[col] for x in by_date[d] if x["sensor"] == sensor])
                             for d in out["dates"]], dtype=float)
    return out


def build(csv_path, weather_dir, out_dir, fields=None, expected_fields=32):
    """Assemble and write the tensor; returns the manifest dict."""
    import pandas as pd
    by_field = verify_fetch_manifests(weather_dir, fields, expected_fields)
    fids = sorted(by_field)
    if not fids:
        raise SystemExit("[FATAL] no fields selected; refusing to write an empty tensor")
    bd = forecast_boundary(by_field)
    bday = bd[:10]
    csv_path = Path(csv_path)
    provenance_path = csv_path.parent / "run_manifest.json"
    if not provenance_path.is_file():
        raise SystemExit(
            f"[FATAL] missing field-timeseries provenance: {provenance_path}; "
            "rerun field_timeseries.py to create a hashed run manifest"
        )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    observed_hash = sha256_file(csv_path)
    if provenance.get("csv_sha256") != observed_hash:
        raise SystemExit("[FATAL] field_timeseries.csv hash does not match run_manifest.json")
    df = pd.read_csv(csv_path)
    if int(provenance.get("n_rows", -1)) != len(df):
        raise SystemExit("[FATAL] field_timeseries.csv row count does not match run_manifest.json")
    provenance_fields = {int(x) for x in provenance.get("fields", [])}
    if not set(fids).issubset(provenance_fields):
        raise SystemExit("[FATAL] requested fields are absent from field_timeseries run manifest")
    required_columns = {"field", "date", "sensor", *OBS_COLS, "BT_K", "RENDVI"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise SystemExit(f"[FATAL] observations CSV missing columns: {missing_columns}")
    if df.empty:
        raise SystemExit("[FATAL] observations CSV is empty")
    arrays = {"fields": np.array(fids, dtype=int)}
    qa = []
    for fid in fids:
        daily = build_daily(by_field[fid])
        fc = build_forecast(by_field[fid])
        rows = df[df["field"] == fid].to_dict("records")
        if not rows:
            raise SystemExit(f"[FATAL] field {fid}: no satellite observations in CSV")
        obs = collapse_observations(rows)
        pre = np.array([d < bday for d in obs["dates"]])
        if np.any(np.array([d < bday for d in fc["dates"]])):
            raise SystemExit(f"[FATAL] field {fid}: forecast date before boundary {bd}")
        p = f"f{fid}_"
        arrays[p + "daily_dates"] = daily["dates"]
        for k, v in daily.items():
            if k != "dates":
                arrays[p + k] = v
        arrays[p + "obs_dates"] = obs["dates"]
        for k in (*OBS_COLS, "sources", "sensor_count", "BT_K", "RENDVI"):
            arrays[p + k] = obs[k]
        arrays[p + "fc_dates"] = fc["dates"]
        arrays[p + "fc_lead"] = fc["lead"]
        for k, v in fc.items():
            if k not in ("dates", "lead"):
                arrays[p + "fc_" + k] = v
        arrays[p + "label"] = np.array(
            ["true_forecast_risk" if d >= bday else "causal_nowcast_early"
             for d in daily["dates"]], dtype="<U20")
        qa.append({"field": fid, "n_daily": len(daily["dates"]), "n_obs": len(obs["dates"]),
                   "n_dual": int((obs["sensor_count"] == 2).sum()),
                   "n_obs_pre_boundary": int(pre.sum()),
                   "fc_first_date": str(fc["dates"][0]), "fc_last_date": str(fc["dates"][-1])})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "tensor.npz"
    atomic_savez_compressed(npz, **arrays)
    manifest = {
        "created_utc": utc_now(), "git_sha": git_sha(), "python": sys.version.split()[0],
        "command": " ".join(sys.argv), "env": {k: os.environ.get(k) for k in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "inputs": {p: {"batch_manifest_sha256": sha256_file(Path(weather_dir) / f"{p}_batch_manifest.json"),
                       "n_fields": len(by_field)} for p in PASSES},
        "observations_csv": str(csv_path), "observations_sha256": observed_hash,
        "observations_run_manifest": str(provenance_path),
        "observations_run_manifest_sha256": sha256_file(provenance_path),
        "output": str(npz), "output_sha256": sha256_file(npz),
        "fields": fids, "daily_start": str(arrays["f" + str(fids[0]) + "_daily_dates"][0]),
        "daily_end": str(arrays["f" + str(fids[0]) + "_daily_dates"][-1]),
        "forecast_boundary": bd,
        "split_labels": {"pre_boundary": "causal_nowcast_early", "post_boundary": "true_forecast_risk"},
        "s_prior": "NaN (no FAO-56 balance fitted; never filled)",
        "f_T": {"Tb": TB, "Topt": TOPT, "Tceil": TCEIL, "agdd_cap": AGDD_CAP},
        "causal_drivers": "era5 archive only; causal RH/VPD absent (no fill)",
        "dual_collapse": "same-day L30/S30 median with source tags",
        "claim_level": "[Stage-1 inputs — L2 ceiling; not a G2 verdict]",
        "qa": qa,
    }
    write_json(out_dir / "tensor_manifest.json", manifest)
    lines = ["# Stage-1 tensor QA", "", f"Forecast boundary: **{bd}** (verified first non-null; earlier `absent`).",
             "", "| field | daily | obs | dual dates | obs pre-boundary | fc first | fc last |",
             "|---|---:|---:|---:|---:|---|---|"]
    for r in qa:
        lines.append(f"| {r['field']} | {r['n_daily']} | {r['n_obs']} | {r['n_dual']} | "
                     f"{r['n_obs_pre_boundary']} | {r['fc_first_date']} | {r['fc_last_date']} |")
    write_text(out_dir / "tensor_qa.md", "\n".join(lines) + "\n")
    print(f"[tensor] {npz} ({len(fids)} fields, {len(arrays)} arrays)")
    print(f"[tensor] manifest {out_dir / 'tensor_manifest.json'}; QA {out_dir / 'tensor_qa.md'}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="scratch/results/local_run/timeseries/field_timeseries.csv")
    ap.add_argument("--weather-dir", default="scratch/results/weather_stage1")
    ap.add_argument("--out-dir", default="scratch/results/local_run/stage1_tensor")
    ap.add_argument("--fields", default=None, help="comma-separated subset (smoke)")
    args = ap.parse_args(argv)
    fields = {int(x) for x in args.fields.split(",")} if args.fields else None
    build(args.csv, args.weather_dir, args.out_dir, fields)
    return 0


if __name__ == "__main__":
    sys.exit(main())
