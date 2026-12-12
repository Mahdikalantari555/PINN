#!/usr/bin/env python
"""
Stage-1 Open-Meteo fetch + provenance (execute ONLY on the local workstation after G1).

NOT runnable meaningfully in the cloud sandbox (host not allow-listed there); the owner
runs this under the `geo` env. Fail-closed: any HTTP/API error, missing coverage, or
all-NaN variable aborts non-zero. No silent imputation.

Endpoints are defaults matching Research/18_ and MUST be re-verified against official
docs at fetch time (Open-Meteo terms/models can change). Use --archive-url /
--previous-runs-url to override without editing code.

Verified 2026-12-07 against https://open-meteo.com/en/docs/ecmwf-api : the IFS HRES
model identifier is ``ecmwf_ifs`` (not ``ecmwf_ifs_hres``), and current variable names
are ``wind_speed_10m`` / ``wind_speed_10m_max``. The old ids returned HTTP 400.
"""
import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from .common import utc_now, git_sha, sha256_file, write_json
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import utc_now, git_sha, sha256_file, write_json

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_MIN_DATE = "2024-03-01"
# shortcut: doc-verified model id (legacy ecmwf_ifs_hres -> HTTP 400), 2026-12-07; upgrade trigger = API error
PREVIOUS_RUNS_MODEL = "ecmwf_ifs"

DEFAULT_ARCHIVE_DAILY = ("temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
                         "precipitation_sum,et0_fao_evapotranspiration,"
                         "shortwave_radiation_sum,wind_speed_10m_mean")
DEFAULT_PREVIOUS_BASE = ("temperature_2m,relative_humidity_2m,vapour_pressure_deficit,"
                         "et0_fao_evapotranspiration,shortwave_radiation,precipitation,wind_speed_10m")


def _http_json(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "pinn-stage1-fetch/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body = resp.read().decode("utf-8")
    except urllib.error.URLError as e:
        raise SystemExit(f"[FATAL] fetch failed: {e}\nURL: {url}")
    if status != 200:
        raise SystemExit(f"[FATAL] HTTP {status} for {url}\n{body[:500]}")
    data = json.loads(body)
    if isinstance(data, dict) and data.get("error"):
        raise SystemExit(f"[FATAL] API error for {url}: {data}")
    return data


def build_archive_url(lat, lon, start, end, daily_vars=DEFAULT_ARCHIVE_DAILY,
                      models=None, url=ARCHIVE_URL):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "daily": daily_vars, "timezone": "UTC", "wind_speed_unit": "ms"}
    if models:
        params["models"] = models
    return f"{url}?{urllib.parse.urlencode(params)}"


def build_previous_runs_url(lat, lon, start, end, base_vars=DEFAULT_PREVIOUS_BASE,
                            leads=(1, 2, 3, 4, 5, 6, 7), url=PREVIOUS_RUNS_URL):
    if start < PREVIOUS_RUNS_MIN_DATE:
        raise SystemExit(f"[FATAL] Previous Runs starts {PREVIOUS_RUNS_MIN_DATE}; requested {start}. "
                         "2020–2023 must stay causal_nowcast_early, not true_forecast_risk.")
    expanded = ",".join(f"{v}_previous_day{n}" for n in leads for v in base_vars.split(","))
    # The forecast-wind columns feed the same m s-1 contract as the causal
    # forcing. Request m/s explicitly rather than accepting the API's km/h
    # default and converting silently downstream (auditor H4).
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": expanded, "timezone": "UTC", "models": PREVIOUS_RUNS_MODEL,
              "wind_speed_unit": "ms"}
    return f"{url}?{urllib.parse.urlencode(params)}"


def _check_payload(data, mode):
    section = data.get("daily" if mode == "archive" else "hourly")
    if not isinstance(section, dict) or not section.get("time"):
        raise SystemExit(f"[FATAL] payload missing {mode}.time — response: {str(data)[:400]}")
    n = len(section["time"])
    for key, values in section.items():
        if key == "time":
            continue
        vals = values or []
        if len(vals) != n:
            raise SystemExit(f"[FATAL] length mismatch for {key}: {len(vals)} vs {n}")
        if all(v is None for v in vals):
            raise SystemExit(f"[FATAL] variable {key} is all-null; refusing silent fill")
    return n


def fetch_one(mode, lat, lon, start, end, out_dir, args):
    if mode == "archive":
        url = build_archive_url(lat, lon, start, end, args.archive_daily, args.archive_models, args.archive_url)
    else:
        url = build_previous_runs_url(lat, lon, start, end, args.previous_base, tuple(range(1, 8)), args.previous_runs_url)
    print(f"[fetch] {mode}: {start} → {end}  ({lat:.4f}, {lon:.4f})")
    data = _http_json(url, timeout=args.timeout)
    n = _check_payload(data, mode)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = f"{mode}_{lat:.4f}_{lon:.4f}_{start}_{end}.json".replace(":", "")
    fp = out_dir / safe
    fp.write_text(json.dumps(data), encoding="utf-8")
    rec = {"mode": mode, "url": url, "lat": lat, "lon": lon, "start": start, "end": end,
           "n_timesteps": n, "file": str(fp), "sha256": sha256_file(fp),
           "retrieved_utc": utc_now(), "git_sha": git_sha()}
    print(f"[saved] {fp}  ({n} steps, sha256={rec['sha256'][:12]}…)")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--mode", choices=["archive", "previous-runs", "both"], default="both")
    ap.add_argument("--smoke", action="store_true", help="fetch a single month only (2020-01 / 2024-03)")
    ap.add_argument("--out-dir", default="scratch/results/weather_stage1")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--archive-url", default=ARCHIVE_URL)
    ap.add_argument("--previous-runs-url", default=PREVIOUS_RUNS_URL)
    ap.add_argument("--archive-daily", default=DEFAULT_ARCHIVE_DAILY)
    ap.add_argument("--archive-models", default=None, help="e.g. era5_land or ecmwf_ifs; verify at fetch time")
    ap.add_argument("--previous-base", default=DEFAULT_PREVIOUS_BASE)
    args = ap.parse_args(argv)
    manifest = []
    if args.mode in ("archive", "both"):
        arch_start, arch_end = ("2020-01-01", "2020-01-31") if args.smoke else (args.start, args.end)
        manifest.append(fetch_one("archive", args.lat, args.lon, arch_start, arch_end, args.out_dir, args))
    if args.mode in ("previous-runs", "both"):
        manifest.append(fetch_one("previous-runs", args.lat, args.lon,
                                  PREVIOUS_RUNS_MIN_DATE if args.smoke else max(args.start, PREVIOUS_RUNS_MIN_DATE),
                                  "2024-03-31" if args.smoke else args.end, args.out_dir, args))
    write_json(Path(args.out_dir) / "provenance_manifest.json",
               {"created_utc": utc_now(), "claim_level": "[Stage 1 fetch — requires G1 scope record]",
                "records": manifest})
    return 0


if __name__ == "__main__":
    sys.exit(main())
