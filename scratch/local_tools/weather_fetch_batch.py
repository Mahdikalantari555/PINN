#!/usr/bin/env python
"""
Batched Stage-1 Open-Meteo fetch (one request for all field centroids).

Open-Meteo docs (Historical Weather API, "latitude longitude" parameter):
  "Multiple coordinates can be comma separated ... the JSON output changes to a
   list of structures." Verified 2026-12-07.

Writes per-field files into ``<out-dir>/field_<fid>/<pass-name>/`` with the same
schema as ``weather_fetch.py`` plus a top-level batch manifest. Fail-closed:
validates every location before writing anything; no synthetic fill, no skipping.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from .common import utc_now, git_sha, sha256_file, write_json
    from . import weather_fetch as wf
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import utc_now, git_sha, sha256_file, write_json
    import weather_fetch as wf


def read_centroids(path):
    locs = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fid, lat, lon = line.split()[:3]
        locs.append((int(fid), float(lat), float(lon)))
    if not locs:
        raise SystemExit(f"[FATAL] no centroids in {path}")
    if len({f for f, _, _ in locs}) != len(locs):
        raise SystemExit("[FATAL] duplicate field id in centroids")
    return locs


def build_batch_url(mode, locs, start, end, args):
    lats = ",".join(f"{lat:.6f}" for _, lat, _ in locs)
    lons = ",".join(f"{lon:.6f}" for _, _, lon in locs)
    if mode == "archive":
        return wf.build_archive_url(lats, lons, start, end,
                                    daily_vars=args.archive_daily,
                                    models=args.archive_models or None,
                                    url=args.archive_url)
    if start < wf.PREVIOUS_RUNS_MIN_DATE:
        raise SystemExit(f"[FATAL] Previous Runs starts {wf.PREVIOUS_RUNS_MIN_DATE}; requested {start}")
    return wf.build_previous_runs_url(lats, lons, start, end,
                                      base_vars=args.previous_base,
                                      url=args.previous_runs_url)


def fetch_json_retry(url, timeout, max_retries=10):
    """HTTP JSON with bounded 429 backoff honouring the API's Retry-After header."""
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": "pinn-stage1-fetch/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < max_retries - 1:
                wait = int(e.headers.get("Retry-After", "30"))
                print(f"[429] chunk retry in {wait}s (attempt {attempt + 1}/{max_retries})", flush=True)
                time.sleep(min(wait, 120))
                continue
            raise SystemExit(f"[FATAL] HTTP {e.code}: {e.read().decode('utf-8')[:300]}")
        except urllib.error.URLError as e:
            if attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                print(f"[net] transient {e}; retry in {wait}s (attempt {attempt + 1}/{max_retries})",
                      flush=True)
                time.sleep(wait)
                continue
            raise SystemExit(f"[FATAL] fetch failed: {e}\nURL: {url}")


def write_batch(payload, locs, mode, pass_name, out_dir, url, python_version="",
                collect=None, final=True):
    if not isinstance(payload, list) or len(payload) != len(locs):
        raise SystemExit(f"[FATAL] expected list of {len(locs)} location payloads, got "
                         f"{type(payload).__name__}/{len(payload) if isinstance(payload, list) else '?'}")
    section = "daily" if mode == "archive" else "hourly"
    records = []
    out_dir = Path(out_dir)
    for (fid, lat, lon), rec in zip(locs, payload):
        n = wf._check_payload(rec, mode)
        t = rec[section]["time"]
        records.append({"field": fid, "lat": lat, "lon": lon, "n_timesteps": n,
                        "date_min": str(t[0]), "date_max": str(t[-1])})
    if not records:
        raise SystemExit("[FATAL] empty batch")
    for rec in records:
        fid, lat, lon = rec["field"], rec["lat"], rec["lon"]
        target = out_dir / f"field_{fid}" / pass_name
        target.mkdir(parents=True, exist_ok=True)
        safe = f"{mode}_{lat:.4f}_{lon:.4f}_{rec['date_min'][:10]}_{rec['date_max'][:10]}.json".replace(":", "")
        fp = target / safe
        idx = records.index(rec)
        fp.write_text(json.dumps(payload[idx]), encoding="utf-8")
        meta = {"mode": mode, "pass_name": pass_name, "url": url, "lat": lat, "lon": lon,
                "start": rec["date_min"], "end": rec["date_max"],
                "n_timesteps": rec["n_timesteps"], "file": str(fp),
                "sha256": sha256_file(fp), "batch_request": True,
                "batch_index": idx, "n_locations": len(locs),
                "retrieved_utc": utc_now(), "git_sha": git_sha(),
                "claim_level": "[Stage 1 fetch — G1 authorized; not a G2 verdict]"}
        rec.update({"file": str(fp), "sha256": meta["sha256"]})
        write_json(target / "provenance_manifest.json",
                   {"created_utc": utc_now(), "records": [meta]})
    if collect is not None:
        collect.extend(records)
    if final:
        write_batch_manifest(out_dir, pass_name, mode, url, collect or records, python_version)
    return records


def write_batch_manifest(out_dir, pass_name, mode, url, records, python_version=""):
    write_json(Path(out_dir) / f"{pass_name}_batch_manifest.json",
               {"created_utc": utc_now(),
                "claim_level": "[Stage 1 fetch — G1 authorized; not a G2 verdict]",
                "batch_request": True, "mode": mode, "pass_name": pass_name,
                "url": url, "n_locations": len(records), "python": python_version,
                "git_sha": git_sha(), "records": records})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--centroids", required=True, help="TSV: fid<TAB>lat<TAB>lon")
    ap.add_argument("--mode", choices=["archive", "previous-runs"], required=True)
    ap.add_argument("--pass-name", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out-dir", default="scratch/results/weather_stage1")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--chunk-size", type=int, default=8,
                    help="locations per request; Open-Meteo enforces 600 API calls/minute")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between chunks")
    ap.add_argument("--archive-url", default=wf.ARCHIVE_URL)
    ap.add_argument("--previous-runs-url", default=wf.PREVIOUS_RUNS_URL)
    ap.add_argument("--archive-daily", default=wf.DEFAULT_ARCHIVE_DAILY)
    ap.add_argument("--archive-models", default=None)
    ap.add_argument("--previous-base", default=wf.DEFAULT_PREVIOUS_BASE)
    args = ap.parse_args(argv)
    locs = read_centroids(args.centroids)
    print(f"[batch] {args.pass_name}: {len(locs)} locations, {args.start} → {args.end}, "
          f"chunk={args.chunk_size}")
    collected = []
    last_url = ""
    for i in range(0, len(locs), args.chunk_size):
        chunk = locs[i:i + args.chunk_size]
        last_url = build_batch_url(args.mode, chunk, args.start, args.end, args)
        payload = fetch_json_retry(last_url, args.timeout)
        write_batch(payload, chunk, args.mode, args.pass_name, args.out_dir, last_url,
                    python_version=sys.version.split()[0], collect=collected, final=False)
        print(f"[batch] chunk {i // args.chunk_size + 1}: {len(chunk)} locations saved", flush=True)
        if i + args.chunk_size < len(locs):
            time.sleep(args.pause)
    write_batch_manifest(args.out_dir, args.pass_name, args.mode, last_url, collected,
                         sys.version.split()[0])
    print(f"[batch] saved {len(collected)} field files; manifest "
          f"{args.out_dir}/{args.pass_name}_batch_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
