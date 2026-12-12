#!/usr/bin/env python3
"""Owner-local inputs shared by the real-data runners.

Every loader is fail-closed: a missing file, a hash mismatch or an unverified
archive aborts before a model sees data. Nothing here writes into Data/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

AUX = Path(__file__).resolve().parent
sys.path.insert(0, str(AUX.parent / "experimental_wcfm"))
sys.path.insert(0, str(AUX.parent))
from local_tools.common import sha256_file  # noqa: E402
from local_tools.stage1_tensor import PASSES, build_daily, verify_fetch_manifests  # noqa: E402
from radiant.real_data import scene_grid  # noqa: E402
from radiant.real_data import farm_pixel_masks as _farm_pixel_masks  # noqa: E402
from run_optical_gates import SENSORS  # noqa: E402
from summarize_r0_signs import summarize_report  # noqa: E402

CAUSAL_PASS = "archive_era5"
HUMIDITY_PASS = "archive_era5_humidity"


def load_proposal(path):
    """Proposal JSON and the SHA-256 of the file it was read from."""
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_weather(weather_dir, farm_ids):
    """Daily drivers per farm from the verified archive, with the provenance a TokenBatch requires.

    Returns ``(weather_by_farm, provenance_by_farm, batch_manifest_sha256)``.
    """
    records = verify_fetch_manifests(weather_dir)  # aborts on a hash, coverage or unit failure
    manifest_path = Path(weather_dir, f"{CAUSAL_PASS}_batch_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_field = {int(r["field"]): r for r in manifest["records"]}
    missing = [int(fid) for fid in farm_ids if int(fid) not in records or int(fid) not in by_field]
    if missing:
        raise SystemExit(f"[FATAL] weather archive has no record for farms {missing}")
    query = parse_qs(urlparse(manifest["url"]).query)
    source = (f"Open-Meteo archive API, pass {CAUSAL_PASS}, models={query.get('models', ['?'])[0]}; "
              "u2 is FAO-56 Eq. 47 of the 10 m daily mean wind")
    digest = sha256_file(manifest_path)
    weather = {int(fid): build_daily(records[int(fid)]) for fid in farm_ids}
    provenance = {int(fid): {"source": source, "manifest_sha256": digest,
                             "fetched_utc": manifest["created_utc"],
                             "coverage_start": by_field[int(fid)]["date_min"],
                             "coverage_end": by_field[int(fid)]["date_max"]}
                  for fid in farm_ids}
    hashes = {name: sha256_file(Path(weather_dir, f"{name}_batch_manifest.json")) for name in PASSES}
    return weather, provenance, hashes


def weather_verification_problems(verification_report, et0_report, weather_dir):
    """The u2 and ET0 checks must both be PASS, and for exactly the archive on disk."""
    problems = []
    recorded = {}
    for name, report in (("Stage-1 weather verification", verification_report), ("ET0 cross-check", et0_report)):
        if not isinstance(report, dict):
            problems.append(f"{name} report is not an object")
            continue
        if report.get("status") != "PASS":
            problems.append(f"{name} did not pass (status={report.get('status')!r})")
        recorded.update(report.get("batch_manifest_sha256") or {})
    for name in sorted(set(PASSES) | {HUMIDITY_PASS}):
        path = Path(weather_dir, f"{name}_batch_manifest.json")
        if name not in recorded or not path.exists() or sha256_file(path) != recorded[name]:
            problems.append(f"no passing check on disk for the current {name} manifest")
    return problems


def decoder_bank(decoder_dir, srf_dir):
    """Frozen five-platform bank whose checkpoints match their passing R0 reports and SRF files.

    The gate criteria are recomputed from the persisted numbers
    (``summarize_report``); a report whose numbers fail is rejected whatever
    its flags say. Returns ``(bank, provenance)``.
    """
    import torch
    from radiant.observations import load_optical_decoder_bank
    paths, provenance = {}, {"checkpoint_sha256": {}, "report_sha256": {}, "srf_sha256": {}}
    for sensor in sorted(SENSORS):
        report_path = Path(decoder_dir) / f"r0_optical_{sensor.lower()}.json"
        checkpoint_path = Path(decoder_dir) / f"r0_optical_{sensor.lower()}.pt"
        srf_path = Path(srf_dir) / SENSORS[sensor]
        if not (report_path.exists() and checkpoint_path.exists() and srf_path.exists()):
            raise SystemExit(f"[FATAL] {sensor}: R0 report, checkpoint or SRF missing under {decoder_dir} / {srf_dir}")
        row = summarize_report(report_path)
        if not row["radiant_gate_passed"]:
            raise SystemExit(f"[FATAL] {sensor}: R0 criteria recomputed from {report_path} do not pass")
        srf_digest = sha256_file(srf_path)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if row["srf_sha256"] != srf_digest or payload.get("srf_sha256") != srf_digest:
            raise SystemExit(f"[FATAL] {sensor}: SRF hash differs between report, checkpoint and {srf_path}")
        paths[sensor] = checkpoint_path
        provenance["checkpoint_sha256"][sensor] = sha256_file(checkpoint_path)
        provenance["report_sha256"][sensor] = sha256_file(report_path)
        provenance["srf_sha256"][sensor] = srf_digest
    return load_optical_decoder_bank(paths), provenance


def farm_masks(farms_geojson, scene_dir, farm_ids, farms_crs):
    """Eroded pixel mask per farm on the archive grid."""
    crs, transform, shape = scene_grid(scene_dir)
    return _farm_pixel_masks(farms_geojson, crs, transform, shape, farm_ids, farms_crs=farms_crs)
