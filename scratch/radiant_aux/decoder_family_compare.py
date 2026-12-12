#!/usr/bin/env python3
"""How much do the five gate-passed decoders actually differ?

The R0 runs share one LHS design (same seeds), one architecture and one
training procedure; the targets differ only by spectral response function. This
script quantifies what that means for the evidence:

* relative L2 distance between the normalised SRFs of each sensor pair, per
  shared band, on a common 1 nm grid;
* difference between decoder outputs for the same PROSAIL features on the NBAR
  submanifold, next to the difference between the PROSAIL oracles themselves;
* each decoder's RMSE against its own oracle on those common samples.

It loads local checkpoints (gitignored) and changes no gate or threshold.

Usage:
  PYTHONPATH=scratch/experimental_wcfm:scratch/radiant_aux:. python -X utf8 \
    scratch/radiant_aux/decoder_family_compare.py --out scratch/results/radiant_decoder_families.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experimental_wcfm"))
sys.path.insert(0, str(HERE))
from radiant.observations import SpectralResponse, load_optical_decoder_bank, prosail_reference, sample_prosail_features  # noqa: E402
from run_optical_gates import SENSORS, SHARED_SRF_BANDS  # noqa: E402

PAIRS = (("L8_OLI", "L9_OLI"), ("S2A_MSI", "S2B_MSI"), ("S2A_MSI", "S2C_MSI"), ("S2B_MSI", "S2C_MSI"),
         ("L8_OLI", "S2A_MSI"), ("L9_OLI", "S2C_MSI"))


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("scratch/results/radiant_r0_optical/v3"))
    p.add_argument("--srf-dir", type=Path, default=HERE / "srf")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    sensors = sorted(SENSORS)
    srf = {s: SpectralResponse.from_npz(args.srf_dir / SENSORS[s]).select_bands(SHARED_SRF_BANDS[s]) for s in sensors}
    bands = list(SHARED_SRF_BANDS[sensors[0]])

    grid = np.arange(400.0, 2500.01, 1.0)
    response = {}
    for s in sensors:
        r = np.stack([np.interp(grid, srf[s].wavelengths_nm, srf[s].response[i]) for i in range(len(bands))])
        response[s] = r / r.sum(axis=1, keepdims=True)

    def relative_l2(a, b):
        return float(np.sqrt(np.sum((a - b) ** 2)) / np.sqrt(np.sum(a ** 2)))

    srf_distance = {f"{a}__{b}": {band: round(relative_l2(response[a][i], response[b][i]), 5)
                                  for i, band in enumerate(bands)} for a, b in PAIRS}

    x = sample_prosail_features(args.n, seed=args.seed)
    x[:, 10] = 0.0
    x[:, 11] = 0.0                                     # NBAR submanifold: nadir view, no relative azimuth
    bank = load_optical_decoder_bank({s: args.checkpoint_dir / f"r0_optical_{s.lower()}.pt" for s in sensors})
    prediction, oracle, checkpoint_sha = {}, {}, {}
    with torch.no_grad():
        for s in sensors:
            prediction[s] = bank[s](torch.as_tensor(x, dtype=torch.float32)).numpy()
            oracle[s] = np.concatenate([prosail_reference(x[i:i + 500], srf[s]) for i in range(0, len(x), 500)])
            checkpoint_sha[s] = hashlib.sha256((args.checkpoint_dir / f"r0_optical_{s.lower()}.pt").read_bytes()).hexdigest()

    decoder = {}
    for a, b in PAIRS:
        d, o = np.abs(prediction[a] - prediction[b]), np.abs(oracle[a] - oracle[b])
        decoder[f"{a}__{b}"] = {
            "decoder_abs_diff_mean_by_band": dict(zip(bands, np.round(d.mean(axis=0), 5).tolist())),
            "decoder_abs_diff_p99_all_bands": round(float(np.percentile(d, 99)), 5),
            "oracle_abs_diff_mean_by_band": dict(zip(bands, np.round(o.mean(axis=0), 6).tolist())),
            "oracle_abs_diff_max": round(float(o.max()), 6)}
    own = {s: dict(zip(bands, np.round(np.sqrt(np.mean((prediction[s] - oracle[s]) ** 2, axis=0)), 5).tolist()))
           for s in sensors}
    payload = {
        "schema_version": "radiant-decoder-family-compare-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(),
        "n_common_prosail_samples": int(len(x)), "seed": args.seed, "geometry": "tto=0, psi=0 (NBAR submanifold)",
        "selected_srf_bands": {s: list(SHARED_SRF_BANDS[s]) for s in sensors},
        "checkpoint_sha256": checkpoint_sha, "bands": bands,
        "srf_relative_l2": srf_distance, "decoder_vs_decoder": decoder,
        "decoder_rmse_against_own_oracle_by_band": own,
        "decoder_rmse_max_band": {s: max(v.values()) for s, v in own.items()},
        "rmse_limit": 0.01,
        "claim": ("the five R0 runs share one design and differ only by SRF; they are evidence for two sensor "
                  "families plus per-SRF fits, not five independent confirmations. PROSAIL/SRF oracle only"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for key, row in decoder.items():
        print(f"[families] {key}: decoder mean|diff|<= {max(row['decoder_abs_diff_mean_by_band'].values()):.5f} "
              f"p99={row['decoder_abs_diff_p99_all_bands']} | oracle max {row['oracle_abs_diff_max']}")
    print(f"[families] own-oracle max-band RMSE {payload['decoder_rmse_max_band']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
