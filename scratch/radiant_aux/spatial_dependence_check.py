#!/usr/bin/env python3
"""Between-farm spatial dependence of clear HLS observations (read-only).

Post-hoc diagnostic for the RADIANT split embargo. For every clear scene it
computes per-farm means of the six shared bands (farm polygon, pixel centres
inside, one-pixel erosion; Fmask bits 1-4 excluded; same validity rule as the
training tokens), expresses each farm as an anomaly from the scene mean over
the farms examined, and correlates farm pairs across their common scenes.

If neighbouring farms are no more correlated than distant ones, a distance
embargo inside the estate removes nothing measurable. If they are, the
dependence that an enforced embargo leaves behind is quantified.

Image covariates only: no model output, no label. By default only the train and
calibration farms are read, so no validation/test farm pixel enters here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

AUX = Path(__file__).resolve().parent
sys.path.insert(0, str(AUX.parent / "experimental_wcfm"))
from radiant.real_data import farm_pixel_masks as _package_masks  # noqa: E402
from radiant.tokens import HLS_BANDS, discover_scenes, load_scene  # noqa: E402
import propose_split_blocks as split  # noqa: E402

DISTANCE_CLASSES_M = ((0, 30), (30, 70), (70, 300), (300, 1000), (1000, float("inf")))
OWNER = split.VARIANTS["owner-v1"]


def farm_pixel_masks(roi_path, crs, transform, shape, farms):
    """Package implementation (pixel centres inside, one-pixel erosion), on the split's farm geometry."""
    return _package_masks(roi_path, crs, transform, shape, farms)

DEFAULT_FARMS = sorted(OWNER[split.PARTITIONS["train"]] + OWNER[split.PARTITIONS["calibration"]])


def scene_farm_means(scene, masks, min_pixels):
    """Mean reflectance per farm over valid pixels; NaN when fewer than `min_pixels`."""
    out = np.full((len(masks), len(HLS_BANDS)), np.nan)
    for i, mask in enumerate(masks.values()):
        pixels = mask & scene.valid
        if int(pixels.sum()) >= min_pixels:
            out[i] = scene.reflectance[pixels].mean(axis=0)
    return out


def farm_anomaly_correlations(values, min_common=30):
    """Correlation of scene-mean anomalies between farms. `values` is [scenes, farms]."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2:
        raise ValueError("values must be [scenes, farms]")
    centred = x - np.nanmean(x, axis=1, keepdims=True)
    n = x.shape[1]
    correlation = np.full((n, n), np.nan)
    common = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            ok = np.isfinite(centred[:, i]) & np.isfinite(centred[:, j])
            common[i, j] = common[j, i] = int(ok.sum())
            if ok.sum() >= min_common and centred[ok, i].std() > 0 and centred[ok, j].std() > 0:
                correlation[i, j] = correlation[j, i] = float(np.corrcoef(centred[ok, i], centred[ok, j])[0, 1])
    return correlation, common


def class_summary(correlation, distances):
    """Mean/median pair correlation per distance class (upper triangle only)."""
    i, j = np.triu_indices(correlation.shape[0], k=1)
    r, d = correlation[i, j], distances[i, j]
    rows = []
    for low, high in DISTANCE_CLASSES_M:
        selected = np.isfinite(r) & (d >= low) & (d < high)
        rows.append({"class_m": [low, None if np.isinf(high) else high], "n_pairs": int(selected.sum()),
                     "mean_r": float(r[selected].mean()) if selected.any() else None,
                     "median_r": float(np.median(r[selected])) if selected.any() else None,
                     "min_r": float(r[selected].min()) if selected.any() else None,
                     "max_r": float(r[selected].max()) if selected.any() else None})
    return rows


def permutation_pvalue(correlation, distances, *, near=(0, 30), far=(300, float("inf")),
                       n_perm=10_000, seed=0):
    """Test near-minus-far mean correlation against random relabelling of farms.

    Pairs share farms, so they are not independent; the whole labelling is
    permuted instead of resampling pairs.
    """
    i, j = np.triu_indices(correlation.shape[0], k=1)
    d, r = distances[i, j], correlation[i, j]

    def contrast(order):
        rr = r if order is None else correlation[order[i], order[j]]
        near_sel = np.isfinite(rr) & (d >= near[0]) & (d < near[1])
        far_sel = np.isfinite(rr) & (d >= far[0]) & (d < far[1])
        if not near_sel.any() or not far_sel.any():
            return np.nan
        return float(rr[near_sel].mean() - rr[far_sel].mean())

    observed = contrast(None)
    if not np.isfinite(observed):
        raise ValueError("near and far classes both need correlated pairs")
    rng = np.random.default_rng(seed)
    null = np.array([contrast(rng.permutation(correlation.shape[0])) for _ in range(int(n_perm))])
    null = null[np.isfinite(null)]
    return {"contrast_near_minus_far": observed, "near_class_m": list(near), "far_class_m": list(far),
            "n_permutations": int(len(null)), "null_mean": float(null.mean()), "null_std": float(null.std()),
            "p_two_sided": float((np.sum(np.abs(null) >= abs(observed)) + 1) / (len(null) + 1))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roi", type=Path, required=True, help="farm polygons GeoJSON (OGC_FID + geometry)")
    p.add_argument("--archive", type=Path, required=True, help="HLS scene archive directory")
    p.add_argument("--angles", type=Path, default=AUX / "angles")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--farms", type=int, nargs="+", default=DEFAULT_FARMS)
    p.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023])
    p.add_argument("--min-pixels", type=int, default=20)
    p.add_argument("--min-common", type=int, default=30)
    p.add_argument("--n-perm", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import rasterio
    farms = sorted(set(args.farms))
    scenes = [s for s in discover_scenes(args.archive) if int(s.name[:4]) in set(args.years)]
    if not scenes:
        raise SystemExit("[dependence] no scenes in the requested years")
    with rasterio.open(scenes[0] / "blue.tif") as src:
        grid = (src.crs, src.transform, src.shape)
    masks = farm_pixel_masks(args.roi, grid[0], grid[1], grid[2], farms)
    rows, dates, products, skipped = [], [], [], []
    for scene_dir in scenes:
        try:
            scene = load_scene(scene_dir, angles_dir=args.angles)
        except Exception as exc:  # recorded, never silently dropped
            skipped.append({"scene": scene_dir.name, "error": str(exc)})
            continue
        if scene.reflectance.shape[:2] != grid[2]:
            skipped.append({"scene": scene_dir.name, "error": "grid differs from the first scene"})
            continue
        rows.append(scene_farm_means(scene, masks, args.min_pixels))
        dates.append(scene.date)
        products.append(scene.product)
    values = np.asarray(rows, dtype=float)                       # [scenes, farms, 6]
    nir, red, swir = values[..., 3], values[..., 2], values[..., 4]
    variables = {"nir08": nir, "swir16": swir, "ndvi": (nir - red) / (nir + red)}

    polygons, _ = split.load_projected_farms(json.loads(args.roi.read_bytes()))
    distances = np.array([[0.0 if a == b else polygons[a].distance(polygons[b]) for b in farms] for a in farms])
    report = {"schema_version": "radiant-spatial-dependence-v1",
              "generated_utc": datetime.now(timezone.utc).isoformat(),
              "roi": str(args.roi), "roi_sha256": hashlib.sha256(args.roi.read_bytes()).hexdigest(),
              "archive": str(args.archive), "angles_dir": str(args.angles), "years": sorted(set(args.years)),
              "farms": farms, "n_scenes_requested": len(scenes), "n_scenes_used": len(rows),
              "date_range": [min(dates), max(dates)] if dates else None,
              "scene_products": {k: int(v) for k, v in zip(*np.unique(products, return_counts=True))},
              "skipped_scenes": skipped, "min_clear_pixels": args.min_pixels,
              "min_common_scenes": args.min_common, "distance_classes_m": [list(c) for c in DISTANCE_CLASSES_M],
              "eroded_pixel_counts": dict(zip(map(str, farms), (int(m.sum()) for m in masks.values()))),
              "observed_scene_fraction_per_farm": dict(zip(map(str, farms), np.round(np.isfinite(values[..., 0]).mean(axis=0), 3).tolist())),
              "variables": {}, "seed": args.seed,
              "claim": ("post-hoc covariate diagnostic of between-farm dependence inside the estate; "
                        "no model output, no label; it does not make partitions independent in weather")}
    for name, series in variables.items():
        correlation, common = farm_anomaly_correlations(series, args.min_common)
        report["variables"][name] = {
            "by_distance_class": class_summary(correlation, distances),
            "permutation_test": permutation_pvalue(correlation, distances, n_perm=args.n_perm, seed=args.seed),
            "pair_correlations": [{"farm_ids": [farms[i], farms[j]],
                                   "distance_m": round(float(distances[i, j]), 2),
                                   "common_scenes": int(common[i, j]),
                                   "r": None if not np.isfinite(correlation[i, j]) else round(float(correlation[i, j]), 4)}
                                  for i, j in zip(*np.triu_indices(len(farms), k=1))]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, block in report["variables"].items():
        cells = " | ".join(f"{row['class_m'][0]}-{row['class_m'][1]} m: n={row['n_pairs']} r="
                           f"{row['mean_r'] if row['mean_r'] is None else round(row['mean_r'], 3)}"
                           for row in block["by_distance_class"])
        print(f"[dependence] {name}: {cells} | near-far={block['permutation_test']['contrast_near_minus_far']:.3f} "
              f"p={block['permutation_test']['p_two_sided']:.4f}")
    print(f"[dependence] scenes used {len(rows)}/{len(scenes)}, skipped {len(skipped)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
