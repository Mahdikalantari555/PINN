#!/usr/bin/env python
"""
Minimal visual outputs for the PISSM scratch prototype.

Two modes:
  * synthetic (default): renders figures from controlled simulated fields.
    Claim level [design-only] [synthetic] — NOT real zarr, NOT G1.
  * local (--zarr PATH): read-only rendering of raw field-median time series
    and acquisition-gap diagnostics from the local HLS zarr. Requires the
    local `geo` environment (zarr, geopandas, rasterio, pandas) and the G1
    owner decision before any interpretation of stress results. Renders
    raw channels only; it does NOT fit/claim stress on real fields.

Minimal deliverables (synthetic):
  fig1_timeline_<scenario>.png  B/s latent panels (synthetic truth),
                                observations, acquisition stems, alert markers
  fig2_gap_histogram.png        acquisition-gap (Delta t) distribution, >45 d marked
  fig3_recovery_diagnostics.png kappa histogram vs truth, bias spread, kappa-alpha scatter
  fig4_alert_burden.png         mean synthetic alert rate by scenario
  synthetic_metrics.json         machine-readable summary

Local deliverables (read-only, after G1 for interpretation):
  local_timeline_<fid>.png      L30/S30 SAVI+EVI2 / NDMI / RENDVI / L30 BT / valid_frac
  fig_local_gap_histogram.png   L30 vs S30 Delta t diagnostics
  local_timeseries_field_<fid>_{l30,s30}.csv
  local_summary.csv             per-sensor date range, Delta t, valid_frac

Run (sandbox/venv, synthetic):
  python scratch/pissm_visualize.py --synthetic --seed 42 --n-trials 12

Run (local geo env, raw channels only):
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/pissm_visualize.py \
      --zarr /home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr \
      --roi  /home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson \
      --fields 13,14 --max-fields 3
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import pissm_scratch as ps  # noqa: E402

# Must match cycles/local_zarr_qc.py (HLS subset grid)
LOCAL_GRID_SHAPE = (100, 164)
LOCAL_TRANSFORM = (30.0, 0.0, 237678.54041693156, 0.0, -30.0, 3435895.7293585395)
L30_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22", "lwir11"]
S30_BANDS = ["blue", "green", "red", "nir08", "nir08a", "rededge05", "rededge06", "rededge07", "swir16", "swir22"]

SCENARIOS = ["control", "gradual", "shock", "transient"]
SYNTHETIC_FIG_SCENARIOS = ["control", "gradual", "shock"]


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def _finite_ratio(num, den):
    out = np.full_like(num, np.nan, dtype=float)
    ok = np.abs(den) > 1e-9
    out[ok] = num[ok] / den[ok]
    return out


def _qa_invalid(fmask):
    # bits: nodata(255), cloud(1), cloud_adjacent(2), cloud_shadow(3), water(4), snow(5)
    return (
        (fmask == 255)
        | (((fmask >> 1) & 1) != 0)
        | (((fmask >> 2) & 1) != 0)
        | (((fmask >> 3) & 1) != 0)
        | (((fmask >> 4) & 1) != 0)
        | (((fmask >> 5) & 1) != 0)
    )


# ------------------------------------------------------------ synthetic figures

def fig_timeline(sim, out_path):
    acq = sim["acq"]
    obs = sim["obs"]
    scenario = sim["scenario"]
    onset = {"gradual": 120, "shock": 180}.get(scenario)
    kap, alp, _ = ps.fit_kappa_alpha(acq, obs[:, 0])
    alerts = ps.dual_filter_alerts(acq, obs, kap, alp)
    zvals = np.array([ps.causal_anomaly_at(acq, obs, k, kap, alp) for k in range(len(acq))])

    fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharex=True)
    ax = axes[0]
    ax.plot(sim["phi"], sim["B_true"], color="tab:blue", lw=2.0, label="B (synthetic truth)")
    ax.scatter(acq, ps.b_from_savi(obs[:, 0]), s=18, color="tab:orange", zorder=3, label="b from SAVI")
    ax.set_ylabel("canopy fraction B")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"[synthetic] PISSM example — scenario={scenario}", loc="left", fontsize=11, fontweight="bold")

    ax = axes[1]
    ax.plot(sim["phi"], sim["s_true"], color="tab:red", lw=2.0, label="s (synthetic stress)")
    ax.set_ylabel("stress s")
    ax.set_ylim(-0.02, 1.0)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[2]
    labels = ["SAVI", "NDMI", "NDRE", "dT"]
    colors = ["tab:green", "tab:cyan", "tab:purple", "tab:brown"]
    for j, (lab, c) in enumerate(zip(labels, colors)):
        ax.plot(acq, obs[:, j], "o-", ms=4, lw=1.2, color=c, label=lab, alpha=0.9)
    ax.set_ylabel("observation")
    ax.legend(loc="best", fontsize=8, ncol=4)

    ax = axes[3]
    ax.plot(acq, zvals, "o-", ms=4, lw=1.4, color="tab:gray", label="anomaly Z")
    ax.axhline(2.5, color="tab:red", ls="--", lw=1.2, label="Z threshold 2.5")
    ax.scatter(acq[alerts], zvals[alerts], marker="x", s=64, color="tab:red", zorder=5, label="alert")
    ax.set_ylabel("anomaly Z")
    ax.set_xlabel("day of year")
    ax.legend(loc="upper left", fontsize=8)

    for ax in axes:
        for t in acq:
            ax.axvline(t, color="0.9", lw=0.5, zorder=0)
        if onset is not None:
            ax.axvline(onset, color="tab:red", ls=":", lw=1.5, alpha=0.8)
    _save(fig, Path(out_path))


def fig_gap_histogram(seed, out_path, n_series=200):
    dts = []
    for i in range(n_series):
        rng = np.random.default_rng(int(seed) * 1000 + i)
        acq = ps.generate_acquisition_dates(rng)
        dts.append(np.diff(acq))
    dt = np.concatenate(dts) if dts else np.array([0])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.arange(0, 62, 2)
    ax.hist(dt, bins=bins, color="tab:blue", edgecolor="white")
    ax.axvline(45, color="tab:red", ls="--", lw=1.5, label="45 d (unassessable gap)")
    frac = float(np.mean(dt > 45))
    ax.set_xlabel("acquisition gap Δt (days)")
    ax.set_ylabel("count")
    ax.set_title(f"[synthetic] Acquisition-gap distribution — {n_series} simulated series "
                 f"(frac>45d={frac:.3f})", loc="left", fontsize=10, fontweight="bold")
    ax.legend()
    _save(fig, Path(out_path))
    return frac


def _collect_synthetic_fits(seed, n_trials, n_fields):
    rng_master = np.random.default_rng(int(seed))
    kappa_true = ps.KAPPA_TRUE
    ks, als, alert_rates = [], [], {s: [] for s in SCENARIOS}
    for trial in range(int(n_trials)):
        rng = np.random.default_rng(int(rng_master.integers(0, 2**31 - 1)))
        for f in range(int(n_fields)):
            alpha_true = float(rng.uniform(0.85, 1.15))
            scenario = SCENARIOS[f % len(SCENARIOS)]
            sim = ps.simulate_field(rng, scenario, kappa_true=kappa_true, alpha_true=alpha_true)
            k, a, _ = ps.fit_kappa_alpha(sim["acq"], sim["obs"][:, 0])
            if np.isnan(k):
                continue
            ks.append(k)
            als.append(a)
            alerts = ps.dual_filter_alerts(sim["acq"], sim["obs"], k, a)
            alert_rates[scenario].append(float(np.mean(alerts)))
    return np.array(ks), np.array(als), {s: (float(np.mean(v)) if v else float("nan"), len(v))
                                         for s, v in alert_rates.items()}


def fig_recovery(seed, out_path, n_trials, n_fields):
    ks, als, _ = _collect_synthetic_fits(seed, n_trials, n_fields)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.ravel()
    axes[0].hist(ks, bins=18, color="tab:blue", edgecolor="white")
    axes[0].axvline(ps.KAPPA_TRUE, color="tab:red", ls="--", lw=2, label=f"true κ={ps.KAPPA_TRUE}")
    axes[0].set_xlabel("κ estimate (/day)")
    axes[0].set_ylabel("count")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].legend(fontsize=8)
    axes[0].set_title("κ recovery distribution", fontsize=9)

    bias = (ks - ps.KAPPA_TRUE) / ps.KAPPA_TRUE * 100.0
    axes[1].hist(bias, bins=18, color="tab:orange", edgecolor="white")
    axes[1].axvline(0.0, color="0.4", lw=1.2)
    axes[1].set_xlabel("relative bias of κ (%)")
    axes[1].set_ylabel("count")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].set_title(f"bias mean={bias.mean():.1f}% (D3 target ≤15%)", fontsize=9)

    axes[2].scatter(als, ks, s=22, alpha=0.75, color="tab:purple")
    axes[2].axvline(1.0, color="0.7", ls=":", lw=1)
    axes[2].axhline(ps.KAPPA_TRUE, color="tab:red", ls="--", lw=1)
    rho = float(np.corrcoef(ks, als)[0, 1]) if len(ks) > 2 and np.std(ks) > 0 and np.std(als) > 0 else float("nan")
    axes[2].set_xlabel("α estimate")
    axes[2].set_ylabel("κ estimate (/day)")
    axes[2].set_title(f"κ–α scatter (corr={rho:.3f})", fontsize=9)

    axes[3].axis("off")
    axes[3].text(0.02, 0.95,
                 "synthetic recovery summary\n"
                 f"n fits           = {len(ks)}\n"
                 f"κ mean           = {ks.mean():.4f}\n"
                 f"κ std            = {ks.std(ddof=1):.4f}\n"
                 f"bias (mean)      = {bias.mean():.1f}%\n"
                 f"corr(κ,α)        = {rho:.3f}\n"
                 "claim level      = [design-only] [synthetic]\n"
                 "NOT a real-zarr D3 evaluation",
                 va="top", family="monospace", fontsize=9)
    fig.subplots_adjust(hspace=0.38, wspace=0.28)
    _save(fig, Path(out_path))
    return {"n_fits": int(len(ks)), "kappa_est_mean": float(ks.mean()),
            "kappa_est_std": float(ks.std(ddof=1)),
            "bias_rel": float((ks.mean() - ps.KAPPA_TRUE) / ps.KAPPA_TRUE),
            "rho_kappa_alpha": rho}


def fig_alert_burden(seed, out_path, n_trials, n_fields):
    _, _, alert_rates = _collect_synthetic_fits(seed, n_trials, n_fields)
    labels = list(alert_rates.keys())
    vals = [alert_rates[s][0] * 100.0 for s in labels]
    ns = [alert_rates[s][1] for s in labels]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(labels, vals, color=["tab:green", "tab:orange", "tab:red", "tab:gray"])
    ax.axhline(5.0, color="tab:red", ls="--", lw=1.3, label="FAR target ≤5% (controls only)")
    for b, v, n in zip(bars, vals, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%\n(n={n})", ha="center", fontsize=8)
    ax.set_ylabel("mean alert rate (%)")
    ax.set_title("[synthetic] Alert burden by scenario — control arm vs stress arms",
                 loc="left", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(vals + [8]) * 1.35)
    ax.legend()
    _save(fig, Path(out_path))
    return {s: {"alert_rate": alert_rates[s][0], "n": alert_rates[s][1]} for s in labels}


def run_synthetic(seed, n_trials, n_fields, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_offset = {"control": 101, "gradual": 202, "shock": 303, "transient": 404}
    for scenario in SYNTHETIC_FIG_SCENARIOS:
        sim_rng = np.random.default_rng(int(seed) + scenario_offset.get(scenario, 0))
        sim = ps.simulate_field(sim_rng, scenario, alpha_true=1.0)
        fig_timeline(sim, out_dir / f"fig1_timeline_{scenario}.png")
    frac45 = fig_gap_histogram(seed, out_dir / "fig2_gap_histogram.png")
    recovery = fig_recovery(seed, out_dir / "fig3_recovery_diagnostics.png", n_trials, n_fields)
    alerts = fig_alert_burden(seed, out_dir / "fig4_alert_burden.png", n_trials, n_fields)
    metrics = {
        "seed": int(seed), "n_trials": int(n_trials), "n_fields": int(n_fields),
        "gap_frac_gt_45d_synthetic": frac45,
        **recovery,
        "alert_burden_by_scenario": alerts,
        "claim_level": "[design-only] [synthetic] — NOT G1, NOT real zarr",
    }
    (out_dir / "synthetic_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[json] {out_dir / 'synthetic_metrics.json'}")
    print("SYNTHETIC ONLY — figures are illustrative, not evidence about real fields.")


# ------------------------------------------------------------ local (raw-only) figures

def _safe_savi(red, nir):
    return _finite_ratio(nir - red, nir + red + 0.5) * 1.5


def _safe_evi2(red, nir):
    return 2.5 * _finite_ratio(nir - red, nir + 2.4 * red + 1.0)


def _safe_ndmi(nir, swir):
    return _finite_ratio(nir - swir, nir + swir)


def _safe_rendvi(red, rededge):
    return _finite_ratio(rededge - red, rededge + red)


def _l30_bt_k(raw):
    # Same conversion as cycles/local_zarr_qc.py (read-only QC)
    return (raw / 0.0001) * 0.01 + 273.15


def _load_local(zarr_path, roi_path, fields, max_fields, out_dir):
    import pandas as pd
    import geopandas as gpd
    from rasterio.features import geometry_mask
    from rasterio.transform import Affine

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transform = Affine(*LOCAL_TRANSFORM)
    z = __import__("zarr").open(str(zarr_path), mode="r")
    roi = gpd.read_file(roi_path).to_crs("EPSG:32639").sort_values("OGC_FID").reset_index(drop=True)
    if fields:
        sel = roi[roi["OGC_FID"].astype(int).isin(fields)]
    else:
        sel = roi.head(int(max_fields))
    if sel.empty:
        raise SystemExit(f"no fields selected (requested={fields}, available OGC_FID head={list(roi['OGC_FID'].head(5))})")

    summary_rows = []
    for _, row in sel.iterrows():
        fid = int(row["OGC_FID"])
        # 2-px (60 m) erosion — matches Research/16_ recommendation
        mask = geometry_mask([row.geometry.buffer(-60.0)], transform=transform,
                             invert=True, out_shape=LOCAL_GRID_SHAPE)
        n_px = int(mask.sum())
        if n_px < 9:
            print(f"[local] field {fid}: only {n_px} px after 2px erosion — skipped")
            continue

        frame = {}
        for sensor, bands, time_key, data_key, fm_key in [
            ("l30", L30_BANDS, "L30", "L30", "L30"),
            ("s30", S30_BANDS, "S30", "S30", "S30"),
        ]:
            times = pd.to_datetime(z[time_key]["time"][:])
            fm_arr = z[fm_key]["fmask"]  # lazy zarr array
            data = z[data_key]["data"]   # lazy zarr array
            idx = {b: bands.index(b) for b in (["red", "nir08", "swir16"] + (["lwir11"] if sensor == "l30" else ["rededge06"]))}
            rows = []
            for i in range(len(times)):
                fm = fm_arr[i]
                inv = _qa_invalid(fm)
                rec = {"date": times[i]}
                vals = {}
                for b, bi in idx.items():
                    band = data[i, bi]
                    valid = mask & ~inv & np.isfinite(band) & (band > 0)
                    vals[b] = float(np.median(band[valid])) if valid.any() else float("nan")
                    if b == "nir08":
                        rec["valid_frac"] = float(valid.sum() / n_px)
                rec["red"], rec["nir08"], rec["swir16"] = vals["red"], vals["nir08"], vals["swir16"]
                rec["SAVI"] = float(_safe_savi(np.array([vals["red"]]), np.array([vals["nir08"]]))[0])
                rec["EVI2"] = float(_safe_evi2(np.array([vals["red"]]), np.array([vals["nir08"]]))[0])
                rec["NDMI"] = float(_safe_ndmi(np.array([vals["nir08"]]), np.array([vals["swir16"]]))[0])
                if sensor == "l30":
                    rec["BT_K"] = float(_l30_bt_k(np.array([vals["lwir11"]]))[0]) if np.isfinite(vals["lwir11"]) else float("nan")
                else:
                    rec["RENDVI"] = float(_safe_rendvi(np.array([vals["red"]]), np.array([vals["rededge06"]]))[0])
                rows.append(rec)
            df = pd.DataFrame(rows)
            csv_path = out_dir / f"local_timeseries_field_{fid}_{sensor}.csv"
            df.to_csv(csv_path, index=False)
            frame[sensor] = df
            dt = np.diff(times.values).astype("timedelta64[D]").astype(int)
            summary_rows.append({
                "field": fid, "sensor": sensor.upper(), "n_scenes": len(times),
                "date_min": str(times.min().date()), "date_max": str(times.max().date()),
                "dt_median": float(np.median(dt)) if len(dt) else None,
                "dt_max": int(dt.max()) if len(dt) else None,
                "dt_gt45_frac": float(np.mean(dt > 45)) if len(dt) else None,
                "valid_frac_median": float(df["valid_frac"].median()),
            })
        _plot_local_field(fid, frame, out_dir / f"local_timeline_{fid}.png")

    pd = __import__("pandas")
    pd.DataFrame(summary_rows).to_csv(out_dir / "local_summary.csv", index=False)
    print(f"[csv] {out_dir / 'local_summary.csv'}")
    print("LOCAL RAW-CHANNEL FIGURES ONLY — no stress claim; interpret after owner G1 decision.")


def _plot_local_field(fid, frame, out_path):
    l30, s30 = frame.get("l30"), frame.get("s30")
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=False)
    sensor_style = [("l30", "L30", "tab:blue"), ("s30", "S30", "tab:orange")]

    ax = axes[0]
    for key, lab, c in sensor_style:
        if frame.get(key) is not None:
            ax.plot(frame[key]["date"], frame[key]["SAVI"], ".-", ms=3, lw=1, color=c, label=f"{lab} SAVI", alpha=0.85)
    ax.set_ylabel("SAVI")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"[local read-only][design-only] Field {fid} — raw channel medians (2-px erosion)",
                 loc="left", fontweight="bold")

    ax = axes[1]
    for key, lab, c in sensor_style:
        if frame.get(key) is not None:
            ax.plot(frame[key]["date"], frame[key]["EVI2"], ".-", ms=3, lw=1, color=c, label=f"{lab} EVI2", alpha=0.85)
    ax.set_ylabel("EVI2")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[2]
    for key, lab, c in sensor_style:
        if frame.get(key) is not None:
            ax.plot(frame[key]["date"], frame[key]["NDMI"], ".-", ms=3, lw=1, color=c, label=f"{lab} NDMI", alpha=0.85)
    ax.set_ylabel("NDMI")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[3]
    if s30 is not None:
        ax.plot(s30["date"], s30["RENDVI"], ".-", ms=3, lw=1, color="tab:green", label="S30 RENDVI", alpha=0.85)
    if l30 is not None:
        ax.plot(l30["date"], l30["BT_K"], ".-", ms=3, lw=1, color="tab:red", label="L30 BT (K)", alpha=0.85)
    ax.set_ylabel("RENDVI / BT (K)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[4]
    for key, lab, c in sensor_style:
        if frame.get(key) is not None:
            ax.bar(frame[key]["date"], frame[key]["valid_frac"], width=3.0, color=c, alpha=0.45, label=f"{lab} valid_frac")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("valid fraction")
    ax.set_xlabel("date")
    ax.legend(fontsize=8, ncol=2)
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    _save(fig, Path(out_path))


def fig_local_gaps(zarr_path, out_path):
    import pandas as pd
    import zarr
    z = zarr.open(str(zarr_path), mode="r")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, sensor in zip(axes, ["L30", "S30"]):
        t = pd.to_datetime(z[sensor]["time"][:])
        dt = np.diff(t.values).astype("timedelta64[D]").astype(int)
        ax.hist(dt, bins=np.arange(0, 62, 2), color="tab:blue", edgecolor="white")
        ax.axvline(45, color="tab:red", ls="--", lw=1.4)
        ax.set_title(f"{sensor}: n={len(dt)+1} scenes, median Δt={np.median(dt) if len(dt) else 'NA'} d, "
                     f"max={dt.max() if len(dt) else 'NA'} d", loc="left", fontsize=9)
        ax.set_xlabel("Δt (days)")
    axes[0].set_ylabel("count")
    _save(fig, Path(out_path))


# ------------------------------------------------------------ entry point

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="render synthetic figures (default if --zarr is absent)")
    ap.add_argument("--zarr", type=str, default=None, help="path to local HLS zarr (read-only)")
    ap.add_argument("--roi", type=str, default="/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson")
    ap.add_argument("--fields", type=str, default=None, help="comma-separated OGC_FID list, e.g. 13,14")
    ap.add_argument("--max-fields", type=int, default=3, help="local mode field cap when --fields is absent")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-trials", type=int, default=12)
    ap.add_argument("--n-fields", type=int, default=6)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args(argv)

    if args.zarr:
        out_dir = Path(args.out_dir or "scratch/results/figures/local")
        fields = [int(x) for x in args.fields.split(",")] if args.fields else None
        fig_local_gaps(args.zarr, out_dir / "fig_local_gap_histogram.png")
        _load_local(args.zarr, args.roi, fields, args.max_fields, out_dir)
        return 0

    out_dir = Path(args.out_dir or "scratch/results/figures/synthetic")
    run_synthetic(args.seed, args.n_trials, args.n_fields, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
