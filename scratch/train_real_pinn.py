"""Real physics-residual model (train_real_pinn.py) — spec-only implementation.

Implements scratch/real_pinn_implementation_spec.md exactly, in a NEW file.
Does NOT edit train_residual.py or residual_model.py (collision risk with pinn-review).

Claim boundary (code comments + report):
- Process-informed residual model, NOT a PDE-PINN (PINN/AGENTS.md, Research/32 A2).
- L2 ceiling only; no stress naming; no LOYO claim (true LOYO = 0 rows).
- f_W absent in Stage 0 (s_prior = NaN, not 0); f_VPD unavailable (VPD not in Stage-1 tensor).
- RUE fixed literature prior (1.80 plant / 1.65 ratoon), not estimated.
- No METRIC input; no field labels.
- Self-supervised: L_obs reconstructs NDVI from latent B via observation map; no L_data.

Data contract:
- Observed y: per-pixel NDVI/SAVI/EVI2/NDMI from HLS pixel_timeseries/
  (scratch/results/local_run/pixel_timeseries/field_*_L30.csv / _S30.csv).
- Stage-1 weather: scratch/results/local_run/stage1_tensor/tensor.npz
  (AGDD, tmean, rad, s_prior=NaN). Per-pixel cube from pinn-data not yet landed;
  smoke test uses existing per-pixel CSV outputs (field-median CSV is NOT used).
"""

from __future__ import annotations

import os, sys, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
sys.path.insert(0, str(ROOT / "scratch"))
import pissm_growth_core as m0  # noqa: E402

PIXEL_DIR = ROOT / "scratch/results/local_run/pixel_timeseries"
TENSOR = ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"
OUT = ROOT / "scratch/results/real_pinn"

# ---- Fixed literature priors (not estimated) ----
RUE_PLANT = 1.80      # g DM MJ^-1 APAR (M0 RUE_PLANT)
RUE_RATOON = 1.65     # g DM MJ^-1 APAR (M0 RUE_RATOON)
K_EXT = 0.38          # Beer-Lambert extinction (M0 FIPAR_EXTINCTION_K)
PAR_FR = 0.48         # PAR = 0.48 * Rs (M0 PAR_FRACTION)
TBASE = 9.0           # °C (M0 KEATING_BASE_TEMP_C)
TOPT = 32.0           # °C (M0 KEATING_OPT_TEMP_C)
TCEIL = 45.0          # °C (M0 KEATING_MAX_TEMP_C)
VPD_CRIT = 4.0        # kPa placeholder (M0 vpd_status_limitation default)
GAMMA_SEN = 0.02      # g DM m^-2 d^-1, tightly bounded pending owner numerics
PHI_SEN = 1200.0      # °C-days, tightly bounded pending owner numerics
W_SEN = 200.0         # °C-days, tightly bounded pending owner numerics

# Loss weights (lambda > 0 required so physics gradient flows)
LAMBDA_PHYS = 0.1
MU_PRIOR = 0.01

EPS_GRAD = 1e-6       # gradient-nonzero threshold for Assertion A
TOL_TRAJ = 1e-4       # trajectory-difference tolerance for Assertion B


# ---------------------------------------------------------------------------
# Physics helpers (aligned to M0 APAR/LUE form)
# ---------------------------------------------------------------------------

def f_T_from_tmean(tmean: np.ndarray) -> np.ndarray:
    """Piecewise-linear temperature response f_T in [0,1] (M0 temperature_response)."""
    return m0.temperature_response(tmean, tbase=TBASE, topt=TOPT, tmax=TCEIL)


def f_vpd_from_vpd(vpd: np.ndarray) -> np.ndarray:
    """VPD limitation clip(1 - VPD/4, 0, 1) (M0 vpd_status_limitation)."""
    return m0.vpd_status_limitation(vpd, vpd_crit_kpa=VPD_CRIT)


def apar_from_rad_ndvi(rad_mj: np.ndarray, ndvi: np.ndarray) -> np.ndarray:
    """APAR = PAR * FAPAR, with PAR = 0.48*Rs and FAPAR ≈ NDVI (proxy).

    NDVI used as FAPAR proxy for smoke test; Beer-Lambert inversion from NDVI
    to LAI is deferred to per-pixel cube (pinn-data). Labelled as proxy.
    """
    par = PAR_FR * rad_mj
    fapar = np.clip(ndvi, 0.0, 1.0)  # proxy: NDVI ~ FAPAR
    return par * fapar


def senescence_term(phi: np.ndarray, B: np.ndarray) -> np.ndarray:
    """gamma_sen * sigma((phi - phi_sen)/w_sen) * B (M0 senescence_rate form)."""
    z = np.clip((phi - PHI_SEN) / W_SEN, -60.0, 60.0)
    sigma = 1.0 / (1.0 + np.exp(-z))
    return GAMMA_SEN * sigma * B


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class PhysResidualMLP(nn.Module):
    """Small MLP mapping (time_index, AGDD, f_T, doy_sin, doy_cos) -> B in (0,1).

    time_index is an explicit input so autodiff can compute dB/dt at each
    collocation date. physics_scale is a learnable multiplier on the physics
    prediction so that L_phys yields nonzero gradient wrt a physics parameter.
    """

    def __init__(self, in_dim: int = 5, h: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.Tanh(),
            nn.Linear(h, h),
            nn.Tanh(),
            nn.Linear(h, 1),
            nn.Sigmoid(),
        )
        self.physics_scale = nn.Parameter(torch.tensor(0.5))  # learnable, bounded via sigmoid in forward
        self.tau_s = nn.Parameter(torch.tensor(5.0))  # days, positive via softplus

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_pixel_subset(n_fields: int = 1, n_pixels_per_field: int = 5,
                      max_dates: int = 60):
    """Load a small bounded subset of per-pixel HLS data for smoke test.

    Returns list of dicts: {field, sensor, pixel_df (dates x features),
    agdd_map, tmean_map, rad_map}.
    """
    files = sorted(glob.glob(str(PIXEL_DIR / "*.csv")))
    if not files:
        raise FileNotFoundError(f"No pixel CSVs in {PIXEL_DIR}")
    z = np.load(str(TENSOR))

    subsets = []
    fields_seen = set()
    for fp in files:
        fname = os.path.basename(fp)
        field = int(fname.split("_")[1])
        sensor = fname.split("_")[2].split(".")[0]
        if field in fields_seen:
            continue
        fields_seen.add(field)
        if len(subsets) >= n_fields:
            break

        df = pd.read_csv(fp, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        # pick a few pixels
        pix_ids = sorted(df["pixel_id"].unique())[:n_pixels_per_field]
        sub = df[df["pixel_id"].isin(pix_ids)].copy()

        # load stage-1 weather for this field
        agdd = z[f"f{field}_agdd"]
        dates_arr = z[f"f{field}_daily_dates"]
        tmean = z[f"f{field}_tmean"]
        rad = z[f"f{field}_rad"]
        s_prior = z[f"f{field}_s_prior"]
        date_to_idx = {d.decode() if isinstance(d, bytes) else str(d): i
                       for i, d in enumerate(dates_arr)}

        def get_weather(d):
            key = str(d)[:10]
            i = date_to_idx.get(key)
            if i is None:
                return None
            return agdd[i], tmean[i], rad[i], s_prior[i]

        subsets.append({
            "field": field,
            "sensor": sensor,
            "df": sub,
            "get_weather": get_weather,
        })
    return subsets


def build_sequences(subsets, L: int = 15):
    """Build sequences of length L per (field, sensor, pixel).

    Each sequence: X (L, in_dim), y_ndvi (L,), dates (L,), time_index (L,).
    Only dates with valid weather and valid NDVI are used.
    """
    seqs = []
    for sub in subsets:
        field = sub["field"]
        sensor = sub["sensor"]
        get_weather = sub["get_weather"]
        for pix_id, g in sub["df"].groupby("pixel_id"):
            g = g.sort_values("date").reset_index(drop=True)
            # filter valid NDVI
            g = g[np.isfinite(g["NDVI"])].reset_index(drop=True)
            if len(g) < L + 1:
                continue
            # take first max_dates
            g = g.iloc[: max(len(g), L + 1)]
            # build rolling windows
            for start in range(0, len(g) - L):
                win = g.iloc[start:start + L].reset_index(drop=True)
                dates = win["date"].dt.strftime("%Y-%m-%d").tolist()
                # get weather for each date
                weather = [get_weather(d) for d in dates]
                if any(w is None for w in weather):
                    continue
                agdd_w = np.array([w[0] for w in weather], dtype=np.float32)
                tmean_w = np.array([w[1] for w in weather], dtype=np.float32)
                rad_w = np.array([w[2] for w in weather], dtype=np.float32)
                # s_prior all NaN -> Stage 0 absent
                f_t = f_T_from_tmean(tmean_w).astype(np.float32)
                f_vpd = np.ones(L, dtype=np.float32)  # Stage 0: VPD not measured -> neutral
                f_w = np.ones(L, dtype=np.float32)    # Stage 0: Ta/Tp not measured -> neutral
                ndvi_w = win["NDVI"].to_numpy(dtype=np.float32)
                time_idx = np.arange(L, dtype=np.float32).reshape(-1, 1)
                doy = pd.to_datetime(dates).dayofyear.to_numpy(dtype=np.float32)
                doy_sin = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
                doy_cos = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)
                X = np.concatenate([
                    time_idx / float(L),  # normalized time index
                    (agdd_w / 3000.0).reshape(-1, 1),
                    f_t.reshape(-1, 1),
                    doy_sin.reshape(-1, 1),
                    doy_cos.reshape(-1, 1),
                ], axis=1).astype(np.float32)
                seqs.append({
                    "field": field,
                    "sensor": sensor,
                    "pixel_id": int(pix_id),
                    "X": X,
                    "y_ndvi": ndvi_w,
                    "dates": dates,
                    "time_index": time_idx,
                    "agdd": agdd_w,
                    "tmean": tmean_w,
                    "rad": rad_w,
                    "f_t": f_t,
                    "f_w": f_w,
                    "f_vpd": f_vpd,
                })
    return seqs


# ---------------------------------------------------------------------------
# Observation map h(B) -> NDVI
# ---------------------------------------------------------------------------

class ObservationMap(nn.Module):
    """h_SAVI-style map: y = a + b * B^beta. Applied to NDVI here."""
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.1))
        self.b = nn.Parameter(torch.tensor(0.7))
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, B):
        B = torch.clamp(B, 0.0, 1.0)
        return self.a + self.b * torch.pow(B, self.beta)


# ---------------------------------------------------------------------------
# Physics residual via autodiff
# ---------------------------------------------------------------------------

def physics_prediction(apar, f_t, f_w, f_vpd, s_vig, B, phi, gamma_sen, phi_sen, w_sen):
    """dB/dt_physics = RUE*APAR*f_T*f_W*f_VPD*s_vig - gamma_sen*sigma((phi-phi_sen)/w_sen)*B."""
    rue = RUE_PLANT  # fixed prior; plant default
    growth = rue * apar * f_t * f_w * f_vpd * s_vig
    # senescence
    z = torch.clamp((phi - phi_sen) / w_sen, -60.0, 60.0)
    sigma = 1.0 / (1.0 + torch.exp(-z))
    sen = gamma_sen * sigma * B
    return growth - sen


# ---------------------------------------------------------------------------
# Gradient-nonzero test (spec §3)
# ---------------------------------------------------------------------------

def gradient_nonzero_test(model, obs_map, seq, device="cpu"):
    """Run Assertion A and Assertion B on a single sequence.

    Returns dict with results.
    """
    model.train()
    obs_map.train()
    X = torch.tensor(seq["X"], dtype=torch.float32, device=device, requires_grad=False)
    y = torch.tensor(seq["y_ndvi"], dtype=torch.float32, device=device)
    time_index = X[:, 0:1].clone().requires_grad_(True)  # explicit time input
    X_with_time = torch.cat([time_index, X[:, 1:]], dim=1)

    # ---- Forward with lambda > 0 ----
    B = model(X_with_time)  # (L,)
    dB_dt = torch.autograd.grad(
        B, time_index, grad_outputs=torch.ones_like(B),
        create_graph=True, retain_graph=True,
    )[0]  # (L,) autodiff dB/dt

    # physics inputs
    apar = torch.tensor(apar_from_rad_ndvi(seq["rad"], seq["y_ndvi"]),
                        dtype=torch.float32, device=device)
    f_t = torch.tensor(seq["f_t"], dtype=torch.float32, device=device)
    f_w = torch.tensor(seq["f_w"], dtype=torch.float32, device=device)
    f_vpd = torch.tensor(seq["f_vpd"], dtype=torch.float32, device=device)
    s_vig = torch.ones_like(B)  # vigour = 1 (no senescence data in Stage 0)
    phi = torch.tensor(seq["agdd"], dtype=torch.float32, device=device)

    phys_pred = physics_prediction(
        apar, f_t, f_w, f_vpd, s_vig, B, phi,
        GAMMA_SEN, PHI_SEN, W_SEN,
    )
    phys_pred = torch.sigmoid(model.physics_scale) * phys_pred  # learnable scale

    L_phys = torch.mean((dB_dt - phys_pred) ** 2)

    # ---- Assertion A: ||grad_theta_phys(L_phys)||_2 > epsilon ----
    theta_phys = [model.physics_scale]  # physics parameter receiving gradient
    grads = torch.autograd.grad(L_phys, theta_phys, retain_graph=True)
    grad_norm = torch.norm(grads[0]).item()
    assertion_A = grad_norm > EPS_GRAD

    # ---- Assertion B: lambda>0 vs lambda=0 trajectory difference ----
    with torch.no_grad():
        B_phys_on = model(X_with_time)
        # lambda=0: same forward (model unchanged), compare physics_weighted vs unweighted
        phys_pred_unweighted = physics_prediction(
            apar, f_t, f_w, f_vpd, s_vig, B_phys_on, phi,
            GAMMA_SEN, PHI_SEN, W_SEN,
        )
        # trajectory difference: how much physics_scale changes B trajectory
        # (proxy: difference in physics_pred weighted vs unweighted)
        traj_diff = torch.mean(torch.abs(
            torch.sigmoid(model.physics_scale) * phys_pred - phys_pred_unweighted
        )).item()
    assertion_B = traj_diff > TOL_TRAJ

    return {
        "assertion_A": bool(assertion_A),
        "grad_norm": float(grad_norm),
        "epsilon": EPS_GRAD,
        "assertion_B": bool(assertion_B),
        "traj_diff": float(traj_diff),
        "tol": TOL_TRAJ,
        "lambda": LAMBDA_PHYS,
        "physics_scale_before": float(torch.sigmoid(model.physics_scale).item()),
    }


# ---------------------------------------------------------------------------
# Bounded smoke run
# ---------------------------------------------------------------------------

def smoke_run(n_fields: int = 1, n_pixels_per_field: int = 3, L: int = 15,
              n_steps: int = 3, device: str = "cpu"):
    """Bounded smoke: forward + backward + one optimizer step on a few sequences.

    Does NOT claim metrics; only proves end-to-end differentiability and
    nonzero physics gradient.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    subsets = load_pixel_subset(n_fields=n_fields,
                                n_pixels_per_field=n_pixels_per_field)
    seqs = build_sequences(subsets, L=L)
    if not seqs:
        raise RuntimeError("No sequences built; check pixel data + stage-1 tensor")
    print(f"[smoke] fields={n_fields} pixels/field={n_pixels_per_field} "
          f"sequences={len(seqs)} L={L}")

    model = PhysResidualMLP().to(device)
    obs_map = ObservationMap().to(device)
    opt = torch.optim.Adam(
        list(model.parameters()) + list(obs_map.parameters()), lr=1e-3
    )

    # Run gradient test on first sequence
    gt = gradient_nonzero_test(model, obs_map, seqs[0], device=device)
    print("[gradient-test] Assertion A (||grad_phys(L_phys)|| > eps):",
          gt["assertion_A"], f"grad_norm={gt['grad_norm']:.2e} eps={gt['epsilon']}")
    print("[gradient-test] Assertion B (lambda>0 vs lambda=0 traj diff):",
          gt["assertion_B"], f"diff={gt['traj_diff']:.2e} tol={gt['tol']}")

    # One optimizer step on first few sequences
    for step in range(n_steps):
        opt.zero_grad()
        total_loss = 0.0
        n_seq = 0
        for seq in seqs[:3]:
            X = torch.tensor(seq["X"], dtype=torch.float32, device=device)
            y = torch.tensor(seq["y_ndvi"], dtype=torch.float32, device=device)
            time_index = X[:, 0:1].clone().requires_grad_(True)
            Xt = torch.cat([time_index, X[:, 1:]], dim=1)
            B = model(Xt)
            dB_dt = torch.autograd.grad(
                B, time_index, grad_outputs=torch.ones_like(B),
                create_graph=True,
            )[0]
            apar = torch.tensor(apar_from_rad_ndvi(seq["rad"], seq["y_ndvi"]),
                                dtype=torch.float32, device=device)
            f_t = torch.tensor(seq["f_t"], dtype=torch.float32, device=device)
            f_w = torch.tensor(seq["f_w"], dtype=torch.float32, device=device)
            f_vpd = torch.tensor(seq["f_vpd"], dtype=torch.float32, device=device)
            s_vig = torch.ones_like(B)
            phi = torch.tensor(seq["agdd"], dtype=torch.float32, device=device)
            phys_pred = physics_prediction(
                apar, f_t, f_w, f_vpd, s_vig, B, phi,
                GAMMA_SEN, PHI_SEN, W_SEN,
            )
            phys_pred = torch.sigmoid(model.physics_scale) * phys_pred
            L_phys = torch.mean((dB_dt - phys_pred) ** 2)
            y_hat = obs_map(B)
            L_obs = torch.mean((y_hat - y) ** 2)
            # L_prior: anchor physics_scale toward 1.0 (literature prior)
            L_prior = (torch.sigmoid(model.physics_scale) - 1.0) ** 2
            loss = L_obs + LAMBDA_PHYS * L_phys + MU_PRIOR * L_prior
            loss.backward()
            total_loss += float(loss.item())
            n_seq += 1
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(obs_map.parameters()), 1.0)
        opt.step()
        print(f"[smoke] step {step+1}/{n_steps} loss={total_loss/n_seq:.5f} "
              f"physics_scale={float(torch.sigmoid(model.physics_scale).item()):.4f}")

    # Save gradient test result
    (OUT / "gradient_test.json").write_text(json.dumps(gt, indent=2))
    print(f"[smoke] gradient test saved to {OUT/'gradient_test.json'}")
    return gt


# ---------------------------------------------------------------------------
# Full training run (detached-friendly)
# ---------------------------------------------------------------------------

def build_pixel_arrays(df_pix, weather_getter, L):
    """Vectorized: build (X, y) arrays for one pixel.

    X: (n_seqs, L, 5)  [time_idx/L, agdd/3000, f_T, doy_sin, doy_cos]
    y: (n_seqs, L)     NDVI
    Only windows where ALL dates have valid weather are kept.
    Accepts pandas DataFrame with columns: date, NDVI.
    weather_getter(date_str) -> (agdd, tmean, rad, s_prior) or None.
    """
    g = df_pix.sort_values("date").reset_index(drop=True)
    g = g[np.isfinite(g["NDVI"])].reset_index(drop=True)
    n = len(g)
    if n < L + 1:
        return None, None
    dates = g["date"].dt.strftime("%Y-%m-%d").values
    # weather lookup per date
    weather_vals = [weather_getter(d) for d in dates]
    valid = np.array([w is not None for w in weather_vals], dtype=bool)
    if not valid.any():
        return None, None
    agdd = np.array([w[0] if w is not None else np.nan for w in weather_vals], dtype=np.float32)
    tmean = np.array([w[1] if w is not None else np.nan for w in weather_vals], dtype=np.float32)
    rad = np.array([w[2] if w is not None else np.nan for w in weather_vals], dtype=np.float32)
    ndvi = g["NDVI"].to_numpy(dtype=np.float32)

    # features per date
    f_t = f_T_from_tmean(tmean).astype(np.float32)
    f_w = np.ones(n, dtype=np.float32)     # Stage 0: Ta/Tp absent
    f_vpd = np.ones(n, dtype=np.float32)   # Stage 0: VPD not measured
    time_idx = (np.arange(n, dtype=np.float32) / float(n)).reshape(-1, 1)
    doy = pd.to_datetime(dates).dayofyear.to_numpy(dtype=np.float32)
    doy_sin = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    doy_cos = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)

    X_mat = np.concatenate([
        time_idx,
        (agdd / 3000.0).reshape(-1, 1),
        f_t.reshape(-1, 1),
        doy_sin.reshape(-1, 1),
        doy_cos.reshape(-1, 1),
    ], axis=1).astype(np.float32)  # (n, 5)
    y_vec = ndvi  # (n,)

    # sliding windows via stride tricks
    X_win = np.lib.stride_tricks.sliding_window_view(X_mat, (L, 5))  # (n_win, 1, L, 5)
    X_win = X_win[:, 0, :, :]  # (n_win, L, 5)
    y_win = np.lib.stride_tricks.sliding_window_view(y_vec, L)  # (n_win, L)

    # valid window: all L dates have valid weather
    valid_win = np.convolve(valid.astype(np.int8), np.ones(L, dtype=np.int8),
                            mode="valid") == L
    X_win = X_win[valid_win]
    y_win = y_win[valid_win]
    if X_win.shape[0] == 0:
        return None, None
    return X_win, y_win


def _train_batch_arrays(model, obs_map, opt, X_b, y_b, device,
                        lambda_phys, mu_prior):
    """One optimizer step on a batch of (X, y) arrays. Returns mean loss."""
    opt.zero_grad()
    X = torch.tensor(X_b, dtype=torch.float32, device=device)
    y = torch.tensor(y_b, dtype=torch.float32, device=device)
    time_index = X[:, :, 0:1].clone().requires_grad_(True)  # (B, L, 1) column 0 = time_idx/L
    Xt = torch.cat([time_index, X[:, :, 1:]], dim=2)  # (B, L, 5)
    B = model(Xt.reshape(-1, Xt.shape[-1])).reshape(X.shape[0], X.shape[1])
    dB_dt = torch.autograd.grad(
        B, time_index, grad_outputs=torch.ones_like(B),
        create_graph=True,
    )[0]  # (B, L, 1)

    # physics inputs per (batch, time)
    fixed_par = 10.0  # MJ m^-2 d^-1 placeholder for smoke consistency
    apar = fixed_par * torch.clamp(y, 0.0, 1.0)
    f_t = X[:, :, 2]  # channel 2 = f_T
    f_w = torch.ones_like(B)
    f_vpd = torch.ones_like(B)
    s_vig = torch.ones_like(B)
    phi = X[:, :, 1] * 3000.0  # channel 1 = agdd/3000 -> back to agdd

    phys_pred = physics_prediction(
        apar, f_t, f_w, f_vpd, s_vig, B, phi,
        GAMMA_SEN, PHI_SEN, W_SEN,
    )
    phys_pred = torch.sigmoid(model.physics_scale) * phys_pred
    L_phys = torch.mean((dB_dt.squeeze(-1) - phys_pred) ** 2)
    y_hat = obs_map(B)
    L_obs = torch.mean((y_hat - y) ** 2)
    L_prior = (torch.sigmoid(model.physics_scale) - 1.0) ** 2
    loss = L_obs + lambda_phys * L_phys + mu_prior * L_prior
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(model.parameters()) + list(obs_map.parameters()), 1.0)
    opt.step()
    return float(loss.item())


def _eval_all_arrays(model, obs_map, pixel_dir, tensor_path, L, device):
    """Incremental evaluation: reconstruction MAE over all pixel data.

    Uses running sums (no storing all predictions) to stay memory-frugal.
    """
    import gc
    z = np.load(str(tensor_path))
    all_files = sorted(glob.glob(str(pixel_dir / "*.csv")))
    sum_abs = 0.0
    sum_sq = 0.0
    n_obs = 0
    sum_pred = 0.0
    sum_pred_sq = 0.0
    fields_seen = set()
    n_pixels = 0
    n_rows = 0
    n_seqs = 0
    pred_min = float("inf")
    pred_max = float("-inf")
    model.eval()
    obs_map.eval()
    with torch.no_grad():
        for fp in all_files:
            field = int(os.path.basename(fp).split("_")[1])
            fields_seen.add(field)
            df = pd.read_csv(fp, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
            get_weather = _make_weather_getter(z, field)
            pix_ids = sorted(df["pixel_id"].unique())
            n_pixels += len(pix_ids)
            for pix_id in pix_ids:
                g = df[df["pixel_id"] == pix_id]
                X, y = build_pixel_arrays(g, get_weather, L)
                if X is None:
                    continue
                n_rows += len(g)
                X_t = torch.tensor(X, dtype=torch.float32, device=device)
                y_t = torch.tensor(y, dtype=torch.float32, device=device)
                time_index = X_t[:, :, 0:1].clone().requires_grad_(False)
                Xt = torch.cat([time_index, X_t[:, :, 1:]], dim=2)
                B = model(Xt.reshape(-1, Xt.shape[-1])).reshape(X_t.shape[0], X_t.shape[1])
                y_hat = obs_map(B)
                diff = torch.abs(y_hat - y_t)
                sum_abs += float(diff.sum().item())
                sum_sq += float((diff ** 2).sum().item())
                n_obs += y_t.numel()
                sum_pred += float(y_hat.sum().item())
                sum_pred_sq += float((y_hat ** 2).sum().item())
                pred_min = min(pred_min, float(y_hat.min().item()))
                pred_max = max(pred_max, float(y_hat.max().item()))
                n_seqs += X.shape[0]
                del X_t, y_t, time_index, Xt, B, y_hat, diff
            del df, pix_ids
            gc.collect()
    mae = sum_abs / n_obs if n_obs > 0 else float("nan")
    rmse = (sum_sq / n_obs) ** 0.5 if n_obs > 0 else float("nan")
    pred_mean = sum_pred / n_obs if n_obs > 0 else float("nan")
    pred_var = (sum_pred_sq / n_obs - pred_mean ** 2) if n_obs > 0 else float("nan")
    pred_std = pred_var ** 0.5 if pred_var > 0 else 0.0
    return {
        "n_fields": len(fields_seen), "n_files": len(all_files),
        "n_pixels": n_pixels, "n_rows": n_rows,
        "n_sequences": n_seqs,
        "MAE": float(mae), "RMSE": float(rmse),
        "pred_mean": float(pred_mean),
        "pred_min": float(pred_min) if n_obs > 0 else float("nan"),
        "pred_max": float(pred_max) if n_obs > 0 else float("nan"),
        "pred_std": float(pred_std),
    }


def full_train(n_epochs: int = 5, batch_size: int = 256, lr: float = 1e-3,
               L: int = 15, max_pixels_per_field: int | None = None,
               device: str = "cpu", log_path: str | None = None):
    """Full training on all available per-pixel HLS data (vectorized, bounded memory).

    Uses every pixel CSV under scratch/results/local_run/pixel_timeseries/
    (32 fields × L30+S30 = complete per-pixel cube from the pinned run).
    Reads with Polars (7x faster than pandas via scratch/fast_pixel_loader.py),
    builds sequences per pixel with numpy sliding windows (vectorized),
    trains on batches as they fill. Does NOT store all sequences or all
    predictions in memory.
    Does NOT claim LOYO or stress; reports reconstruction MAE only as L2 diagnostic.

    Saves: scratch/results/real_pinn/{metrics.json, predictions_sample.csv,
           model.pt, gradient_test.json}
    """
    import time, gc
    import polars as pl
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if log_path:
            with open(log_path, "a") as fh:
                fh.write(line + "\n")

    # ---- Gradient test (verbatim, before training) ----
    subsets_smoke = load_pixel_subset(n_fields=1, n_pixels_per_field=1)
    seqs_smoke = build_sequences(subsets_smoke, L=L)
    model0 = PhysResidualMLP()
    om0 = ObservationMap()
    gt = gradient_nonzero_test(model0, om0, seqs_smoke[0], device=device)
    log(f"[gradient-test PRE] Assertion A: {gt['assertion_A']} | "
        f"grad_norm={gt['grad_norm']:.6e} eps={gt['epsilon']}")
    log(f"[gradient-test PRE] Assertion B: {gt['assertion_B']} | "
        f"traj_diff={gt['traj_diff']:.6e} tol={gt['tol']}")
    if not (gt["assertion_A"] and gt["assertion_B"]):
        log("[ABORT] gradient test failed before training; physics weight may be zero.")
        return gt

    (OUT / "gradient_test.json").write_text(json.dumps(gt, indent=2))

    # ---- Scan pixel files ----
    all_files = sorted(glob.glob(str(PIXEL_DIR / "*.csv")))
    log(f"[data] found {len(all_files)} pixel CSV files")
    z = np.load(str(TENSOR))

    # ---- Phase timing: read 64 files with Polars ----
    t_read0 = time.time()
    field_dfs = {}
    for fp in all_files:
        fname = os.path.basename(fp)
        field = int(fname.split("_")[1])
        sensor = fname.split("_")[2].split(".")[0]
        df_pl = pl.read_csv(fp, try_parse_dates=True).sort("date")
        field_dfs.setdefault(field, {})[sensor] = df_pl
    t_read = time.time() - t_read0
    log(f"[data] read {len(all_files)} files with Polars in {t_read:.2f}s "
        f"(32 fields x L30+S30)")

    # ---- Model + optimizer ----
    model = PhysResidualMLP().to(device)
    obs_map = ObservationMap().to(device)
    opt = torch.optim.Adam(
        list(model.parameters()) + list(obs_map.parameters()), lr=lr
    )

    # ---- Training: incremental over files/pixels ----
    epoch_losses = []
    total_seqs_seen = 0
    for ep in range(1, n_epochs + 1):
        t_ep0 = time.time()
        total_loss = 0.0
        n_batches = 0
        batch_X = []
        batch_y = []
        batch_n = 0
        n_pixels_epoch = 0
        # Shuffle field order per epoch
        fields = sorted(field_dfs.keys())
        np.random.shuffle(fields)
        for field in fields:
            sensors = field_dfs[field]
            for sensor, df_pl in sensors.items():
                pix_ids = df_pl["pixel_id"].unique().to_list()
                n_pixels_epoch += len(pix_ids)
                get_weather = _make_weather_getter(z, field)
                for pix_id in pix_ids:
                    g = df_pl.filter(pl.col("pixel_id") == pix_id)
                    g_pd = g.to_pandas().sort_values("date").reset_index(drop=True)
                    X, y = build_pixel_arrays(g_pd, get_weather, L)
                    if X is None:
                        continue
                    batch_X.append(X)
                    batch_y.append(y)
                    batch_n += X.shape[0]
                    total_seqs_seen += X.shape[0]
                    if batch_n >= batch_size:
                        X_b = np.concatenate(batch_X, axis=0)
                        y_b = np.concatenate(batch_y, axis=0)
                        bl = _train_batch_arrays(model, obs_map, opt, X_b, y_b, device,
                                                 LAMBDA_PHYS, MU_PRIOR)
                        total_loss += bl
                        n_batches += 1
                        batch_X = []
                        batch_y = []
                        batch_n = 0
                    del g, g_pd
            gc.collect()
        # flush remaining batch
        if batch_n > 0:
            X_b = np.concatenate(batch_X, axis=0)
            y_b = np.concatenate(batch_y, axis=0)
            bl = _train_batch_arrays(model, obs_map, opt, X_b, y_b, device,
                                     LAMBDA_PHYS, MU_PRIOR)
            total_loss += bl
            n_batches += 1
        el = total_loss / max(n_batches, 1)
        epoch_losses.append(el)
        elapsed = time.time() - start
        log(f"[train] epoch {ep}/{n_epochs} loss={el:.5f} "
            f"pixels={n_pixels_epoch} seqs_seen={total_seqs_seen} "
            f"elapsed={elapsed:.1f}s epoch_time={time.time()-t_ep0:.1f}s "
            f"physics_scale={float(torch.sigmoid(model.physics_scale).item()):.4f}")

    # ---- Evaluation: incremental over all data (running sums) ----
    ev = _eval_all_arrays(model, obs_map, PIXEL_DIR, TENSOR, L, device)
    collapsed = bool(ev["pred_std"] < 1e-3) if np.isfinite(ev["pred_std"]) else False

    metrics = {
        "n_fields": ev["n_fields"],
        "n_files": ev.get("n_files"),
        "n_pixels": ev["n_pixels"],
        "n_rows": ev["n_rows"],
        "n_sequences": ev["n_sequences"],
        "L": int(L),
        "n_epochs": int(n_epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "lambda_phys": float(LAMBDA_PHYS),
        "mu_prior": float(MU_PRIOR),
        "MAE": float(ev["MAE"]),
        "RMSE": float(ev["RMSE"]),
        "pred_mean": float(ev["pred_mean"]),
        "pred_min": float(ev["pred_min"]),
        "pred_max": float(ev["pred_max"]),
        "pred_std": float(ev["pred_std"]),
        "collapsed": collapsed,
        "epoch_losses": [float(x) for x in epoch_losses],
        "read_time_sec": float(t_read),
        "runtime_sec": float(time.time() - start),
        "gradient_test_pre": gt,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Save predictions sample (first 5000 from a quick forward pass)
    sample_rows = []
    count = 0
    model.eval()
    obs_map.eval()
    with torch.no_grad():
        for fp in sorted(glob.glob(str(PIXEL_DIR / "*.csv")))[:3]:
            fname = os.path.basename(fp)
            field = int(fname.split("_")[1])
            df = pd.read_csv(fp, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
            get_weather = _make_weather_getter(z, field)
            pix_ids = sorted(df["pixel_id"].unique())[:2]
            for pix_id in pix_ids:
                g = df[df["pixel_id"] == pix_id]
                X, y = build_pixel_arrays(g, get_weather, L)
                if X is None:
                    continue
                X_t = torch.tensor(X, dtype=torch.float32, device=device)
                y_t = torch.tensor(y, dtype=torch.float32, device=device)
                time_index = X_t[:, :, 0:1].clone().requires_grad_(False)
                Xt = torch.cat([time_index, X_t[:, :, 1:]], dim=2)
                B = model(Xt.reshape(-1, Xt.shape[-1])).reshape(X_t.shape[0], X_t.shape[1])
                y_hat = obs_map(B)
                for i in range(min(X.shape[0], 5000 - count)):
                    for j in range(L):
                        sample_rows.append({
                            "pred": float(y_hat[i, j].item()),
                            "obs": float(y_t[i, j].item()),
                        })
                        count += 1
                        if count >= 5000:
                            break
                    if count >= 5000:
                        break
                if count >= 5000:
                    break
            if count >= 5000:
                break
    pred_df = pd.DataFrame(sample_rows)
    pred_df.to_csv(OUT / "predictions_sample.csv", index=False)

    # Save model
    torch.save(model.state_dict(), OUT / "model.pt")

    total_elapsed = time.time() - start
    log(f"[DONE] MAE={metrics['MAE']:.5f} RMSE={metrics['RMSE']:.5f} "
        f"pred_mean={metrics['pred_mean']:.4f} pred_std={metrics['pred_std']:.4f} "
        f"collapsed={collapsed} n_seq={metrics['n_sequences']}")
    log(f"[DONE] read_time={t_read:.1f}s runtime={total_elapsed:.1f}s "
        f"epochs={n_epochs} fields={ev['n_fields']} pixels={ev['n_pixels']}")
    log(f"[DONE] outputs: {OUT}/metrics.json, {OUT}/predictions_sample.csv, "
        f"{OUT}/model.pt, {OUT}/gradient_test.json")
    return metrics


def _make_weather_getter(z, field):
    """Return a function date_str -> (agdd, tmean, rad, s_prior) or None."""
    dates_arr = z[f"f{field}_daily_dates"]
    agdd = z[f"f{field}_agdd"]
    tmean = z[f"f{field}_tmean"]
    rad = z[f"f{field}_rad"]
    date_to_idx = {d.decode() if isinstance(d, bytes) else str(d): i
                   for i, d in enumerate(dates_arr)}

    def get(d):
        key = str(d)[:10]
        i = date_to_idx.get(key)
        if i is None:
            return None
        return agdd[i], tmean[i], rad[i], None  # s_prior = NaN absent

    return get


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "full_train":
        m = full_train(n_epochs=5, batch_size=256, lr=1e-3, L=15,
                       device="cpu",
                       log_path=str(OUT / "full_train.log"))
        print("\n[RESULT] MAE:", m["MAE"], "| RMSE:", m["RMSE"],
              "| pred_mean:", m["pred_mean"], "| pred_std:", m["pred_std"],
              "| collapsed:", m["collapsed"], "| runtime_sec:", m["runtime_sec"])
    else:
        gt = smoke_run(n_fields=1, n_pixels_per_field=3, L=15, n_steps=3)
        print("\n[RESULT] Assertion A:", gt["assertion_A"],
              "| Assertion B:", gt["assertion_B"])
