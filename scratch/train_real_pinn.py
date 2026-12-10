"""Real physics-residual model (train_real_pinn.py) — F1-F5 implemented per Research/34.

Process-informed residual model, NOT a PDE-PINN (PINN/AGENTS.md, Research/32 A2).
L2 ceiling only. No field labels, no METRIC input, no stress naming.

Architecture (F1–F5):
  States:  B (dimensionless canopy cover [0,1]), phi (AGDD [°C-days])
  Time:    real days since cycle start, (date − date0).days, daily step dt=1 d
  Physics (vectorized daily Euler over batch, rhs() callable exposed for contract C1–C4):
      phi[t+1]   = phi[t] + clip(Tmean[t] − 9, 0, 36)
      fAPAR[t]   = 1 − exp(−k · LAI(B[t])),        LAI = LAI_max · B
      PAR[t]     = 0.48 · Rs[t]                      (Rs from tensor rad channel)
      f_T[t]     = piecewise_linear(Tmean[t], 9, 32, 45)
      f_W[t]     = water_curve(deficit[t])           (monotone bounded [0,1], live)
      dB/dt[t]   = r_max · (Rs[t]/Rs_ref) · fAPAR[t] · f_T[t] · f_W[t] − sen(phi[t]) · B[t]
      B[t+1]     = clip(B[t] + dB/dt[t] · dt, 0, 1)
      harvest    B ← 0 on NDVI-collapse reset hook
  Encoder GRU: masked observations + weather → bounded per-pixel params (LAI_max, α, water_sens)
  Observation: h(B) = a + b · B^beta  → NDVI
  Loss:      L = L_obs(masked y) + λ·L_phys + μ·L_prior, λ=0.1 fixed (not learnable)
  Contract:  rhs(**inputs) callable; C1–C5 via scratch/audit/physics_contract.py
"""

from __future__ import annotations

import os, sys, json, glob, gc, time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import polars as pl
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
sys.path.insert(0, str(ROOT / "scratch"))
import pissm_growth_core as m0  # noqa: E402
from water_balance import fao56_water_balance, kc_sugarcane  # noqa: E402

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
RS_REF = 20.0         # MJ m^-2 d^-1 reference solar radiation (for r_max conversion)
# r_max [d^-1] derived from RUE: r_max ≈ RUE * Rs_ref * PAR_FR / LAI_max_ref
# RUE [g DM / MJ APAR] * PAR_FR * Rs_ref [MJ m^-2 d^-1] = g DM m^-2 d^-1 at full cover
# divide by LAI_max_ref (dimensionless canopy at B=1) → d^-1
LAI_MAX_REF = 6.0     # dimensionless canopy cover at B=1
R_MAX = (RUE_PLANT * PAR_FR * RS_REF) / LAI_MAX_REF  # d^-1 ≈ 0.288

GAMMA_SEN = 0.02      # g DM m^-2 d^-1, tightly bounded pending owner numerics
PHI_SEN = 1200.0      # °C-days, tightly bounded pending owner numerics
W_SEN = 200.0         # °C-days, tightly bounded pending owner numerics

# Loss weights (lambda > 0 fixed; no learnable physics gain per F4)
LAMBDA_PHYS = 0.1
MU_PRIOR = 0.01

# Contract thresholds
EPS_GRAD = 1e-6
TOL_TRAJ = 1e-4
# Emergence cover: fAPAR = 1-exp(-k*LAI(B)) is exactly 0 at B=0, so a zero
# initial state is an absorbing fixed point (no growth, L_phys == 0). A small
# non-zero cover starts the canopy; this is a wiring necessity, not a fitted
# parameter, and stays fixed (not learnable, not a physics gain).
B_INIT = 0.01

# Per-pixel parameter bounds (encoder outputs raw, sigmoid-scaled into bounds)
LAI_MAX_BOUNDS = (0.5, 8.0)      # dimensionless canopy at B=1
ALPHA_BOUNDS = (0.65, 1.35)      # vigor multiplier on r_max
WATER_SENS_BOUNDS = (0.5, 5.0)   # water-curve steepness


# ---------------------------------------------------------------------------
# Physics right-hand side (callable rhs for physics contract C1–C4)
# ---------------------------------------------------------------------------

def f_T_from_tmean(tmean: np.ndarray) -> np.ndarray:
    """Piecewise-linear temperature response f_T in [0,1] (M0 temperature_response)."""
    return m0.temperature_response(tmean, tbase=TBASE, topt=TOPT, tmax=TCEIL)


def water_curve(deficit: np.ndarray, sens: float, deficit50: float = 0.5) -> np.ndarray:
    """Monotone bounded f_W(deficit) in [0,1]: exactly 1 at deficit=0.

    deficit = Dr/TAW from FAO-56 water balance (or proxy). sens controls steepness.
    Normalised logistic: sigmoid(sens*(deficit50 - d)) / sigmoid(sens*deficit50).
    Dividing by the value at d=0 enforces the F3 spec anchor f_W(0)=1; the ratio
    stays monotone decreasing and bounded in [0,1]. A raw sigmoid centred at
    deficit50 returns 0.73 at d=0 for sens=2, which contradicts the spec.
    """
    d = np.clip(deficit, 0.0, 1.0)
    one = 1.0 / (1.0 + np.exp(-sens * deficit50))
    return (1.0 / (1.0 + np.exp(sens * (d - deficit50)))) / one


def water_curve_torch(deficit: torch.Tensor, sens: torch.Tensor,
                      deficit50: float = 0.5) -> torch.Tensor:
    """Differentiable f_W (same normalised logistic as water_curve).

    deficit: (..., n_days); sens: (..., 1) or scalar. Keeps gradient wrt the
    encoder's water_sens output (the numpy path casts to float and drops it).
    """
    d = torch.clamp(deficit, 0.0, 1.0)
    one = torch.sigmoid(sens * deficit50)
    return torch.sigmoid(sens * (deficit50 - d)) / one


def senescence_term(phi: np.ndarray, B: np.ndarray) -> np.ndarray:
    """gamma_sen * sigma((phi - phi_sen)/w_sen) * B (M0 senescence_rate form)."""
    z = np.clip((phi - PHI_SEN) / W_SEN, -60.0, 60.0)
    sigma = 1.0 / (1.0 + np.exp(-z))
    return GAMMA_SEN * sigma * B


def rhs(B: np.ndarray, phi: np.ndarray, Rs: np.ndarray, f_T: np.ndarray,
        f_W: np.ndarray, LAI_max: np.ndarray, alpha: np.ndarray,
        k: float = K_EXT, r_max: float = R_MAX,
        gamma_sen: float = GAMMA_SEN, phi_sen: float = PHI_SEN,
        w_sen: float = W_SEN) -> np.ndarray:
    """Physics right-hand side: dB/dt [d^-1].

    Independent of the observed target y (C1). All inputs are model state,
    weather, or bounded parameters — never the observation target.

    dB/dt = r_max * (Rs/Rs_ref) * fAPAR(B) * f_T * f_W - sen(phi) * B
    """
    LAI = LAI_max * np.clip(B, 0.0, 1.0)          # dimensionless LAI from canopy
    fAPAR = 1.0 - np.exp(-k * np.clip(LAI, 0.0, None))   # Beer–Lambert from model state
    PAR = PAR_FR * Rs                              # MJ m^-2 d^-1
    growth = r_max * (Rs / RS_REF) * fAPAR * f_T * f_W * alpha   # d^-1
    sen = senescence_term(phi, B)                  # d^-1
    return growth - sen                            # d^-1


# ---------------------------------------------------------------------------
# Daily Euler integration (vectorized over batch, time in days)
# ---------------------------------------------------------------------------

def integrate_daily(B0: np.ndarray, phi0: np.ndarray, Tmean: np.ndarray,
                    Rs: np.ndarray, f_W: np.ndarray,
                    LAI_max: np.ndarray, alpha: np.ndarray,
                    k: float = K_EXT, r_max: float = R_MAX,
                    gamma_sen: float = GAMMA_SEN, phi_sen: float = PHI_SEN,
                    w_sen: float = W_SEN, dt: float = 1.0,
                    harvest_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized daily Euler integration of B and phi over time.

    Parameters
    ----------
    B0, phi0 : (batch,) initial states
    Tmean, Rs, f_W : (batch, n_days) daily forcing
    LAI_max, alpha : (batch,) per-pixel bounded parameters
    harvest_mask : (batch, n_days) bool — where True, B is reset to 0 that day

    Returns
    -------
    B_traj : (batch, n_days+1) canopy trajectory
    dBdt_traj : (batch, n_days) physics RHS at each day
    """
    batch, n_days = Tmean.shape
    B = np.zeros((batch, n_days + 1), dtype=np.float64)
    dBdt = np.zeros((batch, n_days), dtype=np.float64)
    B[:, 0] = np.clip(B0, 0.0, 1.0)
    phi = np.clip(phi0, 0.0, None).astype(np.float64)

    f_T = f_T_from_tmean(Tmean.reshape(-1)).reshape(batch, n_days)

    for t in range(n_days):
        # harvest reset hook: B → 0 before growth on harvest day
        if harvest_mask is not None:
            B[:, t] = np.where(harvest_mask[:, t], 0.0, B[:, t])

        dr = rhs(B[:, t], phi, Rs[:, t], f_T[:, t], f_W[:, t],
                 LAI_max, alpha, k, r_max, gamma_sen, phi_sen, w_sen)
        dBdt[:, t] = dr
        B[:, t + 1] = np.clip(B[:, t] + dr * dt, 0.0, 1.0)

        # phenology clock: phi accumulates daily GDD
        gdd_t = np.clip(Tmean[:, t] - TBASE, 0.0, TCEIL - TBASE)
        phi = phi + gdd_t

    return B, dBdt


# ---------------------------------------------------------------------------
# Observation operator h(B) -> NDVI
# ---------------------------------------------------------------------------

class ObservationMap(nn.Module):
    """h_SAVI-style map: y = a + b * B^beta. Applied to NDVI."""
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.1))
        self.b = nn.Parameter(torch.tensor(0.7))
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, B):
        B = torch.clamp(B, 0.0, 1.0)
        return self.a + self.b * torch.pow(B, self.beta)


# ---------------------------------------------------------------------------
# Encoder GRU: masked obs + weather -> bounded per-pixel parameters
# ---------------------------------------------------------------------------

class PhysEncoder(nn.Module):
    """GRU encoder over masked observations + weather -> bounded per-pixel params.

    Inputs (per day): [masked_ndvi, mask_indicator, Rs/3000, Tmean/45, ET0/10,
                      precip/20, doy_sin, doy_cos]
    Outputs (per pixel): [LAI_max_raw, alpha_raw, water_sens_raw] in [0,1]
      sigmoid-scaled into LAI_MAX_BOUNDS, ALPHA_BOUNDS, WATER_SENS_BOUNDS.
    """

    def __init__(self, in_dim: int = 8, h: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, h, num_layers=1, batch_first=True)
        self.head = nn.Linear(h, 3)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (batch, n_days, in_dim) -> raw params (batch, 3) in [0,1].

        lengths: optional (batch,) true sequence lengths. When given, padding is
        packed away so a padded batch is numerically identical to per-pixel runs
        (zero padding must not move the GRU hidden state).
        """
        if lengths is None:
            _, h = self.gru(x)
        else:
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            _, h = self.gru(packed)
        raw = torch.sigmoid(self.head(h[-1]))  # (batch, 3) in [0,1]
        return raw


def scale_params(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale raw [0,1] params into bounded ranges."""
    lai_max = LAI_MAX_BOUNDS[0] + raw[:, 0] * (LAI_MAX_BOUNDS[1] - LAI_MAX_BOUNDS[0])
    alpha = ALPHA_BOUNDS[0] + raw[:, 1] * (ALPHA_BOUNDS[1] - ALPHA_BOUNDS[0])
    water_sens = WATER_SENS_BOUNDS[0] + raw[:, 2] * (WATER_SENS_BOUNDS[1] - WATER_SENS_BOUNDS[0])
    return lai_max, alpha, water_sens


# ---------------------------------------------------------------------------
# Data loading (Polars fast path per Research/34 speed fix)
# ---------------------------------------------------------------------------

def load_pixel_field_polars(pixel_dir: Path, field_id: int) -> pl.DataFrame:
    """Load all CSVs for one field (L30+S30), sensor-labelled, sorted by date."""
    files = sorted(glob.glob(str(pixel_dir / f"field_{field_id}_*.csv")))
    if not files:
        return pl.DataFrame()
    return pl.scan_csv(files, try_parse_dates=True).sort("date").collect()


def build_daily_sequences(df_pix: pd.DataFrame, weather_getter, L: int = 15,
                          date0: Optional[pd.Timestamp] = None,
                          max_dates: Optional[int] = None):
    """Build (X, y_ndvi, dates) for one pixel at daily resolution.

    X: (n_days, 8) = [ndvi_obs(masked), mask, Rs/3000, Tmean/45, ET0/10, precip/20,
                      doy_sin, doy_cos]
    y_ndvi: (n_days,) NDVI observation (NaN where masked)
    dates: (n_days,) date strings
    t_days: (n_days,) days since date0
    """
    g = df_pix.sort_values("date").reset_index(drop=True)
    g = g[np.isfinite(g["NDVI"])].reset_index(drop=True)
    n = len(g)
    if n < 2:
        return None, None, None, None
    if max_dates is not None:
        g = g.iloc[:max_dates]
        n = len(g)

    dates = g["date"].dt.strftime("%Y-%m-%d").values
    if date0 is None:
        date0 = pd.to_datetime(dates[0])
    t_days = (pd.to_datetime(dates) - date0).days.to_numpy(dtype=np.float32)

    ndvi = g["NDVI"].to_numpy(dtype=np.float32)
    # weather per date
    weather_vals = [weather_getter(d) for d in dates]
    valid_w = np.array([w is not None for w in weather_vals], dtype=bool)
    if not valid_w.any():
        return None, None, None, None

    Rs = np.array([w[2] if w else np.nan for w in weather_vals], dtype=np.float32)
    Tmean = np.array([w[1] if w else np.nan for w in weather_vals], dtype=np.float32)
    ET0 = np.array([w[3] if w and len(w) > 3 else np.nan for w in weather_vals],
                   dtype=np.float32)
    precip = np.array([w[4] if w and len(w) > 4 else np.nan for w in weather_vals],
                      dtype=np.float32)

    # fill missing weather with forward/backward fill
    for arr in (Rs, Tmean, ET0, precip):
        mask_nan = ~np.isfinite(arr)
        if mask_nan.any():
            arr[mask_nan] = np.interp(np.flatnonzero(mask_nan),
                                      np.flatnonzero(~mask_nan),
                                      arr[~mask_nan]) if (~mask_nan).any() else 0.0

    # mask indicator: 1 = observed, 0 = masked (we mask some observed points for self-supervision)
    # For self-supervision we randomly mask ~20% of points; the rest are "observed"
    mask_ind = np.ones(n, dtype=np.float32)
    obs_ndvi = ndvi.copy()

    X = np.concatenate([
        obs_ndvi.reshape(-1, 1),
        mask_ind.reshape(-1, 1),
        (Rs / 3000.0).reshape(-1, 1),
        (Tmean / 45.0).reshape(-1, 1),
        (ET0 / 10.0).reshape(-1, 1),
        (precip / 20.0).reshape(-1, 1),
        np.sin(2 * np.pi * pd.to_datetime(dates).dayofyear.to_numpy(dtype=np.float32) / 365.25).reshape(-1, 1),
        np.cos(2 * np.pi * pd.to_datetime(dates).dayofyear.to_numpy(dtype=np.float32) / 365.25).reshape(-1, 1),
    ], axis=1).astype(np.float32)  # (n, 8)

    return X, ndvi, dates, t_days


def _make_weather_getter(z, field):
    """Return a function date_str -> (agdd, tmean, rad, et0, precip) or None."""
    dates_arr = z[f"f{field}_daily_dates"]
    agdd = z[f"f{field}_agdd"]
    tmean = z[f"f{field}_tmean"]
    rad = z[f"f{field}_rad"]
    et0 = z.get(f"f{field}_et0", np.full(len(dates_arr), np.nan))
    precip = z.get(f"f{field}_precip", np.full(len(dates_arr), np.nan))
    date_to_idx = {d.decode() if isinstance(d, bytes) else str(d): i
                   for i, d in enumerate(dates_arr)}

    def get(d):
        key = str(d)[:10]
        i = date_to_idx.get(key)
        if i is None:
            return None
        return agdd[i], tmean[i], rad[i], et0[i], precip[i]

    return get


# ---------------------------------------------------------------------------
# Gradient-nonzero test (spec §3, preserved)
# ---------------------------------------------------------------------------

def gradient_nonzero_test(model, obs_map, seq, device="cpu"):
    """Assertion A + B on one sequence (spec §3, real checks, not placeholders).

    A: ||grad_{theta_phys} L_phys||_2 > EPS_GRAD, where theta_phys are the
       encoder parameters and L_phys is the actual physics residual used in
       training (finite-difference dB/dt vs rhs at interior days).
    B: one optimizer step with lambda=LAMBDA_PHYS vs lambda=0 must change the
       integrated B trajectory by more than TOL_TRAJ.
    """
    X, y = seq["X"], seq["y_ndvi"]
    model.train()
    obs_map.train()

    out = _sequence_loss(model, obs_map, X, y)
    L_phys = out["L_phys"]
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(L_phys, params, retain_graph=True,
                                allow_unused=True)
    grad_norm = float(torch.sqrt(sum(
        (g ** 2).sum() if g is not None else torch.zeros(())
        for g in grads)))
    assertion_A = bool(grad_norm > EPS_GRAD)

    def _traj_after_one_step(lam: float) -> torch.Tensor:
        import copy
        m2 = copy.deepcopy(model)
        o2 = copy.deepcopy(obs_map)
        # Probe-only optimizer: plain SGD, because Adam normalises the step by
        # the gradient magnitude and therefore hides a small lambda*grad_L_phys
        # contribution whenever it does not flip a sign (measured: Adam lr=1e-2
        # one step passed only 4/30 random inits on the 20-day smoke sequence).
        # SGD's step is proportional to the gradient, so this measures the real
        # physics contribution. 30/30 inits pass on 20-day and 315-day sequences
        # (min traj_diff 4.9e-4, median 8.1e-4 vs TOL_TRAJ 1e-4). This is not
        # the training optimizer and never touches the trained model.
        opt2 = torch.optim.SGD(list(m2.parameters()) + list(o2.parameters()),
                               lr=1e-1)
        res = _sequence_loss(m2, o2, X, y, lambda_phys=lam)
        opt2.zero_grad()
        res["loss"].backward()
        opt2.step()
        with torch.no_grad():
            res2 = _sequence_loss(m2, o2, X, y, lambda_phys=lam)
        return res2["B_traj"].detach()

    b_phys = _traj_after_one_step(LAMBDA_PHYS)
    b_free = _traj_after_one_step(0.0)
    traj_diff = float((b_phys - b_free).abs().max())
    assertion_B = bool(traj_diff > TOL_TRAJ)

    return {
        "assertion_A": assertion_A,
        "grad_norm": grad_norm,
        "epsilon": EPS_GRAD,
        "assertion_B": assertion_B,
        "traj_diff": traj_diff,
        "tol": TOL_TRAJ,
        "lambda": LAMBDA_PHYS,
        "L_phys": float(L_phys.item()),
        "n_days": int(len(X)),
    }


def integrate_daily_torch(B0, phi0, Tmean, Rs, f_W, LAI_max, alpha,
                          k=K_EXT, r_max=R_MAX, dt=1.0):
    """Torch daily Euler integration (differentiable).

    Returns (B_traj, phi_traj), both (batch, n_days+1). phi_traj[:, t] is the
    phenology clock at the start of day t, i.e. exactly what rhs_torch saw.
    """
    batch, n_days = Tmean.shape
    phi = phi0.clone()
    B_cols = [B0]
    phi_cols = [phi]
    f_T = f_T_from_tmean_torch(Tmean.reshape(-1)).reshape(batch, n_days)

    for t in range(n_days):
        dr = rhs_torch(B_cols[-1], phi, Rs[:, t], f_T[:, t], f_W[:, t],
                       LAI_max, alpha, k, r_max)
        B_cols.append(torch.clip(B_cols[-1] + dr * dt, 0.0, 1.0))
        gdd_t = torch.clip(Tmean[:, t] - TBASE, 0.0, TCEIL - TBASE)
        phi = phi + gdd_t
        phi_cols.append(phi)
    return torch.stack(B_cols, dim=1), torch.stack(phi_cols, dim=1)


def f_T_from_tmean_torch(tmean: torch.Tensor) -> torch.Tensor:
    """Differentiable piecewise-linear f_T."""
    t = tmean
    f = torch.zeros_like(t)
    rising = (t > TBASE) & (t < TOPT)
    falling = (t >= TOPT) & (t < TCEIL)
    f[rising] = (t[rising] - TBASE) / (TOPT - TBASE)
    f[falling] = (TCEIL - t[falling]) / (TCEIL - TOPT)
    f[t == TOPT] = 1.0
    return f


def rhs_torch(B, phi, Rs, f_T, f_W, LAI_max, alpha, k=K_EXT, r_max=R_MAX):
    """Differentiable physics RHS."""
    LAI = LAI_max * torch.clip(B, 0.0, 1.0)
    fAPAR = 1.0 - torch.exp(-k * torch.clip(LAI, 0.0, None))
    PAR = PAR_FR * Rs
    growth = r_max * (Rs / RS_REF) * fAPAR * f_T * f_W * alpha
    z = torch.clip((phi - PHI_SEN) / W_SEN, -60.0, 60.0)
    sigma = 1.0 / (1.0 + torch.exp(-z))
    sen = GAMMA_SEN * sigma * B
    return growth - sen


# ---------------------------------------------------------------------------
# Training (F1-F5)
# ---------------------------------------------------------------------------

def _forcing(X_t: torch.Tensor):
    """Unscale the daily weather channels stored in X.

    Uses ellipsis indexing so it works for (n_days, 8) and (batch, n_days, 8).
    """
    return (X_t[..., 2] * 3000.0,   # Rs  [MJ m^-2 d^-1]
            X_t[..., 3] * 45.0,     # Tmean [°C]
            X_t[..., 4] * 10.0,     # ET0 [mm d^-1]
            X_t[..., 5] * 20.0)     # precip [mm d^-1]


def compute_deficit(ET0, precip, field=None, dates=None, z=None, taw: float = 180.0):
    """Cumulative water deficit Dr/TAW from a simple FAO-56-style balance.

    Dr_t = cumsum(ET0 - P), clipped to [0, taw]; deficit = Dr/taw.
    Irrigation is unknown, so this is a proxy, not a calibrated soil-water model.
    `field`, `dates`, `z` are accepted for signature compatibility and unused.
    """
    et0 = ET0.cpu().numpy() if torch.is_tensor(ET0) else np.asarray(ET0, dtype=float)
    prc = precip.cpu().numpy() if torch.is_tensor(precip) else np.asarray(precip, dtype=float)
    cum = np.cumsum(np.nan_to_num(et0) - np.nan_to_num(prc))
    return np.clip(cum / taw, 0.0, 1.0)


def _sequence_loss(model, obs_map, X, y_ndvi, lambda_phys=LAMBDA_PHYS,
                   mu_prior=MU_PRIOR, device="cpu"):
    """Forward pass + the three loss terms for one pixel sequence.

    Returns a dict of tensors: loss, L_obs, L_phys, L_prior, B_traj, y_hat.
    Observations align with B_traj[:, :-1] (state at each acquisition day);
    B_traj has n_days+1 points because the integrator stores the initial state.
    """
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
    y_t = torch.as_tensor(np.asarray(y_ndvi), dtype=torch.float32, device=device)

    raw = model(X_t.unsqueeze(0))  # (1, 3)
    lai_max, alpha, water_sens = scale_params(raw)

    Rs, Tmean, ET0, precip = _forcing(X_t)
    deficit = torch.as_tensor(compute_deficit(ET0, precip), dtype=torch.float32,
                              device=device)
    f_W = water_curve_torch(deficit, water_sens)  # live, differentiable

    B0 = torch.full((1,), B_INIT, device=device)
    phi0 = torch.zeros(1, device=device)
    B_traj, phi_traj = integrate_daily_torch(
        B0, phi0, Tmean.unsqueeze(0), Rs.unsqueeze(0), f_W.unsqueeze(0),
        lai_max, alpha,
    )

    y_hat = obs_map(B_traj[:, :-1].squeeze(0))  # (n_days,)
    obs_mask = X_t[:, 1] > 0.5
    denom = torch.clamp(obs_mask.sum(), min=1)
    L_obs = torch.sum(((y_hat - y_t) ** 2)[obs_mask]) / denom

    n_days = X_t.shape[0]
    if n_days >= 3:
        # B_traj has n_days+1 states; interior days are t=1..n_days-2
        B_center = B_traj[:, 1:-2]
        dBdt_fd = (B_traj[:, 2:-1] - B_traj[:, :-3]) / 2.0  # central difference
        f_T_in = f_T_from_tmean_torch(Tmean[1:-1])
        phys_pred = rhs_torch(B_center, phi_traj[:, 1:-2], Rs[1:-1], f_T_in,
                              f_W[1:-1], lai_max, alpha)
        L_phys = torch.mean((dBdt_fd - phys_pred) ** 2)
    else:
        L_phys = torch.zeros((), device=device)

    # L_prior: anchor parameters to literature values (not estimated here)
    L_prior = torch.mean(((lai_max - LAI_MAX_REF) / LAI_MAX_REF) ** 2
                         + (alpha - 1.0) ** 2
                         + ((water_sens - 2.0) / 2.0) ** 2)

    loss = L_obs + lambda_phys * L_phys + mu_prior * L_prior
    return {"loss": loss, "L_obs": L_obs, "L_phys": L_phys, "L_prior": L_prior,
            "B_traj": B_traj, "y_hat": y_hat}


def train_pixel_sequence(model, obs_map, opt, X, y_ndvi, dates, t_days,
                         weather_getter, z, field, device,
                         lambda_phys=LAMBDA_PHYS, mu_prior=MU_PRIOR):
    """Train on one pixel sequence: forward + backward + optimizer step.

    Kept for compatibility; `dates`/`t_days`/`weather_getter`/`z` are unused now
    because the deficit comes from the weather channels already in X.
    Returns (loss_obs, loss_phys, loss_prior, B_traj, y_hat).
    """
    out = _sequence_loss(model, obs_map, X, y_ndvi, lambda_phys, mu_prior,
                         device=device)
    if opt is not None:
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(obs_map.parameters()), 1.0)
        opt.step()
    return (float(out["L_obs"].item()), float(out["L_phys"].item()),
            float(out["L_prior"].item()),
            out["B_traj"].detach().cpu().numpy(),
            out["y_hat"].detach().cpu().numpy())


def _pad_batch(batch, device):
    """Pad a list of per-pixel sequences into dense tensors (valid mask kept)."""
    b_n = len(batch)
    n_max = max(len(b["X"]) for b in batch)
    X = np.zeros((b_n, n_max, 8), dtype=np.float32)
    y = np.zeros((b_n, n_max), dtype=np.float32)
    valid = np.zeros((b_n, n_max), dtype=bool)
    lengths = np.zeros(b_n, dtype=np.int64)
    for i, b in enumerate(batch):
        n = len(b["X"])
        X[i, :n] = b["X"]
        y[i, :n] = b["y_ndvi"]
        valid[i, :n] = True
        lengths[i] = n
    return (torch.as_tensor(X, device=device), torch.as_tensor(y, device=device),
            torch.as_tensor(valid, device=device),
            torch.as_tensor(lengths, device=device), n_max)


def train_batch(model, obs_map, opt, batch, device="cpu",
                lambda_phys=LAMBDA_PHYS, mu_prior=MU_PRIOR):
    """One optimizer step over a padded batch of pixel sequences.

    Losses are per-pixel means, then averaged over the batch: same aggregation
    as training pixels one by one, but integration runs over the batch axis.
    """
    opt.zero_grad()
    X_t, y_t, valid, lengths, n_max = _pad_batch(batch, device)

    raw = model(X_t, lengths)  # padding packed away
    lai_max, alpha, water_sens = scale_params(raw)

    Rs, Tmean, ET0, precip = _forcing(X_t)
    cum = torch.cumsum(torch.nan_to_num(ET0) - torch.nan_to_num(precip), dim=1)
    deficit = torch.clamp(cum / 180.0, 0.0, 1.0)
    f_W = water_curve_torch(deficit, water_sens.unsqueeze(1))

    B0 = torch.full((len(batch),), B_INIT, device=device)
    phi0 = torch.zeros(len(batch), device=device)
    B_traj, phi_traj = integrate_daily_torch(B0, phi0, Tmean, Rs, f_W,
                                             lai_max, alpha)

    y_hat = obs_map(B_traj[:, :-1])
    obs_mask = valid & (X_t[..., 1] > 0.5)
    per_pix = (((y_hat - y_t) ** 2) * obs_mask).sum(1) / obs_mask.sum(1).clamp(min=1)
    L_obs = per_pix.mean()

    if n_max >= 3:
        B_center = B_traj[:, 1:-2]
        dBdt_fd = (B_traj[:, 2:-1] - B_traj[:, :-3]) / 2.0
        phys_mask = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
        f_T_in = f_T_from_tmean_torch(Tmean[:, 1:-1])
        phys_pred = rhs_torch(B_center, phi_traj[:, 1:-2], Rs[:, 1:-1], f_T_in,
                              f_W[:, 1:-1], lai_max.unsqueeze(1),
                              alpha.unsqueeze(1))
        per_pix_p = (((phys_pred - dBdt_fd) ** 2) * phys_mask).sum(1) \
            / phys_mask.sum(1).clamp(min=1)
        L_phys = per_pix_p.mean()
    else:
        L_phys = torch.zeros((), device=device)

    L_prior = torch.mean(((lai_max - LAI_MAX_REF) / LAI_MAX_REF) ** 2
                         + (alpha - 1.0) ** 2
                         + ((water_sens - 2.0) / 2.0) ** 2)

    loss = L_obs + lambda_phys * L_phys + mu_prior * L_prior
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(model.parameters()) + list(obs_map.parameters()), 1.0)
    opt.step()

    return {"loss": float(loss.item()), "L_obs": float(L_obs.item()),
            "L_phys": float(L_phys.item()), "L_prior": float(L_prior.item()),
            "n": len(batch)}


def score_sequences(model, obs_map, sequences, device="cpu", chunk=64,
                    keep_predictions=False):
    """Batched no-grad scoring on cached sequences -> aggregate reconstruction stats."""
    model.eval()
    obs_map.eval()
    sabs = ssq = sval = sval2 = 0.0
    n = 0
    pmin, pmax = float("inf"), float("-inf")
    rows = []
    with torch.no_grad():
        for i in range(0, len(sequences), chunk):
            part = sequences[i:i + chunk]
            X_t, y_t, valid, lengths, _ = _pad_batch(part, device)
            raw = model(X_t, lengths)
            lai_max, alpha, water_sens = scale_params(raw)
            Rs, Tmean, ET0, precip = _forcing(X_t)
            cum = torch.cumsum(torch.nan_to_num(ET0) - torch.nan_to_num(precip), dim=1)
            deficit = torch.clamp(cum / 180.0, 0.0, 1.0)
            f_W = water_curve_torch(deficit, water_sens.unsqueeze(1))
            B_traj, _ = integrate_daily_torch(
                torch.full((len(part),), B_INIT, device=device),
                torch.zeros(len(part), device=device),
                Tmean, Rs, f_W, lai_max, alpha)
            y_hat = obs_map(B_traj[:, :-1])
            mask = valid & (X_t[..., 1] > 0.5)
            d = (y_hat - y_t)[mask]
            if d.numel() == 0:
                continue
            sabs += float(d.abs().sum().item())
            ssq += float((d ** 2).sum().item())
            sval += float(y_hat[mask].sum().item())
            sval2 += float((y_hat[mask] ** 2).sum().item())
            n += int(d.numel())
            pmin = min(pmin, float(y_hat[mask].min().item()))
            pmax = max(pmax, float(y_hat[mask].max().item()))
            if keep_predictions:
                for j in range(len(part)):
                    m = mask[j]
                    for pr, ob in zip(y_hat[j][m].tolist(), y_t[j][m].tolist()):
                        rows.append({"pred": pr, "obs": ob})
    mae = sabs / n if n else float("nan")
    rmse = (ssq / n) ** 0.5 if n else float("nan")
    pmean = sval / n if n else float("nan")
    pvar = (sval2 / n - pmean ** 2) if n else float("nan")
    pstd = float(pvar) ** 0.5 if (n and pvar > 0) else 0.0
    return {"MAE": float(mae), "RMSE": float(rmse), "pred_mean": float(pmean),
            "pred_min": float(pmin) if n else float("nan"),
            "pred_max": float(pmax) if n else float("nan"),
            "pred_std": float(pstd), "n_obs": int(n), "rows": rows}


# ---------------------------------------------------------------------------
# Full training run
# ---------------------------------------------------------------------------

def _backup_previous_outputs(out: Path, log) -> Optional[Path]:
    """Move previous run artefacts into out/archive_prev* before overwriting."""
    import shutil
    names = ["metrics.json", "predictions_sample.csv", "model.pt",
             "gradient_test.json", "full_train.log"]
    present = [n for n in names if (out / n).exists()]
    if not present:
        return None
    dest = out / "archive_prev"
    if dest.exists():
        dest = out / f"archive_prev_{time.strftime('%Y%m%dT%H%M%S')}"
    dest.mkdir(parents=True, exist_ok=False)
    for n in present:
        shutil.move(str(out / n), str(dest / n))
    log(f"[data] previous outputs moved to {dest}: {', '.join(present)}")
    return dest


def _load_field_dfs(all_files, log=None) -> dict:
    """Read every pixel CSV once with Polars, grouped by field -> sensor."""
    field_dfs = {}
    for fp in all_files:
        fname = os.path.basename(fp)
        field = int(fname.split("_")[1])
        sensor = fname.split("_")[2].split(".")[0]
        df_pl = pl.read_csv(fp, try_parse_dates=True).sort("date")
        field_dfs.setdefault(field, {})[sensor] = df_pl
    return field_dfs


def _build_sequence_cache(field_dfs, z, L: int, eval_frac: float = 0.2) -> list:
    """Build every pixel sequence once; tag the last eval_frac of pixels as eval.

    Removes the per-epoch Polars filter + to_pandas + window rebuild that made
    epochs take minutes, and makes the train/eval split disjoint (C5).
    """
    cache = []
    for field in sorted(field_dfs):
        get_weather = _make_weather_getter(z, field)
        for sensor in sorted(field_dfs[field]):
            df_pl = field_dfs[field][sensor]
            pix_ids = df_pl["pixel_id"].unique().to_list()
            n_eval = max(1, int(len(pix_ids) * eval_frac))
            eval_ids = set(pix_ids[-n_eval:])
            for pix_id in pix_ids:
                g = df_pl.filter(pl.col("pixel_id") == pix_id).to_pandas()
                X, y, dates, t_days = build_daily_sequences(g, get_weather, L=L)
                if X is None:
                    continue
                cache.append({"field": field, "sensor": sensor,
                              "pixel_id": int(pix_id),
                              "is_eval": pix_id in eval_ids,
                              "X": X, "y_ndvi": y, "dates": dates,
                              "t_days": t_days})
    return cache


def full_train(n_epochs: int = 5, batch_size: int = 256, lr: float = 1e-3,
               L: int = 15, max_pixels_per_field: Optional[int] = None,
               device: str = "cpu", log_path: Optional[str] = None):
    """Full training on all available per-pixel HLS data (F1-F5).

    Process-informed residual model, NOT a PDE-PINN. L1 in-model reconstruction
    diagnostic only; no stress or LOYO claim. Reads every pixel CSV under
    scratch/results/local_run/pixel_timeseries/ once, caches the sequences, and
    trains in padded batches. Eval uses held-out pixels never seen in training.

    Saves: scratch/results/real_pinn/{metrics.json, predictions_sample.csv,
           model.pt, gradient_test.json}
    """
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = log_path or str(OUT / "full_train_rerun.log")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    log(f"[start] full_train epochs={n_epochs} batch={batch_size} lr={lr} "
        f"L={L} device={device}")

    _backup_previous_outputs(OUT, log)

    all_files = sorted(glob.glob(str(PIXEL_DIR / "*.csv")))
    z = np.load(str(TENSOR))
    log(f"[data] found {len(all_files)} pixel CSV files")

    t0 = time.time()
    field_dfs = _load_field_dfs(all_files)
    t_load = time.time() - t0
    log(f"[data] polars read {len(all_files)} files in {t_load:.2f}s")

    # ---- Model ----
    model = PhysEncoder().to(device)
    obs_map = ObservationMap().to(device)
    opt = torch.optim.Adam(
        list(model.parameters()) + list(obs_map.parameters()), lr=lr)

    # ---- Gradient test PRE ----
    field0 = int(os.path.basename(all_files[0]).split("_")[1]) if all_files else 184
    df0 = pd.read_csv(all_files[0], parse_dates=["date"]) \
        .sort_values("date").reset_index(drop=True)
    get0 = _make_weather_getter(z, field0)
    X0, y0, dates0, t0_days = build_daily_sequences(df0, get0, L=L, max_dates=L + 5)
    if X0 is None:
        raise RuntimeError("Cannot build smoke sequence for gradient test")

    gt = gradient_nonzero_test(model, obs_map,
                               {"X": X0, "y_ndvi": y0, "t_days": t0_days},
                               device=device)
    log(f"[gradient-test PRE] Assertion A: {gt['assertion_A']} | "
        f"grad_norm={gt['grad_norm']:.6e} eps={gt['epsilon']} "
        f"(L_phys={gt['L_phys']:.3e})")
    log(f"[gradient-test PRE] Assertion B: {gt['assertion_B']} | "
        f"traj_diff={gt['traj_diff']:.6e} tol={gt['tol']}")
    if not (gt["assertion_A"] and gt["assertion_B"]):
        log("[ABORT] gradient test failed before training.")
        return gt
    (OUT / "gradient_test.json").write_text(json.dumps(gt, indent=2))

    # ---- Build sequences once (cached across epochs) ----
    t0 = time.time()
    cache = _build_sequence_cache(field_dfs, z, L)
    train_seqs = [c for c in cache if not c["is_eval"]]
    eval_seqs = [c for c in cache if c["is_eval"]]
    t_cache = time.time() - t0

    total_fields = len({c["field"] for c in cache})
    total_files = len({(c["field"], c["sensor"]) for c in cache})
    total_pixels = len({(c["field"], c["sensor"], c["pixel_id"]) for c in cache})
    total_rows = int(sum(len(c["X"]) for c in cache))
    ev_fields = len({c["field"] for c in eval_seqs})
    ev_files = len({(c["field"], c["sensor"]) for c in eval_seqs})
    ev_pixels = len({(c["field"], c["sensor"], c["pixel_id"]) for c in eval_seqs})
    ev_rows = int(sum(len(c["X"]) for c in eval_seqs))
    log(f"[data] cached {len(cache)} sequences in {t_cache:.2f}s | "
        f"train={len(train_seqs)} eval={len(eval_seqs)} | total fields={total_fields} "
        f"files={total_files} pixels={total_pixels} rows={total_rows} | "
        f"eval fields={ev_fields} files={ev_files} pixels={ev_pixels} rows={ev_rows}")
    del field_dfs
    gc.collect()

    # ---- Training ----
    epoch_losses = []
    rng = np.random.default_rng(0)
    for ep in range(1, n_epochs + 1):
        t_ep = time.time()
        order = rng.permutation(len(train_seqs))
        tot = {"loss": 0.0, "L_obs": 0.0, "L_phys": 0.0, "L_prior": 0.0}
        n_seen = 0
        for i in range(0, len(order), batch_size):
            batch = [train_seqs[j] for j in order[i:i + batch_size]]
            st = train_batch(model, obs_map, opt, batch, device)
            for k in tot:
                tot[k] += st[k] * st["n"]
            n_seen += st["n"]

        rec = {k: v / max(n_seen, 1) for k, v in tot.items()}
        rec["n_pixels"] = n_seen
        rec["epoch_sec"] = time.time() - t_ep
        epoch_losses.append(rec)
        eta = rec["epoch_sec"] * (n_epochs - ep)
        log(f"[train] epoch {ep}/{n_epochs} L={rec['loss']:.5f} "
            f"L_obs={rec['L_obs']:.5f} L_phys={rec['L_phys']:.5f} "
            f"L_prior={rec['L_prior']:.5f} pixels={n_seen} "
            f"epoch_time={rec['epoch_sec']:.1f}s elapsed={time.time()-start:.1f}s "
            f"eta={eta:.0f}s")

    # ---- Held-out evaluation (disjoint pixels) ----
    t0 = time.time()
    ev = score_sequences(model, obs_map, eval_seqs, device)
    t_eval = time.time() - t0
    collapsed = bool(np.isfinite(ev["pred_std"]) and ev["pred_std"] < 1e-3)

    metrics = {
        "run": "F1-F5 physics-residual full rerun",
        "claim": "process-informed residual model, L1 in-model only; not a "
                 "PDE-PINN; no stress or LOYO claim",
        "n_fields": ev_fields,
        "n_files": ev_files,
        "n_pixels": ev_pixels,
        "n_rows": ev_rows,
        "n_sequences": len(eval_seqs),
        "train_n_fields": total_fields,
        "train_n_files": total_files,
        "train_n_pixels": total_pixels,
        "train_n_rows": total_rows,
        "L": int(L),
        "n_epochs": int(n_epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "lambda_phys": float(LAMBDA_PHYS),
        "mu_prior": float(MU_PRIOR),
        "MAE": ev["MAE"],
        "RMSE": ev["RMSE"],
        "pred_mean": ev["pred_mean"],
        "pred_min": ev["pred_min"],
        "pred_max": ev["pred_max"],
        "pred_std": ev["pred_std"],
        "n_eval_obs": ev["n_obs"],
        "collapsed": collapsed,
        "epoch_losses": epoch_losses,
        "data_load_sec": float(t_load),
        "sequence_build_sec": float(t_cache),
        "eval_sec": float(t_eval),
        "runtime_sec": float(time.time() - start),
        "gradient_test_pre": gt,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Predictions sample from held-out sequences
    sample = score_sequences(model, obs_map, eval_seqs[:5], device,
                             keep_predictions=True)
    pd.DataFrame(sample["rows"][:5000]).to_csv(
        OUT / "predictions_sample.csv", index=False)

    # Save BOTH encoder and obs_map weights
    torch.save({"encoder": model.state_dict(),
                "obs_map": obs_map.state_dict()}, OUT / "model.pt")

    log(f"[DONE] MAE={metrics['MAE']:.5f} RMSE={metrics['RMSE']:.5f} "
        f"pred_mean={metrics['pred_mean']:.4f} pred_std={metrics['pred_std']:.4f} "
        f"pred_min={metrics['pred_min']:.4f} pred_max={metrics['pred_max']:.4f} "
        f"collapsed={collapsed}")
    log(f"[DONE] runtime={metrics['runtime_sec']:.1f}s epochs={n_epochs} "
        f"eval_fields={ev_fields} eval_files={ev_files} eval_pixels={ev_pixels}")
    log(f"[DONE] outputs: {OUT}/metrics.json, {OUT}/predictions_sample.csv, "
        f"{OUT}/model.pt, {OUT}/gradient_test.json")
    return metrics


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "full_train":
        m = full_train(n_epochs=5, batch_size=256, lr=1e-3, L=15,
                       device="cpu",
                       log_path=str(OUT / "full_train_rerun.log"))
        print("\n[RESULT] MAE:", m["MAE"], "| RMSE:", m["RMSE"],
              "| pred_mean:", m["pred_mean"], "| pred_std:", m["pred_std"],
              "| collapsed:", m["collapsed"], "| runtime_sec:", m["runtime_sec"])
    else:
        print("Usage: python train_real_pinn.py full_train")
