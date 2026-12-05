"""SAVI-led harvest detection with bare-soil rest handling and VI-progress states.

Scope
-----
This detector is **specific to the HLS 32-field subset** in this folder. It is
NOT the deployed fused-v3 detector behind ``cycles_490_v2.parquet`` and does
not claim parameter or output parity with it. It adapts the design already
reviewed in ``ssl_anomaly.phenology.mini`` (NDVI+SAVI oriented z-score,
``_greenup_index`` rest rule, ``growth_state`` S1–S4) to the daily Whittaker
grid used by this extractor.

Why SAVI
--------
SAVI corrects soil-background brightness, which matters in this archive because
harvest leaves bare soil and the post-harvest rest period is soil-dominated.
Both indices enter the boundary score with equal weight; a cycle starts at
greenup only when BOTH indices confirm a bare-soil plateau and a sustained
rise, so SAVI has veto power on the rest decision.

Operating point (documented, not tuned on a label)
--------------------------------------------------
  boundary prominence   0.30 on the mean oriented z-score (weak >= 0.10 kept as evidence)
  min boundary gap      120 real days
  bare_tol              0.06 index units above the post-harvest floor
  rise_tol              0.04 index units above that floor
  min rest / rise       45 / 20 days
  cycle length          180-540 days, measured GREENUP -> harvest (rest excluded)

This is an L2 candidate-boundary detector: no harvest date, stress label or
phase-anomaly claim is attached. Weak peaks are retained as reviewable evidence
and never split a cycle on their own.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ssl_anomaly.phenology.smoothing import to_daily_grid, whittaker_tune_lambda

WEAK_PROM = 0.10
PROMINENCE = 0.30
MIN_GAP_DAYS = 120
BARE_TOL = 0.06
RISE_TOL = 0.04
MIN_REST_DAYS = 45
MIN_RISE_DAYS = 20
MIN_DAYS = 180
MAX_DAYS = 540

PHASES = (
    "S1_establishment_growth",
    "S2_peak_growth",
    "S3_maturity_senescence",
    "S4_harvest_dormancy",
)
# within-cycle progress bounds for each state
PHASE_BOUNDS = (0.0, 0.25, 0.60, 0.85, 1.0)


def params_dict() -> dict:
    return {
        "weak_prominence": WEAK_PROM,
        "prominence": PROMINENCE,
        "min_gap_days": MIN_GAP_DAYS,
        "bare_tol": BARE_TOL,
        "rise_tol": RISE_TOL,
        "min_rest_days": MIN_REST_DAYS,
        "min_rise_days": MIN_RISE_DAYS,
        "min_cycle_days": MIN_DAYS,
        "max_cycle_days": MAX_DAYS,
        "phase_bounds": list(PHASE_BOUNDS),
        "score": "mean(-z(NDVI_smooth), -z(SAVI_smooth))",
    }


def growth_state(progress: float) -> str:
    """Map within-cycle progress [0,1] to a VI-progress growth state."""
    p = float(progress)
    if not np.isfinite(p) or p < 0.0 or p > 1.0:
        return "absent"
    for i in range(4):
        if PHASE_BOUNDS[i] <= p < PHASE_BOUNDS[i + 1]:
            return PHASES[i]
    return PHASES[3]


def prepare(t, ndvi, savi, quality):
    """Hampel-free Whittaker smoothing of both indices on one daily grid.

    Returns (grid, ndvi_smooth, savi_smooth, lambda_ndvi, lambda_savi).
    """
    lam_n, _ = whittaker_tune_lambda(t, ndvi, quality)
    lam_s, _ = whittaker_tune_lambda(t, savi, quality)
    gn, yn = to_daily_grid(t, ndvi, quality, float(lam_n))
    gs, ys = to_daily_grid(t, savi, quality, float(lam_s))
    if not np.array_equal(gn, gs):
        raise RuntimeError("NDVI and SAVI daily grids differ")
    return gn, yn, ys, float(lam_n), float(lam_s)


def score_series(yn, ys):
    """Mean oriented z-score; high = greenness drop = harvest-like."""
    def z(a):
        a = np.asarray(a, dtype=np.float64)
        return (a - np.nanmean(a)) / max(float(np.nanstd(a)), 1e-6)
    zn, zs = z(yn), z(ys)
    score = -0.5 * (zn + zs)
    score[~np.isfinite(score)] = np.nan
    return score, zn, zs


def detect_boundaries(grid, score, *, prominence=PROMINENCE, min_gap_days=MIN_GAP_DAYS):
    """Return (accepted peak indices, weak peak indices) on the daily grid.

    Peaks are ranked by score and accepted greedily with a real-day separation
    rule — index distance is wrong for irregular Landsat sampling (mini.py:155).
    """
    s = np.asarray(score, dtype=np.float64)
    idx = np.flatnonzero(np.isfinite(s))
    if idx.size < 3:
        return [], []
    fill = np.interp(np.arange(len(s)), idx, s[idx])
    peaks, props = find_peaks(fill, prominence=WEAK_PROM)
    ranked = sorted(
        (int(p) for p, pr in zip(peaks, props["prominences"]) if pr >= prominence),
        key=lambda p: fill[p], reverse=True,
    )
    chosen: list[int] = []
    for p in ranked:
        if all(abs(grid[p] - grid[q]) >= min_gap_days for q in chosen):
            chosen.append(p)
    weak = [int(p) for p, pr in zip(peaks, props["prominences"]) if pr < prominence]
    return sorted(chosen), weak


def greenup(grid, yn, ys, si, ei, *, bare_tol=BARE_TOL, rise_tol=RISE_TOL,
            min_rest_days=MIN_REST_DAYS, min_rise_days=MIN_RISE_DAYS):
    """Start index after bare-soil rest, rest days, and source label.

    ``si``/``ei`` are ARRAY indices. Rest is claimed only when both indices
    stay near their post-harvest floor for >= min_rest_days, then rise
    together for >= min_rise_days; otherwise the cycle starts at harvest.
    """
    lo, hi = si + 1, ei
    need = min_rest_days + min_rise_days
    if hi - lo < need:
        return si, 0, "no_rest"
    a, b = yn[lo:hi], ys[lo:hi]
    if np.isfinite(a).sum() < need or np.isfinite(b).sum() < need:
        return si, 0, "no_rest"
    fa, fb = float(np.nanmin(a[:30])), float(np.nanmin(b[:30]))
    bare = (a <= fa + bare_tol) & (b <= fb + bare_tol)
    n = 0
    while n < len(bare) and bool(bare[n]):
        n += 1
    if n < min_rest_days:
        return si, 0, "no_rest"
    rising = (a >= fa + rise_tol) & (b >= fb + rise_tol)
    for j in range(n, len(rising) - min_rise_days + 1):
        if rising[j:j + min_rise_days].all():
            gi = lo + j
            return gi, int(grid[gi] - grid[si]), "greenup"
    return si, 0, "bare_to_next"


def build_cycles(grid, score, yn, ys, *, ratoon_reset_days=540):
    """Build cycles whose LENGTH excludes the bare-soil rest period.

    Returns (rows, chosen_boundary_indices, weak_indices, unresolved).
    ``unresolved`` holds intervals rejected by the length bounds; they are
    retained as reviewable evidence (mini.py's UNRESOLVED_STATUSES pattern),
    never silently deleted and never promoted to cycles. ``ratoon_no`` resets
    when the harvest-to-harvest gap exceeds ``ratoon_reset_days`` (a long
    fallow implies replanting, not a continuing ratoon chain).
    """
    chosen, weak = detect_boundaries(grid, score)
    if not chosen:
        return [], chosen, weak, []
    starts = [None] + chosen
    ends = chosen + [len(grid) - 1]
    rows: list[dict] = []
    unresolved: list[dict] = []
    ratoon_no = 0
    prev_boundary = None
    for cid, (si, ei) in enumerate(zip(starts, ends), start=1):
        censored = si is None or ei == len(grid) - 1
        if si is None:
            start_i, rest, source = 0, 0, "series_start"
            kind, ratoon_no = "plant", 0
        else:
            start_i, rest, source = greenup(grid, yn, ys, si, ei)
            gap = int(grid[si] - prev_boundary) if prev_boundary is not None else 0
            if gap > ratoon_reset_days:
                ratoon_no = 0
                kind = "plant"
            else:
                ratoon_no += 1
                kind = "ratoon"
            prev_boundary = grid[si]
        length = int(grid[ei] - grid[start_i])
        if length < MIN_DAYS or (length > MAX_DAYS and not censored):
            unresolved.append({
                "t_start": int(grid[start_i]), "t_end": int(grid[ei]),
                "boundary_start": None if si is None else int(grid[si]),
                "rest_days": rest, "start_source": source,
                "length_days": length,
                "reason": "short" if length < MIN_DAYS else "overlong",
                "censored": bool(censored),
            })
            continue
        rows.append({
            "cycle_id": cid,
            "t_start": int(grid[start_i]),
            "t_end": int(grid[ei]),
            "boundary_start": None if si is None else int(grid[si]),
            "boundary_end": None if ei == len(grid) - 1 else int(grid[ei]),
            "start_harvest": si is not None,
            "end_harvest": ei != len(grid) - 1,
            "censored": bool(censored),
            "rest_days": rest,
            "start_source": source,
            "length_days": length,
            "kind": kind,
            "ratoon_no": ratoon_no,
            "state_bounds_day": [
                int(grid[start_i] + b * (grid[ei] - grid[start_i]))
                for b in PHASE_BOUNDS[1:-1]
            ],
        })
    # Renumber kept cycles consecutively; the original candidate-interval id
    # is retained in `candidate_id` so skipped intervals remain traceable.
    for n, row in enumerate(rows, start=1):
        row["candidate_id"] = row["cycle_id"]
        row["cycle_id"] = n
    return rows, chosen, weak, unresolved
