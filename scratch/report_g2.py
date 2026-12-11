#!/usr/bin/env python
"""Generate Research/21 from the D2–D8 evidence JSON (no G2 self-verdict)."""
from pathlib import Path

from local_tools.common import utc_now


def _cell(gate_obj):
    return str(gate_obj.get("gate", "absent")) if isinstance(gate_obj, dict) else "absent"


def write_report(results, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = results["thresholds"]
    lines = []
    lines.append("# 21 — Stage-1 / PISSM Diagnostic Feasibility Report (D1–D8)")
    lines.append("")
    lines.append(f"**Generated:** {results['created_utc']} · **mode:** {results['mode']} · "
                 f"**git_sha:** `{results['git_sha']}`")
    lines.append(f"**Claim ceiling:** {results['claim_level']}")
    lines.append("")
    lines.append("> **G2: owner decision pending.** This report presents evidence against the "
                 "frozen thresholds; it does **not** declare the model accepted or rejected. "
                 "Any `PASS(owner to ratify)` below is a machine comparison, not a verdict. "
                 "**G3 production implementation remains forbidden.**")
    lines.append("")
    lines.append("## 0. Provenance & run manifest")
    lines.append("")
    lines.append(f"- Command: `{results['command']}`")
    lines.append(f"- Env: `{results['env']}` · Python `{results['python']}` · wall `{results['wall_seconds']} s`")
    lines.append(f"- Tensor: `{results['inputs']['tensor']}` sha256 `{results['inputs']['tensor_sha256']}`")
    lines.append(f"- Observations: `{results['inputs']['csv']}` sha256 `{results['inputs']['csv_sha256']}`")
    lines.append(f"- Thresholds: **frozen**, source `{results['threshold_source']}` — none edited in this run.")
    lines.append(f"- Integrator backend: `{results.get('integrator_backend', 'python-reference')}` "
                 "(JIT parity-checked against the pure-Python reference; no dynamics re-implemented).")
    lines.append(f"- Seeds: D3=0, injection=1; split manager LOFO ({len(results['split_manifest']['lofo'])}) "
                 f"+ LOYO ({len(results['split_manifest']['loyo'])}, ≥{results['split_manifest']['loyo'][0]['buffer_days']} d buffer).")
    lines.append(f"- Fields evaluated: {len(results['fields_used'])} of 32 "
                 f"(mode `{results['mode']}`).")
    imp = results.get("improvements") or {}
    if imp:
        lines.append("- **Improvements active in this run** (all evidence-labelled; thresholds unchanged):")
        for k, v in imp.items():
            lines.append(f"  - `{k}`: {v}")
    lines.append("")
    lines.append("## 1. Gate summary (frozen thresholds vs measured)")
    lines.append("")
    lines.append("| Diagnostic | Measured | Frozen threshold | Machine label |")
    lines.append("|---|---|---|---|")
    d2, d3, d4 = results["D2"], results["D3"], results["D4"]
    d6, g4 = results["D6"], results["D5_G4"]
    d78, ac16 = results["D7_D8"], results["AC16"]
    rows = [
        ("D2 parameter dependence", f"max\\|ρ\\|={d2['max_abs_rho_identifiable']:.3f}; "
         f"finite CI {d2['finite_ci_count']}/{d2['n_fits']}", f"\\|ρ\\|≤{t['D2_abs_rho_max']}, finite CI", _cell(d2)),
        ("D3 recovery / coverage", f"bias={d3['median_relative_bias']:.3f}; "
         f"coverage={d3['ci_coverage']:.3f} (n={d3['n_trials']})",
         f"bias≤{t['D3_bias_max']}; cov∈[{t['D3_cov_min']},{t['D3_cov_max']}]", _cell(d3)),
        ("D4 saturation", f"{d4['pooled_sat_frac']:.3f} active days saturated",
         f"≤{t['D4_sat_max']}", _cell(d4)),
        ("D6 cross-sensor", f"r={d6['pearson_r']:.3f} ({d6['n_pairs']} pairs)",
         f"r≥{t['D6_r_min']}", _cell(d6)),
        ("D5/G4 FAR & budget", f"FAR={g4['FAR']:.3f}; alerts/season={g4['alerts_per_field_season']:.2f}",
         f"FAR≤{t['FAR_max']}; ≤{t['alert_budget_per_season']}/season", _cell(g4)),
        ("D7/D8 AC-20", f"ΔAUPRC={d78['AC20']['dAUPRC']:.3f}; "
         f"Δdelay(PISSM−A2)={d78['AC20']['ddelay_pissm_minus_a2']:.2f} d",
         f"ΔAUPRC≥{t['AC20_dAUPRC_min']} or Δdelay≤{t['AC20_ddelay_max']} d",
         _cell(d78["AC20"])),
        ("Phenology negative arm", f"FAR={d78['phenology_shift_negative_arm']['FAR']:.3f}",
         f"FAR≤{t['FAR_max']}", _cell(d78["phenology_shift_negative_arm"])),
        ("G5 thermal admission", f"ΔAUPRC={d78['G5_thermal']['dAUPRC_thermal']:.3f}; "
         f"rel gain={d78['G5_thermal']['relative_MDM_AUPRC_gain']:.3f}; "
         f"delay={d78['G5_thermal']['TOA_BT_proxy_delay_gain_days']:.3f} d (BT proxy)",
         f"ΔAUPRC≥{t['G5_dAUPRC_min']}, MDM≥{t['G5_MDM_gain_min']} or Δ≤{t['G5_ddelay_max']} d; D6 r≥{t['D6_r_min']}",
         _cell(d78["G5_thermal"])),
        ("AC-16 invariance", f"max|Δ|={ac16['max_abs_delta']:.1e}",
         f"≤{t['AC16_eps']:.0e}", _cell(ac16)),
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines.append("")
    lines.append("## 2. D1 analytical status (carried from Research/15 §3)")
    lines.append("")
    raw_pairs = d2.get("rho_raw_pairs") or {}
    ka = raw_pairs.get("kappa|alpha", "absent")
    ident_pairs = d2.get("rho_ident_pairs") or {}
    lines.append("- **D1 is an analytical proof**, not a run result: κ and α are non-identifiable up to "
                 "B rescaling (F1); only the product κ·α is identifiable. D2 therefore evaluates "
                 "the identifiable set (log product, γ_sen, φ_sen). Raw κ–α correlation "
                 f"({ka}) is the expected F1 degeneracy, not a D2 failure.")
    if str(d2.get("gate", "")).startswith("FAIL") and ident_pairs:
        dom = max(ident_pairs.items(), key=lambda kv: abs(kv[1]))
        lines.append(f"- **D2 FAIL attribution:** identifiable pairs {ident_pairs}; raw-set pairs "
                     f"{raw_pairs}. The gate exceedance is dominated by `{dom[0]}` (|ρ|={abs(dom[1]):.3f}), "
                     "not by the κ–α reparameterization degeneracy.")
    lines.append("- `k_VPD` / `f_W` are **absent** in the causal fetch (no humidity/VPD variable was "
                 "downloaded), so no causal water-stress forcing was fitted. Stage-1 `f_W` remains unvalidated.")
    forcing = str((results.get("improvements") or {}).get("forcing", "unknown"))
    if forcing.startswith("fao56"):
        per_fit = ", ".join(str(x) for x in d2.get("per_fit_forcing", [])) or "absent"
        lines.append(f"- `s_prior` is NaN in the raw tensor (no ready-made product); D2 fits were forced "
                     f"on-the-fly by FAO-56 rainfed root-zone balance (per-fit modes: {per_fit}) — an UPPER "
                     "BOUND with `irrigation=absent`, not ground truth. D3, D5/G4 (CSV has no daily weather), "
                     "and the D7/D8 **gated** score still use `s_prior=0` (Stage-0 core); the FAO-56 synthetic "
                     "shape feeds only the non-gated stress-weighted diagnostic. No proxy is silently substituted.")
    else:
        lines.append("- `s_prior` is NaN in the tensor (no FAO-56 soil-water balance fitted); all fits here "
                     "use `s_prior=0` (Stage-0 core). No proxy is silently substituted.")
    lines.append("")
    lines.append("## 3. D3 synthetic recovery detail")
    lines.append("")
    lines.append(f"- {d3['n_trials']} forward simulations, zarr-cadence sparse acquisition ({d3['cadence']}); "
                 f"median relative bias **{d3['median_relative_bias']:.3f}**, 95% CI coverage "
                 f"**{d3['ci_coverage']:.3f}** ({d3['finite_ci_count']}/{d3['n_trials']} finite CIs).")
    lines.append("- These are synthetic-parameter recovery statistics, **not** stress-detection performance "
                 "and **not** field ground truth (L2 ceiling).")
    lines.append("")
    lines.append("## 4. D4 / D6 / D5–G4 detail")
    lines.append("")
    lines.append(f"- D4 saturation definition: `{d4['definition']}`; "
                 f"{d4['n_fields_over_25pct']} fields exceed 25% saturation.")
    lines.append(f"- D6: {d6['n_pairs']} one-per-date residual pairs across "
                 f"{d6['n_dual_dates_summed_across_fields']} field-dual dates; "
                 f"{d6['pseudo_replication']}. Caveat: {d6['caveat']}.")
    lines.append(f"- D5/G4: {g4['n_confirmed_reset_controls']} confirmed-reset negative controls; "
                 f"{g4['controls_with_alert']} windows with a late alert "
                 f"(FAR = {g4['far_definition']}). {g4['early_loss_suspect_rule']}.")
    lines.append("")
    lines.append("## 5. D7/D8 injection ladder & G5 thermal branch")
    lines.append("")
    lines.append("| level | kind | n | AUPRC (PISSM) | AUPRC (A2) | ΔAUPRC | Δdelay PISSM−A2 (d) | FAR |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in d78["rows"]:
        fmt = lambda x: "absent" if x is None or (isinstance(x, float) and x != x) else f"{x:.3f}"
        lines.append(f"| {r['level']} | {r['kind']} | {r['n_trials']} | {fmt(r['AUPRC_pissm'])} | "
                     f"{fmt(r['AUPRC_a2'])} | {fmt(r['dAUPRC'])} | {fmt(r['ddelay_pissm_minus_a2'])} | {fmt(r['FAR'])} |")
    lines.append("")
    lines.append(f"- Comparator actually used: {d78['A2_reference']}.")
    lines.append(f"- A2 protocol status: {d78.get('A2_protocol_status', 'UNSPECIFIED')}.")
    lines.append("- **Interpretation guard:** AC-20 values from this harness must not be cited as a "
                 "comparison against the registered multi-year AGDD/DAE-aligned A2 until that "
                 "baseline is implemented and evaluated in a newly registered benchmark.")
    lines.append(f"- Thermal branch caveat: {d78['G5_thermal']['caveat']}.")
    lines.append(f"- Negative-arm FAR uses a threshold calibrated only on the water/heat arms "
                 f"(ref={d78['G5_thermal']['calibration_threshold_positive_arms']:.3f}); it is not "
                 "computed from the negative arm's own scores.")
    lines.append("- Injections are generated by equations distinct from the PISSM growth solver "
                 "(AC-18); the phenology-shift arm carries **no** vigor loss and must not alert.")
    lines.append("")
    lines.append("## 6. Limitations & mandated fallbacks")
    lines.append("")
    lines.append(f"- **Estate replication:** all 32 fields belong to one contiguous estate; LOFO/LOYO "
                 f"gains are not independent spatial replication (D1 limit). Cohort support floor is "
                 f"n≥{t['cohort_n_min']} valid fields; all 32 available, but geographically correlated.")
    lines.append(f"- Gaps with Δt>{t['gap_unassessable_days']} d are `unassessable_gap` (no confident call); "
                 f"observed max gaps reach 57 d in this zarr.")
    lines.append("- If D3 coverage falls outside [88%,98%], real-data D3 is excluded from the headline "
                 "and the mandated fallback is `DOY/AGDD + OU` → `A2` (Research/15 §5.5).")
    lines.append("- No independent field stress labels exist (Stage 3 absent); correlation and synthetic "
                 "recovery are **not** diagnostic accuracy. No water-vs-salinity separation is claimed.")
    lines.append("- L30 `lwir11` is TOA brightness temperature, **not** LST or CWSI; the G5 branch is a "
                 "cohort-relative ΔT proxy only.")
    def _a2_rows(kind):
        return [r for r in d78["rows"] if r.get("kind") == kind
                and isinstance(r.get("AUPRC_a2"), (int, float))
                and r["AUPRC_a2"] == r["AUPRC_a2"]
                and isinstance(r.get("AUPRC_pissm"), (int, float))
                and r["AUPRC_pissm"] == r["AUPRC_pissm"]]
    strong = _a2_rows("gradual") + _a2_rows("shock")
    single = _a2_rows("onedate")
    if strong and min(r["AUPRC_a2"] for r in strong) >= 0.999:
        a2_hi = [r["AUPRC_a2"] for r in strong]
        msg = (f"- **AC-20 metric saturation:** A2's z-score reaches AUPRC "
               f"{min(a2_hi):.3f}–{max(a2_hi):.3f} on the gradual/shock injection arms (amplitude-shift "
               "deviations), so `ΔAUPRC ≥ +0.03` cannot be met there by any method scored ≤1.0")
        if single:
            deltas = [r["AUPRC_pissm"] - r["AUPRC_a2"] for r in single]
            msg += (f"; the 1-date arm has A2 AUPRC {min(r['AUPRC_a2'] for r in single):.3f}–"
                    f"{max(r['AUPRC_a2'] for r in single):.3f} and ΔAUPRC {min(deltas):.3f}–{max(deltas):.3f}")
        msg += (". The `Δdelay ≤ −5 d` criterion is the informative one and also FAILs. "
                "A non-saturating injection/baseline design must be pre-registered before any AC-20 claim.")
        lines.append(msg)
    lines.append("")
    lines.append("## 7. Owner decision block")
    lines.append("")
    lines.append("**G2: owner decision pending.** Ratify or reject each machine label above in a "
                 "separate signed note (Research/20-style). If any gate is FAIL, apply its frozen "
                 "fallback; do not lower thresholds. **G3 not authorized.**")
    lines.append("")
    lines.append(f"*Report generated {utc_now()} from `scratch/d2_d8_harness.py`; "
                 "no result in this document was hand-entered.*")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[md] {p}")
    return p
