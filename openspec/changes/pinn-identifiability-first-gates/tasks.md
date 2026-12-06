# Tasks

## 1. Source and Specification Audit

- [ ] 1.1 Audit the existing `thesis_implementation` capability `physics-hybrid-growth-anomaly-study` and its archived 2026-12-04 change; record a citation note in `references/external-capability-delta.md` confirming which assumptions are historical versus deprecated for M0.
- [ ] 1.2 Reconcile Specification v2, Technical Review v2, and Phenology Acceptance Gate; record conflicts or "no conflict" in a dated note under `/home/mahdi/RS/Thesis/thesis_research/memory/` and verify every R1-R7 item is referenced.
- [ ] 1.3 Record all conflicting assumptions between the previous RUE model and M0 in `references/external-capability-delta.md`; verify the list covers cycle dependence, `t_start`, seven-parameter fitting, and NDVI-as-state.
- [ ] 1.4 Verify provenance of acquisition dates, optical channels and the thermal band by listing the actual sources inside the zarr (`time`, `bands`, `item_id`, attributes `grid.roi`) and the 159-row HLS cycle table; verify no `scene_inventory.parquet` dependency remains unresolved. (Corrected 2026-12-06: no weather series, METRIC names or 490-field cycle tables are part of the data.)
- [ ] 1.5 Preserve the previous study and Finding 29 as historical L2 evidence by adding an explicit "historical evidence, not physiological identification" statement in the audit note.

## 2. Mathematical Identifiability (D1)

- [ ] 2.1 Derive the latent-state scale invariance and record the transformation in a D1 note; verify the note states which parameter combinations are identifiable.
- [ ] 2.2 Define candidate reduced parameterizations around kappa and record the chosen reporting form; verify `eps_RUE` is not reported as independently measured.
- [ ] 2.3 Establish the admissible fPAR parameterization (fixed shape or absorbed) and record the source/assumption; verify the choice is cited or marked as an owner decision.
- [ ] 2.4 Record `k_VPD` as not estimable: there is no weather series in the data (corrected 2026-12-06), so the VPD and radiation confounding analysis cannot be run; verify the record states this.
- [ ] 2.5 Analyze harvest and senescence confounding and define the D5 comparison; verify the note states the condition that makes termination rate unidentifiable.
- [ ] 2.6 Define constrained observation-function families for NDVI/SAVI/NDMI and training-only fitting; verify the family, bounds, and channel-information report fields are named.
- [ ] 2.7 Define process-noise and initial-state uncertainty (`Q*Delta_d`, `B_0` anchor, clipping rule); verify missing observations cannot reduce uncertainty.
- [ ] 2.8 Produce a parameter identifiability table (parameter, status, evidence, action) and verify every free M0 parameter appears once.

## 3. Causal and Observation Model Review

- [ ] 3.1 Formalize actual acquisition-time indexing (`tau_t`, `Delta_d`) in a model-note; verify examples cover missing days and dual-sensor dates.
- [ ] 3.2 Correct sparse-observation emission notation (`L_d(k)=p(y_{tau_t}|k)` at acquisition else 1) and verify no daily fabricated observation remains in the notation.
- [ ] 3.3 Define daily state propagation and uncertainty update for gaps; verify the equation includes the non-negative `Q*Delta_d` term.
- [ ] 3.4 Separate nowcast and forecast information sets; verify forecast-only rule for early-warning claims is written into the protocol. (Corrected 2026-12-06: there is no weather input, so the forecast protocol has no exogenous information.)
- [ ] 3.5 Define the causal future-perturbation invariance protocol using `G(Y_{1:T},t)=G(Y_{1:t-1},t)` (corrected 2026-12-06: there is no weather array `W` in the data); verify tolerance `epsilon` and date set are listed as owner pre-registration items.
- [ ] 3.6 Specify treatment of missing and censored observations; verify missing, invalid, and censored cases are distinguished.

## 4. Numerical Pre-registration (Owner Decisions)

- [ ] 4.1 Record owner decision for D2 parameter-correlation threshold (0.9 proposed, unapproved) in a pre-registration note; verify the value is marked approved or rejected by owner.
- [ ] 4.2 Record owner decision for D4 saturation/censoring threshold; verify the metric definition and threshold are both present.
- [ ] 4.3 Record owner decision for D3 recovery-bias and interval-coverage criteria; verify simulation design and pass/fail rule are both present.
- [ ] 4.4 Record owner decision for D6 cross-sensor agreement criterion; verify the sensor pair, dates, and statistic are named.
- [ ] 4.5 Record owner decision for D8 preservation/baseline comparison criteria (including AC-20 minimum effect and alarm budget); verify each criterion has an owner-approved numeric or explicit qualitative rule.
- [ ] 4.6 Record all thresholds, splits, parameter bounds, stopping rules, invariance epsilon, and date sets in one pre-registration artifact; verify the artifact states "frozen before execution".

## 5. Feasibility Authorization and Diagnostic Evaluation

- [ ] 5.1 Complete the analytical D1 assessment and record pass/fail/inconclusive with evidence; verify every M0 parameter is classified.
- [ ] 5.2 Obtain separate owner authorization for diagnostic-only work (G1) and record it; verify the authorization states production artifacts remain unchanged.
- [ ] 5.3 Evaluate D2 on permitted training data only under G1 authorization; record profile-likelihood plots/intervals and verify no holdout/calibration data was used.
- [ ] 5.4 Evaluate D3 with known simulated parameters and sparse acquisition sampling under G1; record recovery bias and interval coverage and verify sparse sampling matches archive cadence.
- [ ] 5.5 Evaluate D4-D8 where prerequisites are available; record each diagnostic as PASS/FAIL/INCONCLUSIVE/BLOCKED with evidence paths.
- [ ] 5.6 Produce a signed research feasibility report summarizing D1-D8, claim boundary, and uncertainties; verify it includes the L2 ceiling and no physiological-stress claim.
- [ ] 5.7 Record the gate outcome for G2 (accepted/rejected/blocked) with owner decision; verify failed gates trigger fallback documentation, not parameter expansion.

## 6. Model-Family Decision (No Implementation)

- [ ] 6.1 Record the selected candidate family (mechanistic, statistical state-space, hybrid, or fallback A2) based on diagnostic evidence; verify the rationale cites D1-D8 outcomes.
- [ ] 6.2 Confirm the reduced parameter vector and uncertainty model in a decision note; verify no non-identifiable parameter remains freely estimated.
- [ ] 6.3 Confirm M0 data and observation contracts (sources, splits, missingness, censoring) in a decision note; verify contracts match verified provenance.
- [ ] 6.4 Obtain explicit owner authorization for a separate implementation change if G2 passes; verify the authorization names the target repository and change ID.
- [ ] 6.5 If feasibility fails, document fallback to A2 and the negative result; verify the report states no stronger physiological claim.

## 7. Prohibitions and Boundary Checks

- [ ] 7.1 Confirm no production model implementation, detector modification, checkpoint replacement, training/full-archive run, cycle-table edit, or production pipeline modification occurred in this change; verify with `git status` in affected repos.
- [ ] 7.2 Confirm no physiological or causal stress claim was added to research outputs; verify proposal/design/tasks/specs retain the L2 boundary.
- [ ] 7.3 Confirm implementation authorization was not inferred from documentation completion; verify G1/G2/G3 decisions are explicit owner records.

## Workflow follow-up

- Archive this change only after the owner's review decision is recorded and any required diagnostic reports are linked.
- If the owner approves amending `thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md`, create a separate OpenSpec change in `thesis_implementation` using `references/external-capability-delta.md` as input; do not archive that external delta from this PINN change.
- Verify the archived result with `openspec status --change pinn-identifiability-first-gates`.
