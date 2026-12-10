---
name: physics-integrity-audit
description: Audit physics-guided / PINN model code in this repo for scientific defects (target leakage into physics, locked stress factors, dead physics loss, unit/time mismatch, learnable physics gain, eval on training data, hardcoded paths, placeholders). Use before ANY training run, before committing model/training code, when reviewing results, and whenever ARCHITECTURE.md changes.
---

# Physics Integrity Audit

**Required companion skill:** Before implementing or changing any physical equation, first complete `skills/physics-research-first/SKILL.md`. This audit is the post-implementation gate; it cannot substitute for literature research, dimensional derivation, or identifiability analysis.

Born from the 2026-12-09 review (`Research/34_Physics_Integrity_Fix_Plan.md`): `train_real_pinn.py` fed the observed NDVI target into APAR, locked f_W/f_VPD/s_vig to 1, mixed a [0,1] state with a g m⁻² d⁻¹ RHS on a row-index clock, let a learnable gain shrink physics, and scored on training data — while its gradient test passed. A passing gradient test proves physics *touches* the network, not that the physics is *right*. This skill closes that gap.

## When to run (all binding, see AGENTS.md "Physics Integrity Gate")

1. Before any training command is handed to the owner.
2. Before committing any file under `scratch/` that defines a model, loss, physics RHS or evaluation.
3. Before reporting a metric in `done.md`, `MEMORY.md` or `Research/`.
4. After any edit to `ARCHITECTURE.md` §2–§4.

## Procedure

1. **Static audit** (seconds, stdlib):
   `python -X utf8 scratch/audit/physics_audit.py` (default: all non-test `scratch/*.py`; pass paths to narrow).
   Exit 1 = open HIGH finding. Each finding is a question to answer:
   - fix it, or
   - waive it on that line with `# audit-ok: R<n> <reason>` — reason must say *why it is scientifically correct here*, not "smoke only". Waivers are listed in every report and reviewed by the auditor agent.
2. **Runtime contract** (`scratch/audit/physics_contract.py`): every model module must expose its physics RHS as a plain callable and have a pytest calling `assert_contract(...)` with:
   - C1 `target_independence` — RHS unchanged when the observed target changes.
   - C2 `stress_sensitivity` — each stress/limitation factor is a live input; lowering it lowers growth.
   - C3 `unit_consistency` — d(state)/d(time) unit equals RHS unit (declare both in ARCHITECTURE.md).
   - C4 `physics_not_gated` — λ_phys > 0; any learnable physics gain bounded in [0.8, 1.2].
   - C5 `split_disjoint` — no (field, pixel, date) key is both trained on and scored.
3. **Ten-question review** (answer each in one line in the PR/commit body or `done.md`):
   1. What is the state, its unit, and its clock (days)?
   2. Which inputs feed the physics RHS? Is any of them the training target or derived from it?
   3. Which factors can represent stress, and can each one actually move?
   4. Is every physics term in the loss with λ > 0? Can the optimiser switch it off?
   5. Does the encoder see observations (inference) or only time/weather (curve fitting)?
   6. What is held out (year, spatial block of fields, masked gaps), and is eval only on it?
   7. Which baseline is strongest on this task (e.g. calendar interpolation MAE 0.0192 for gap-fill) and is it in the same harness?
   8. Which ablations isolate the physics (λ=0 NN, physics-only M0, PINN)?
   9. Seeds, epochs-to-plateau, run manifest (command/env/SHA/data hashes)?
   10. Claim level (design-only / L1–L2) and what is NOT claimed?
4. **Record** in `ARCHITECTURE.md`: update the component table, equations/units, data-flow, and the Defect Register (status open → fixed with commit SHA). A change to a model without an ARCHITECTURE.md update is incomplete.

## Output

Short report: audit counts (HIGH/MEDIUM/waived), contract results C1–C5, the ten answers, verdict `READY TO TRAIN` / `NOT READY` with the blocking items. Never soften a HIGH to get a READY.

## Adding a rule

When a new defect class is found, add a rule to `physics_audit.py` with a positive and negative test in `scratch/test_physics_audit.py`, and a row in ARCHITECTURE.md §6.
