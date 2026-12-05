# Paper Notes — "Physics-Guided Cross-Attention for Spatial Generalization in Satellite-Based Date Palm Stress Detection" (Mujeeb, 2026)

- **Read:** 2026-12-05, full text, 29 pages, from `/home/mahdi/RS/Thesis/new_papers/ssrn-6889918.pdf`
- **Publication status:** unreviewed single-author preprint ("Preprint submitted to EJFA"; PDF dated 2026-06-06). Code, weights and feature tables are promised "upon acceptance … and completion of the associated patent application process".
- **Verdict:** **do not cite as evidence.** The tables do not agree with each other, several values cannot be ratios of the counts printed beside them, and the labels are built from the model's own inputs. Reusable only as a list of design ideas (last section).

- **Citation (APA 7, from the PDF):** Mujeeb, M. J. (2026). *Physics-guided cross-attention for
  spatial generalization in satellite-based date palm stress detection* [Preprint].
  SSRN 6889918. Affiliation given as Lincoln University College, Kota Bharu, Malaysia.
  `[UNVERIFIED: SSRN landing page not fetched; the local PDF is the source]`

## What it claims

Binary stress classification (water, heat or salinity) for date palms from Sentinel-2,
ERA5-Land and HWSD v2.0, with a frozen PaliGemma-3B vision tower. Reported: validation accuracy
0.9620, F1 0.9604, ROC-AUC 0.9923; F1 0.9335 on 11 farms never used in training. Labels are
proxies "derived from spectral anomalies and a differentiable FAO-56 soil-water balance".

## Method as described

- **Inputs.** 448 × 448 RGB composites of Sentinel-2 for the vision tower (1,152-dimensional
  embeddings); 72 tabular features (9 spectral bands, 24 weather, 33 soil, NDVI, growing degree
  days, 4 derived stress features).
- **"Physics" baseline** (paper eqs. 1–5). `Ks = (θ − 0.10) / (0.35 − 0.10)` with θ the
  ERA5-Land layer-1 soil moisture; `LAI = 6.0 · Ks`; `NDVI_pred = 1 − e^(−0.5 · LAI)`;
  `S_VPD = min(1, VPD / 3.5 kPa)`; `S_phys = 0.4 (1 − Ks) + 0.3 (1 − NDVI_pred) + 0.3 S_VPD`.
- **Counterfactual attention.** The physics variables (soil moisture, NDVI, VPD) are scaled by
  −20 %, 0 and +20 %, projected, and used as queries in a four-head cross-attention over the
  image embeddings.
- **Residual fusion.** `ŷ = σ(S_phys + Δ)`, with Δ a linear head over the tabular and attention
  vectors.
- **Adversarial term.** Predictions are forced to stay stable under a signed-gradient
  perturbation of size 0.05 on soil moisture and VPD.
- **Loss.** Focal loss + 0.35 · `L_phys` + 0.25 · `L_cf` + 0.05 · `L_ent` + 0.2 · `L_adv`, where
  `L_phys = MSE(Δ, 0) + MSE(ŷ, S_phys)` (eq. 22).
- **Training.** AdamW, 100 epochs, batch 4, early stopping patience 20, threshold chosen by
  maximising F1 on the validation set, seed 42.

## Data as described

28 farms in 14 countries; 17 training farms and 11 test farms; monthly Sentinel-2 composites,
2018-01 → 2025-02; 6,096 samples. Validation: 237 samples drawn from the training farms.

## Verification log

Everything below was read in the PDF itself; Tables 1–10 were also inspected as page images.

| # | Observation | Where | Why it matters |
|---|---|---|---|
| 1 | Training-farm sample counts run 230, 240, …, 390 (step 10) and stress rates 100.0, 85.0, 75.2, …, 5.1 % (step ≈ 5 points) down the list of 17 farms | Table 1, p. 16 | Image-derived counts do not line up in an arithmetic design; the table looks constructed |
| 2 | The columns of Table 1 sum to 5,270 samples and 2,218 stressed; its Total row says 5,747 and 2,386; Table 3 says 5,510 and 2,301 for the same 17 farms | Tables 1 and 3, p. 16 | Three different totals for one dataset |
| 3 | Recall 0.9792 for Ahvaz with 24 stressed samples, and 0.9737 for Isfahan with 19 | Table 6, p. 18 | With 24 cases recall can only be 23/24 = 0.9583 or 24/24 = 1.0000; with 19 cases only 18/19 = 0.9474 or 1.0000. The values cannot come from the counts printed beside them |
| 4 | Mean-shift and scale-factor tests give identical F1 at all three levels (0.9302, 0.8442, 0.6927); feature dropout of 10 % and 20 % leaves F1 exactly at the baseline 0.9464 | Table 10, p. 19 | Two different perturbations cannot agree to four decimals three times |
| 5 | "an observed false positive rate of 0.0 on the test split"; "every prediction of 'stressed' was correct. All errors were false negatives" | §4.5; §5.6 | Contradicted by the paper's own Fig. 7 (p. 25): test TN 352, **FP 12**, FN 18, TP 204; validation FP 5 |
| 6 | Accuracy on the unseen farms is 0.9472 in the abstract, 0.9742 in §5.2, and 1 − 0.0338 in §5.6; Fig. 7 gives 556/586 = 0.9488 | Abstract; §5.2; §5.6 | Four values for one number |
| 7 | Validation accuracy, precision and recall are 0.9620 / 0.9478 / 0.9732 in Tables 8–9 but 0.9705 / 0.9432 / 0.9765 from the Fig. 7 confusion matrix (230/237, 83/88, 83/85) | Tables 8–9, p. 19; Fig. 7, p. 25 | Table and figure come from different runs |
| 8 | "achieved **up to** 0.9620"; "maximum of 0.9868 (Run 09), representing the best-performing realization"; "removing `stress_score` alone increased F1 to 0.9867" | §5.7; §5.1; Table 8, p. 19 | Best-of-N selection presented as performance |
| 9 | Labels are proxies from an NDVI anomaly and a physics score; the 72 model features include `stress_score`, `ndvi_z`, `physics_stress`, `stress_zscore`; the baseline model was trained "including `ndvi_z` and `stress_score`"; `L_phys` pulls ŷ toward `S_phys`; the "independent physics baseline" (r = 0.62) is computed from the same soil moisture, NDVI and VPD | Abstract; Table 4, p. 17; §5.1; eq. 22; §5.10 | Circular: 0.96 measures agreement with the label formula, not stress |
| 10 | "Metadata (17 columns) was used only for spatial cross-validation", yet latitude is the third most important feature (0.7648) and `swvl1_mean`, the soil-moisture variable at the centre of the "physics", is near the bottom (0.0769) | §3.2; §5.6 | A location shortcut is in the model, and the physics input contributes almost nothing by the paper's own analysis |
| 11 | The only ablation removes two hand-crafted features (F1 goes up); there is no run without the counterfactual attention, without the adversarial term, without `L_phys`, or with plain PaliGemma embeddings | Table 8, p. 19 | No evidence that the named components cause anything |
| 12 | The "FAO-56 soil-water balance" has no water balance: no precipitation, irrigation, evapotranspiration or drainage term; θ is the 0–7 cm reanalysis layer for a deep-rooted tree crop; wilting point and field capacity are fixed constants | eqs. 1–5 | The word "physics" does not match the content |
| 13 | The 3.5 kPa stomatal-closure threshold "for date palms" is cited to Carr (2013), whose reference entry is a review about avocado | §4.1.3; reference list, p. 28 | Wrong source for the key constant |
| 14 | "decreasing SWIR reflectance indicates increasing water stress" | §5.6 | The relation runs the other way: SWIR reflectance rises as leaf water content falls |
| 15 | Prithvi-EO-1.0 validation F1 is 0.6757 in Table 9 and 0.8346 in Table 12; Random Forest is called the "best-performing baseline" in §5.7, DINOv2 in §5.3 | Tables 9 and 12, pp. 19–20 | Baseline results are not stable between tables |
| 16 | Hardware is "Apple M2 Max … 32 GB" in §4.4 and "Apple M2 with 16 GB" in §5.8; GPU timings are "demonstrated … using published performance data", not measured | §4.4; §5.8 | Reported scalability numbers are estimates |
| 17 | "25 date palm farms across 14 countries" in §3 against 28 farms everywhere else; "237 test samples from 3 farms across 2 countries" in §6.3 against 586 samples from 11 farms | §3; §6.3 | Text carried over from earlier versions |

*Table 1. Checks made on 2026-12-05. Source: the PDF named above.*

## What may be reused as design ideas (without evidence)

- **Prediction = physics baseline + learned residual.** This is the structure that finding 29
  calls `E4`/`E5` (`../../thesis_implementation/docs/findings/29_physics_hybrid_v2_fixed.md`).
- **Farm-level spatial holdout.** Training, validation and test farms are disjoint by design
  there; in our hybrid study validation is a separate year of the same fields.
- **Stability under perturbed weather inputs.** Requiring nearly unchanged output under a ±5 %
  perturbation of soil moisture and VPD is a reasonable regulariser for models that consume
  reanalysis weather. It is untested in the preprint and is listed as an optional arm in
  `04_Experiment_Basis.md`.

## What must not be taken from it

Any number, the claim that physics guidance improves spatial generalisation, the "FAO-56"
formulation, and the use of proxy labels as a training target evaluated against themselves.
