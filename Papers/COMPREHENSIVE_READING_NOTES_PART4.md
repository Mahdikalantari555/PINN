# Comprehensive reading notes — four new papers (2026-12-09)

**Scope.** Deep read of the four PDFs that were in `Papers/` root on 2026-12-09, based on full-text extraction (not abstracts only). This is a research-notebook artifact: not a paper, not a validation report, and not evidence about our own fields.

**Date / environment.** 2026-12-09. CPU-only Fedora machine. Text extraction used Poppler `pdftotext -layout -enc UTF-8` (system `pdftotext`). No OCR. No model was trained or re-run.

**Claim labels**
- `[LIT]` — reported by the cited paper (read in the PDF/text we hold). Not independently reproduced by us.
- `[LIT-internal]` — caveat/limitation stated by the paper itself.
- `[LIT-critical]` — review observation about design/reporting; not a result.
- `[design-only]` — possible implication for our work; not implemented, not validated.

**Data-contract transfer note (PINN/AGENTS.md, staged contract).** Stage 0 verified source is `hls_farms_subset_2020_2025.zarr` only (HLS v2 L30+S30, 30 m, 32 farms, 2020–2025; `lwir11` = TOA BT, not LST; 57 dual-sensor dates). Stage 1 weather and Stage 2 Sentinel-1 are admissible only when explicitly declared+verified (currently absent). Absent: METRIC/ET/LST/CWSI/LAI products as inputs, farm attributes, harvest/irrigation/ECe/biomass/yield labels, validated cycle boundaries. Claim ceiling for this repo remains L1→L2 unless independent field evidence appears.

## Extraction / filing ledger

| Original root PDF | Moved PDF (`Papers/pdf/`) | Extracted text (`Papers/text/`) | pdfinfo pages | Text lines |
|---|---|---:|---:|---:|
| `1-s2.0-S2772375526007641-main.pdf` | `shi-2026-agripinn-process-informed-neural-network.pdf` | `shi-2026-agripinn-process-informed-neural-network.txt` | 13 | 799 |
| `ssrn-6889918.pdf` | `mujeeb-2026-physics-guided-date-palm-stress-detection-ssrn6889918.pdf` | `mujeeb-ssrn-6889918-physics-guided-date-palm-stress-detection.txt` | 29 | 1384 |
| `energies-13-02173.pdf` | `peng-2020-apsim-sugarcane-energy-potential-energies.pdf` | `peng-2020-apsim-sugarcane-energy-potential.txt` (already present) | 20 | 1288 |
| `s-n-lisson-modelling-sugarcane-production-systems-2000.pdf` | `lisson-2000-modelling-sugarcane-production-systems-II.pdf` | `lisson-2000-modelling-sugarcane-production-systems-II.txt` (already present) | 18 | 811 |

Notes: Peng 2020 and Lisson 2000 PDFs were root duplicates; their extracted texts already existed in `Papers/text/` and were previously summarized in `COMPREHENSIVE_READING_NOTES_PART3.md` (lines 29–30, 41–49, 103+). This file adds only short cross-references for them and gives full notes for the two genuinely new papers (AgriPINN, Mujeeb SSRN).

---
## 1. Shi et al. (2026) — AgriPINN (Smart Agricultural Technology)

**Citation (from PDF metadata/text).** Yue Shi, Amit Kumar Srivastava, Dominik Behrend, Thomas Gaiser, Nguyen Huu Thuy, Xin Zhang, Tam Sobeih, Frank Ewert, Krishnagopal Halder, Liangxiu Han. *AgriPINN: A process-informed neural network for interpretable and scalable crop biomass prediction under water stress.* Smart Agricultural Technology 15 (2026) 102539. DOI: 10.1016/j.atech.2026.102539. Received 6 Apr 2026; revised 31 Aug 2026; accepted 2 Sep 2026. (`text:1-60`)

**What it is.** `[LIT]` A process-informed NN for above-ground dry biomass (AGB) under water stress (wheat/maize, Germany temperate setting). It embeds a differentiable, reduced LINTUL5 light-use-efficiency biomass-growth equation as a soft training residual. (`text:31-45, 122-170`)

### Core method (LIT)
- **State/target:** supervised target is AGB only. The network jointly predicts latent physiological variables LAI, PAR, RUE, and water-stress factor `F_W` (sigmoid-constrained to [0,1]); these enter the process residual but their field measurements are *not* used as training targets — held out for post hoc evaluation only. (`text:38-44, 196-216, 330-360`)
- **Process constraint (reduced LINTUL5):** `∂AGB/∂t = RUE * PAR * (1 - exp(-k*LAI)) * F_W` (Beer–Lambert interception; fixed k; daily step; water stress explicit; non-negative accumulation). Missing/implicit: respiration, organ allocation, nutrient limitation, pest/disease, cultivar-specific processes. (`text:131-170`)
- **Loss:** `L = L_data + λ L_phys`, with `L_phys` the mean squared process residual (Eq. 4-8). λ selected by validation (chosen λ=0.20; U-shaped tradeoff: larger λ reduces residual but raises RMSE = over-regularisation by simplified equation). (`text:205-240, 395-418`)
- **Data:** (1) 65 years SIMPLACE simulations over 397 German NUTS-3 regions for pretraining; (2) 3 years wheat/maize field experiments (sheltered/rainfed/irrigated) for fine-tuning/temporal validation; (3) German national spatial evaluation (ERA5 0.25° + MODIS MOD09Q1 NDVI downscaled to 250 m; county yield stats converted to AGB with fixed harvest index 0.55). (`text:299-360`)
- **Comparator/baselines:** SIMPLACE/LINTUL5 (SlimWater/SlimRoots; water-stress explicit) as process comparator; RF, XGBoost, CNN-Transformer, SLTF, ConvLSTM-ViT. Same splits/budgets. (`text:318-390`)

### Reported results (LIT; not reproduced)
- Main benchmark: AgriPINN RMSE 1.42 t/ha (winter wheat) / 1.79 (maize); CNN-Transformer 2.02/2.32. RMSE reduction 29.7% (wheat) and 22.8% (maize) vs CNN-Transformer; 9.0%/2.2% vs strongest non-AgriPINN baseline per crop. (`text:42-45, 370-395`)
- Treatment-level (winter wheat RMSE): sheltered 1.83 (AgriPINN) vs 1.92 (LINTUL5); rainfed 2.25 vs 4.40; irrigated 2.03 vs 3.06. (`text:392-430`)
- Post-hoc latent RMSPE (held-out field measurements, not used in training/tuning/selection): LAI/PAR/RUE/F_W roughly 4.2–7.1% across treatments (Table 4). (`text:433-520`)
- Spatial transfer (Germany 2016, winter wheat): AgriPINN R²=0.837 RMSE=0.781 t/ha vs LINTUL5 R²=0.802 RMSE=0.998 (21.74% RMSE reduction). County-yield→AGB conversion uses fixed harvest index 0.55. (`text:500-560`)
- Backbone ablation (process residual added to 1D-CNN/LSTM/ResNet-18/TFT): improves all four; largest 1D-CNN sheltered 6.74→1.83 t/ha (72.85%, flagged as most favourable single setting). (`text:560-610`)
- Pretraining ablation: field-only mean RMSE 2.777 vs pretrain+finetune 2.037. Noise-perturbed simulated labels degrade gradually (0–30%). (`text:560-640`)

### Limitations / honesty cues (LIT-internal)
- Single field site for fine-tuning; only 2 crops, 3 growing seasons; Germany-only spatial evaluation. (`text:640-670, 700-740`)
- Fixed harvest-index conversion (0.55) introduces uncertainty; county reference vs 250 m predictions. Spatial result = consistency within similar German temperate domain, **not** unrestricted validation across climate zones. (`text:330-360, 520-560`)
- Reduced LINTUL5 equation = possible structural bias; latent outputs are "process-consistent latent estimates rather than uniquely recovered physiological states" (compensating combinations possible). Measurement uncertainty of physiological refs not propagated into RMSPE. (`text:620-670`)
- LINTUL5 is representative comparator only; APSIM/WOFOST/DSSAT not compared (would need model-specific calibration). (`text:640-660`)
- Runtime comparison descriptive only (GPU neural vs CPU LINTUL5; no hardware-neutral speedup). (`text:360-390, 610-640`)

### Relevance to this PINN repo (design-only, not validated)
- **Pattern worth noting:** a *soft* process residual (not hard PINN PDE solve) regularises trajectories while keeping a data-driven backbone — aligns with our "process-constrained/residual, not PDE-solving PINN" framing. Also the λ U-shape is a concrete caution against over-constraining with an imperfect process law.
- **Transfer blockers (Stage-0):** needs AGB supervision, LAI/PAR/RUE/F_W/harvest-index/yield references, and a calibrated process model driven by weather/soil/management — all absent here. The "latent physiological variables not supervised" idea is interesting, but without any field physiological refs our evaluation would be weaker than theirs.
- **Do not import claims:** Germany wheat/maize AGB results say nothing about Khuzestan sugarcane stress anomaly detection; no L4 stress evidence.

---
## 2. Mujeeb (2026, SSRN preprint) — Physics-guided date palm stress detection

**Citation (from PDF metadata/text).** Mubassir Javad Mujeeb (Lincoln University College, Kota Bharu, Malaysia). *Physics-Guided Cross-Attention for Spatial Generalization in Satellite-Based Date Palm Stress Detection.* SSRN preprint 6889918 (PDF CreationDate 2026-06-06 per metadata). `https://ssrn.com/abstract=6889918` not printed but filename/identifier indicates SSRN 6889918. (`text:1-40, metadata`)

**What it is.** `[LIT]` Weakly-supervised multimodal binary stress classifier for date palms. Combines frozen PaliGemma-3B vision tower with (a) PCDA (Physics-Counterfactual Deviation Attention) that queries image embeddings using differentiable counterfactual perturbations of FAO-56 soil-water balance, Beer-Lambert canopy greenness, and VPD stomatal stress; (b) SAPGI (Self-Adversarial Physics Gradient Injection). Sensor-free public data: Sentinel-2 L2A, ERA5-Land, HWSD v2.0. (`text:20-90, 160-260`)

### Core method (LIT)
- **Labels (critical):** no ground-truth physiological stress labels at scale. Proxy labels derived from spectral anomalies (NDVI anomaly) and a differentiable FAO-56 physics baseline / stress score. Authors explicitly frame as weakly-supervised and state performance = proxy-label agreement, not verified physiological stress. (`text:20-40, 52-60, 88-95, 640-700`)
- **Data/splits:** 25/28 farms (text varies: abstract says 25 farms across 14 countries; dataset section lists 28 farms / 6096 samples; 17 train, 11 unseen test farms across 9 countries). Sentinel-2 monthly median composites (Jan 2018–Feb 2025, cloud <20%, 3047 images). 89 variables (9 bands, 24 weather, 33 soil, NDVI, GDD, 4 derived stress features). `ndvi_z` excluded from final model (location-specific normalization). Train 5510 (41.7% stressed), val 237, spatial test 586 samples (37.9% stressed). (`text:120-170`)
- **Architecture:** residual formulation `S_phys + Δ` (neural correction to physics baseline). Frozen PaliGemma-3B vision tower (zero trainable vision params); only ~3.2M params optimized. PCDA cross-attention over counterfactual physics perturbations; SAPGI adversarial gradients along soil moisture/VPD. Loss includes focal + physics consistency + counterfactual consistency + attention entropy (per headings). (`text:160-260, 500-560, 660-700`)
- **Calibration/uncertainty:** isotonic regression reduced Brier 0.239→0.041. MC-Dropout (T=20, p=0.15) for epistemic uncertainty. (`text:560-610`)

### Reported results (LIT; not reproduced)
- Validation (best/selected runs reported): up to 0.9620 accuracy, 0.9604 F1 (model without ndvi_z & stress_score; 30 MC-dropout runs mean F1 0.9601±0.0128, min 0.9339 max 0.9868). (`text:30-40, 460-500`)
- Spatial generalization (11 unseen farms): overall accuracy 0.9742, weighted F1 0.9335 (abstract earlier states 0.9472 acc / 0.9335 F1 — small internal numeric inconsistency between abstract and results table narrative; flagged). Per-farm F1 ranges 0.88 (Al Jahra, hyper-arid) to 0.9796 (Hatta). (`text:30-36, 500-540`)
- Baselines: conventional (SVM/RF/XGBoost/simple CNN) much lower (best RF acc 0.7722 F1 0.5574); foundation baselines DINOv2_Small F1 0.8481 etc.; proposed higher (ROC-AUC 0.9923). (`text:520-560`)
- Robustness: degrades under mean shift/scaling beyond mild noise; stable at 10–20% feature dropout. Label-noise MC shows F1>0.88 at 5% noise. Proxy-label correlation with physics baseline r=0.62 (p<0.001). (`text:560-660`)

### Limitations / critical notes (LIT-internal / LIT-critical)
- **Proxy-label circularity risk:** labels derived from NDVI anomaly + FAO-56 physics baseline, while the model also consumes physics baseline/derived stress features and is evaluated against those proxy labels. Authors acknowledge proxy-label validity is not ground truth and report r=0.62 with the independent physics baseline — but "independent" is relative (same physics family/features). This is exactly the proxy-vs-truth / circularity trap our AGENTS warns about. (`text:20-40, 88-95, 620-660`)
- No field physiological ground truth (leaf water potential, soil EC, yield loss, irrigation logs). Spatial test = unseen farms but same sensing/labeling regime.
- Small/imbalanced test farms; frozen vision tower means low trainable count but also domain-fit assumptions; "modest in size" acknowledged. (`text:500-520`)
- Internal reporting inconsistency: abstract gives 0.9472 acc on unseen farms; results section gives 0.9742/0.9335 weighted F1 (different aggregation?). Needs care if cited. (`text:33-35, 500-510`)
- Preprint (SSRN), not peer-reviewed journal version in hand; treat as unvalidated preprint evidence.

### Relevance to this PINN repo (design-only, not validated)
- **Useful idea (bounded):** residual `physics_baseline + learned_correction` and counterfactual perturbation attention are conceptually aligned with "process-constrained residual" — but implemented on a totally different problem (date palm, image+tabular classification) with foundation-model embeddings we cannot run here.
- **Direct warning for us:** demonstrates how easy it is to get high F1 against proxy labels while having zero L4 stress evidence. Our repo must not repeat this pattern (no CWSI/METRIC-as-label/validation, no proxy labeled as stress truth).
- **Transfer blockers:** needs Sentinel-2 imagery pipeline + ERA5-Land + HWSD soil + PaliGemma/foundation model + GPU; targets classification with proxy stress labels. Our contract is HLS-zarr-only Stage 0, no labels, anomaly-detection framing, CPU-only.
