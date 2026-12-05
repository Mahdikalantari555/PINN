# Paper Notes — AgriPINN (Shi et al., 2026)

- **Read:** 2026-12-05, full text, 13 pages, from `/home/mahdi/RS/Thesis/new_papers/1-s2.0-S2772375526007641-main.pdf`
- **Publication status:** peer-reviewed journal article, open access (CC BY); received 2026-04-06, accepted 2026-09-02
- **What it is evidence for:** supervised biomass prediction with a soft process constraint
- **What it is not evidence for:** anomaly detection, self-supervision, satellite time series at field scale

- **Full citation (APA 7):** Shi, Y., Srivastava, A. K., Behrend, D., Gaiser, T., Thuy, N. H.,
  Zhang, X., Sobeih, T., Ewert, F., Halder, K., & Han, L. (2026). AgriPINN: A process-informed
  neural network for interpretable and scalable crop biomass prediction under water stress.
  *Smart Agricultural Technology, 15*, 102539. https://doi.org/10.1016/j.atech.2026.102539

- **Problem and setting:** Estimate above-ground dry biomass (AGB, t ha⁻¹) of winter wheat and
  maize under water stress, and expose process-consistent estimates of leaf area index (LAI),
  photosynthetically active radiation (PAR), radiation-use efficiency (RUE) and a water-stress
  factor `F_W ∈ [0, 1]`. AGB is the only supervised target. Affiliations: Manchester
  Metropolitan University, ZALF, University of Bonn.

- **Method:** A CNN backbone receives an agro-environmental tensor (climate, soil, management)
  and time, and outputs AGB, LAI, PAR, RUE and `F_W` jointly. The time derivative of the
  predicted AGB is obtained by automatic differentiation and compared with a reduced LINTUL5
  light-use-efficiency growth law:

  `dAGB/dt = RUE · PAR · (1 − e^(−k·LAI)) · F_W`  (paper eq. 1)

  The process residual is `r = ΔAGB_θ − RUE · PAR · (1 − e^(−k·LAI)) · F_W` (eq. 4) and the
  objective is `L = L_data + λ·L_phys` (eq. 5), with `L_data` a squared-error term on AGB only.
  Respiration, organ allocation, nutrients, pests and cultivar effects are left implicit.

- **Data and labels:**
  1. Pretraining: SIMPLACE simulations, winter wheat and maize, 397 German NUTS-3 regions,
     1951–2015, 24,375 samples, stratified five-fold cross-validation.
  2. Fine-tuning and physiological check: one field experiment at Selhausen (TERENO), winter
     wheat 2016 and maize 2017–2018, three water treatments (sheltered, rainfed, irrigated).
     Measured LAI, PAR, RUE and `F_W` are withheld from training and used only after the fact.
  3. Spatial check: winter wheat 2016 across Germany; ERA5 climate downscaled to 250 m with
     MODIS NDVI; county yields converted to AGB with a fixed harvest index of 0.55.

- **Training:** PyTorch 2.1 on an RTX 2080 Ti; Adam, learning rate 10⁻³ with cosine annealing,
  batch 128, dropout 0.3, at most 1,000 steps; seed fixed at 42; λ selected on validation RMSE.

## Results as reported

| Method | Wheat RMSE | Wheat MAE | Wheat CC | Maize RMSE | Maize MAE | Maize CC |
|---|---|---|---|---|---|---|
| Random Forest | 2.46 | 0.45 | 0.72 | 2.58 | 0.49 | 0.68 |
| XGBoost | 2.24 | 0.39 | 0.76 | 2.37 | 0.42 | 0.73 |
| CNN–Transformer | 2.02 | 0.34 | 0.78 | 2.32 | 0.38 | 0.72 |
| SLTF | 1.56 | 0.22 | 0.88 | 2.08 | 0.29 | 0.81 |
| ConvLSTM–ViT | 1.65 | 0.33 | 0.82 | 1.83 | 0.37 | 0.87 |
| AgriPINN | 1.42 | 0.21 | 0.94 | 1.79 | 0.25 | 0.92 |

*Table 1. "Main benchmark" (paper Table 2, p. 5). Units t ha⁻¹. The data behind this benchmark
are not named in the text. Reduction against CNN–Transformer: 29.7 % and 22.8 %; against the
strongest baseline (SLTF, ConvLSTM–ViT): 9.0 % and 2.2 %.*

| Method | Sheltered | Rainfed | Irrigated |
|---|---|---|---|
| LINTUL5 (process model) | 1.92 | 4.40 | 3.06 |
| AgriPINN | 1.83 | 2.25 | 2.03 |
| ConvLSTM–ViT | 2.06 | 6.82 | 5.88 |
| SLTF | 4.47 | 9.39 | 8.85 |
| CNN–Transformer | 4.61 | 9.45 | 8.53 |

*Table 2. Winter-wheat RMSE by water treatment (paper Table 3, p. 5).*

| Backbone | Parameters (M) | Original: sheltered / rainfed / irrigated | Process-informed: sheltered / rainfed / irrigated |
|---|---|---|---|
| 1D-CNN | 0.7 | 6.74 / 5.32 / 6.85 | 1.83 / 2.25 / 2.03 |
| LSTM | 0.5 | 5.59 / 6.32 / 5.58 | 1.86 / 1.98 / 2.18 |
| ResNet-18 | 11.7 | 2.17 / 2.03 / 2.56 | 1.81 / 1.89 / 1.92 |
| Temporal fusion transformer | 5.7 | 2.23 / 2.92 / 2.47 | 1.88 / 1.93 / 1.98 |

*Table 3. Same process residual added to four backbones, parameter count unchanged (paper
Table 5, p. 9). RMSE in t ha⁻¹.*

| λ | 0 | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.60 | 0.80 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|
| Mean RMSE | 2.817 | 2.303 | 2.120 | **2.037** | 2.063 | 2.123 | 2.263 | 2.420 | 2.617 |
| Normalised process residual | 1.00 | 0.61 | 0.43 | 0.29 | 0.24 | 0.21 | 0.17 | 0.15 | 0.14 |

*Table 4. Sensitivity to the process-loss weight (paper Table 6, p. 10). λ = 0.20 is selected.*

| Pretraining | Mean RMSE | Mean R² | Mean CC |
|---|---|---|---|
| Field data only | 2.777 | 0.863 | 0.880 |
| Simulation pretraining + field fine-tuning | 2.037 | 0.927 | 0.920 |

*Table 5. Ablation of simulation pretraining (paper Table 7, p. 10).*

| Noise on simulated labels | 0 % | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|---|
| Mean field RMSE | 2.037 | 2.060 | 2.110 | 2.217 | 2.370 |
| Increase | 0.0 % | 1.1 % | 3.6 % | 8.8 % | 16.4 % |

*Table 6. Sensitivity to multiplicative noise on the pretraining labels (paper Table 8, p. 10).*

| Treatment | LAI | PAR | RUE | `F_W` |
|---|---|---|---|---|
| Sheltered | 6.0 | 5.2 | 6.0 | 4.2 |
| Rainfed | 5.0 | 6.2 | 7.1 | 5.1 |
| Irrigated | 5.6 | 5.7 | 6.6 | 4.7 |

*Table 7. Root mean square percentage error of the unsupervised latent outputs against
withheld field measurements (paper Table 4, p. 8).*

Spatial check: R² 0.837, RMSE 0.781 t ha⁻¹ against 0.802 and 0.998 for LINTUL5 (paper §5.3).

## Reviewer notes (what to check before citing)

1. **Task mismatch.** This is supervised regression of a smooth, integrated quantity
   (biomass). It says nothing about detecting departures from a trajectory, which is our task.
2. **Comparator choice and seed count.** The headline reductions use CNN–Transformer, the
   weakest neural baseline for both crops. Against the strongest baseline the reductions are
   9.0 % (wheat) and 2.2 % (maize), from a single seed.
3. **Much of the gain is the simulator.** Pretraining on SIMPLACE outputs lowers mean RMSE
   from 2.777 to 2.037 (Table 5), a larger step than the loss contributes in the backbone
   comparison for capable networks. The model is close to a learned, corrected emulator of
   LINTUL5.
4. **Where the loss helps.** The process residual rescues weak backbones (1D-CNN 6.74 → 1.83;
   LSTM 5.59 → 1.86 on the sheltered treatment) and improves strong ones by roughly 7–34 %.
   Once the constraint is present the result is nearly backbone-independent (1.81–2.25).
5. **Identifiability.** The authors state that compensating combinations of LAI, PAR, RUE and
   `F_W` can produce the same biomass increment. PAR in particular is a forcing derivable from
   the solar-radiation input, so its 5–6 % error is not evidence of an unsupervised latent
   state. Errors of 4–7 % on four unsupervised latents are better than the identifiability
   argument allows; the explanation, if any, is in the supplementary material, which was not
   available.
6. **Identical rows.** AgriPINN's treatment results (1.83 / 2.25 / 2.03) equal the
   process-informed 1D-CNN row of Table 5 in all three treatments. Either the backbone is the
   0.7 M-parameter 1D-CNN rather than the spatio-temporal CNN of Fig. 1, or the row was copied.
7. **Unnamed benchmark.** The "main benchmark" of Table 2 is not identified. The only dataset
   with a defined cross-validation split is the SIMPLACE simulation set. If Table 2 is scored on
   simulated labels, the model that embeds the generating equation has a home advantage.
8. **Spatial check.** The 250 m inputs are produced by downscaling ERA5 with MODIS NDVI and the
   reference is county yield, so vegetation information is on both sides.
9. **λ was chosen on a labelled validation target.** It cannot be transferred to a label-free
   setting without a substitute criterion.

## What transfers to our work

- **Form of the constraint matters.** AgriPINN's residual is always active, so λ changes every
  update. Our hybrid study's physics terms are hinge penalties that fire only on violations and
  are inactive (`01_` §4.2). A null for one form is not a null for the other.
- **Most of the benefit arrives at small λ.** λ = 0.05 already gives 66 % of the total RMSE
  reduction (2.817 → 2.303 of 2.817 → 2.037), and large λ hurts. Sensitivity to λ must be
  reported, not a single tuned value.
- **Backbone sweep as an ablation template.** The same residual into several backbones of
  different strength, parameter count unchanged, is the right design for our X1
  (`04_Experiment_Basis.md`).
- **Misspecification test.** Perturbing the simulator's labels and reporting graceful
  degradation is the template for perturbing a crop-coefficient curve.
- **Reporting practice.** Relative reductions are always given with the named comparator.

## Limitations stated by the authors

One field site, two crops, three seasons; Germany-only spatial evaluation; fixed harvest index;
structural bias in the reduced LINTUL5 equation; latent variables not uniquely identified and
their measurement uncertainty not propagated. Transfer to other crops, climate zones and
irrigation systems is not established.

## Requirements we do not meet

The method needs a labelled target, a calibrated process model for the crop, a large simulation
corpus and a labelled validation set for λ. None exists for sugarcane in this project: there are
no biomass labels, no planting or irrigation records to calibrate a sugarcane model, and no
simulation archive.

## Key numbers to quote

- Against the strongest baseline: −9.0 % RMSE (winter wheat), −2.2 % (maize); single seed.
- Backbone sweep: 1D-CNN 6.74 → 1.83 on the sheltered treatment; ResNet-18 2.17 → 1.81.
- λ curve: 2.817 (λ = 0) → 2.037 (λ = 0.20) → 2.617 (λ = 1).
- Pretraining ablation: 2.777 → 2.037.
- Latent RMSPE 4.2–7.1 % (identifiability not established).
