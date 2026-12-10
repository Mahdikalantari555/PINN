# Physics Engine scaffold

**Status:** API/kernel scaffold only. No real-data experiment is run or improved by this package yet. The audit and implementation gates are in `Research/39_Physics_Engine_Audit_Architecture_And_Plan.md`.

This package adds a composable contract layer; it does **not** replace `scratch/pissm_growth_core.py`, `scratch/water_balance.py`, `scratch/pinn_eta.py`, or the legacy NDVI experiments. Existing historic metrics remain claims in their source reports and must be reproduced before using this package in model comparisons.

## API

```python
import numpy as np
from scratch.physics_engine import Quantity, PhysicsGraph, PARFromRs, FAPARFromLAI, APARFromPARFAPAR

forcing = {
    "Rs": Quantity(np.array([20.0]), "MJ m-2 d-1"),
    "LAI": Quantity(np.array([2.0]), "m2 m-2"),
}
graph = PhysicsGraph([PARFromRs(), FAPARFromLAI(), APARFromPARFAPAR()])
result = graph.evaluate(forcing)
# result["APAR"] is Quantity(..., unit="MJ m-2 d-1", valid=...)
```

Supported starting kernels are PAR from solar radiation, Beer–Lambert fAPAR, APAR, a piecewise sugarcane temperature response, Tetens VPD and a bounded VPD response, RUE-limited biomass increment, and the existing empirical `ET0 × Kc(SAVI)` prior. NumPy is the reference backend; when input arrays are CPU PyTorch tensors, arithmetic remains differentiable. Unit mismatches, missing dependencies, invalid physical domains and output-key collisions fail fast. The graph is intentionally ordered and does not infer connections or convert units silently.

`ParameterSpec`, `ParameterEstimate`, and `ParameterSet` retain units, bounds, optional Gaussian prior information, calibration split provenance, and approximate uncertainty. `fit_parameters` in `calibration.py` uses bounded SciPy least squares and optional prior residuals. Its covariance approximation is local/diagnostic, not a Bayesian posterior. `strategies.py` defines independent extension points for loss, pretraining, features and calibration; none is enabled by default. `evaluation.py` provides strict group split and temporal embargo validation helpers.

## Limits and deferred components

- Equations and defaults are inherited from repository assumptions where applicable; they are not calibrated for Khuzestan. `RUEGrowth` requires a supplied `fW` and does not create a soil-water truth estimate.
- The ET kernel is an empirical Kc prior/emulator component—not an energy-balance ET model and not a validated actual-ET estimate. METRIC remains a model-derived target only.
- No canopy/NDVI inversion, water-balance update, phenology/harvest classifier, senescence module, ET energy balance, trainer, or full real-data adapter is promoted by this scaffold. Their data requirements and rationale for deferral are documented in Research/39.
- `LAI`, irrigation, root-zone soil moisture, independent biomass and actual ET are not observed in the currently described archive. Parameter identifiability must be assessed before fitting latent crop parameters.
- The isolated synthetic experiment is not consumed as real data or used as evidence of transfer.

## Tests

```bash
.venv/bin/python -m pytest -q scratch/physics_engine/test_engine.py
```

Tests cover equation parity with the existing NumPy core, unit/domain/missing-input checks, graph wiring, Torch gradients and parameter recovery on a small deterministic software fixture. These are software tests, not crop calibration or scientific validation.
