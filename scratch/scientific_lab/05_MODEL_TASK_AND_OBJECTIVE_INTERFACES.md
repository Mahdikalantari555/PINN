# 05 — Model, Task, and Objective Interfaces

## 1. Separation of concerns

The platform must not bind a particular architecture to a particular task or physics method. Use independent registries and validated composition.

- **Task:** defines the scientific question, input/target semantics, prediction contract, and evaluation protocol.
- **Model:** maps structured inputs to predictions, states, parameters, or distributions.
- **Physics:** provides process kernels, operators, priors, and constraints.
- **Objective:** defines how training signals are combined.
- **Optimizer:** defines parameter update behavior.
- **Evaluation protocol:** defines data splits, metrics, aggregation, and uncertainty.
- **Runner:** composes the above into an immutable run.

## 2. Task contract

Each task declares:

- task_id and version.
- scientific question and intended use.
- input schema and temporal availability rules.
- target schema and provenance requirements.
- prediction type (point, distribution, state, event, map).
- forecast origin/horizon if forecasting.
- valid spatial and temporal supports.
- missing-data policy.
- leakage constraints.
- evaluation protocol and primary metric.
- supported baseline families.
- limitations and evidence tier.

Initial task families:

1. Reconstruction / gap filling.
2. Forward forecasting.
3. Retrieval / state estimation.
4. Product emulation.
5. Classification / event detection.
6. Parameter estimation.
7. Equation discovery.
8. Process simulation / scenario analysis.

## 3. Model interface

Models should accept a typed batch or structured sample and return a standardized prediction object. Avoid a universal untyped dictionary with hidden key assumptions.

The output should support:

- prediction values.
- optional uncertainty/distribution parameters.
- optional latent state and parameter estimates.
- entity/time/grid identifiers.
- validity mask.
- optional diagnostics.
- model version and inference metadata.

Model metadata includes architecture, parameter count, trainable parameter count, backend, input/output schemas, deterministic status, and resource estimates.

## 4. Initial model families

- Persistence, climatology, seasonal/calendar and local-trend baselines.
- Linear/ridge/robust regression.
- MLP.
- CNN for spatial context where needed.
- GRU/LSTM.
- SSM/Mamba-like sequence models where implementation and compute budget justify them.
- Transformer only when data volume and task justify it.
- Process-only models.
- Hybrid process-ML models.
- State estimators and data-assimilation methods.
- Symbolic regression models for discovery, not necessarily prediction.

Do not build the full architecture zoo before the first benchmark. Start with the strongest simple baselines and MLP/GRU.

## 5. Objective and loss composer

An objective is a named, versioned component with:

- input fields and masks.
- formula and reduction policy.
- units or scale semantics.
- weighting strategy.
- valid sample requirements.
- behavior for empty masks.
- diagnostics (raw loss, weighted loss, count, distribution).
- gradient support status.
- references and limitations.

Potential objective components:

- Observation/data fit.
- Process residual.
- State bounds / parameter priors.
- Temporal regularity.
- Spatial regularity.
- Observation likelihood.
- Uncertainty likelihood.
- Cross-sensor consistency.
- Conservation or balance residual.

Do not combine all terms by default. The experiment must state the exact active components and weights. Report raw and weighted values separately. Test loss-weight sensitivity. Avoid a trainable scalar weight that can collapse a penalty without a principled uncertainty model.

## 6. Optimizer and training policy

Optimizer configuration is independent of model and physics. Support CPU-first defaults, deterministic settings where feasible, batch size, learning-rate schedule, gradient clipping, early stopping, checkpoint policy, and wall-clock/RAM budget.

A training run must record actual consumed steps, early-stop reason, warnings, and resource use. If a method cannot fit the budget, record the failure rather than silently shrinking the task.

## 7. Model/physics/task compatibility

Use explicit capability declarations:

- compatible input/output schema.
- required process modules.
- differentiability requirements.
- supported temporal mode (causal, bidirectional, assimilation).
- supported missingness pattern.
- supported spatial context.
- backend and resource constraints.

The registry should reject incompatible combinations before training and explain why.

## 8. Model comparison rules

A model comparison is valid only when:

- same dataset manifest and target version.
- same split manifest and forecast origins.
- same preprocessing fit scope.
- same evaluation rows or declared paired subset.
- equivalent training budget or documented budget analysis.
- same metric implementation and aggregation.
- multiple seeds where stochasticity matters.
- per-farm/time/phase diagnostics are retained.

A larger model can be reported as a different resource-performance trade-off, not automatically a fairer scientific comparison.
