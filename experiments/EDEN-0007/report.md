# EDEN-0007 — COMMON GROUND

**Project:** GENESIS  
**Status:** Pilot validated; standard evaluation pending.

## Objective

Evaluate the embodied developmental fitness of AEON, TRINITY-S, AEON-S v0.1 and AEON-S v0.2 K1 using a common physiological environment and action-learning mechanism.

## Method

Fresh neural individuals undergo environmental calibration, 600 protected developmental steps and three independent 300-step adult evaluations.

All candidates use a common Expected SARSA controller initialized with zero action weights.

Non-neural controls include current body observations and explicit three-event sensory history.

## Evaluation

- Adaptive survival
- Frozen survival
- Stress adaptation
- Juvenile metabolic support
- Food acquisition
- Energy management
- Collision frequency
- Computational cost
- Parameter integrity

## Acceptance criteria

Adaptive lifespan ≥262.73 steps, frozen lifespan ≥222.53 steps and stress lifespan ≥255.27 steps.

Corresponding survival thresholds are 70%, 43.33% and 63.33%.

Neural advantage requires at least 10 additional mean adult steps over both non-neural controls and improvement in at least four of five brain seeds.

## Limitations

The common controller deliberately excludes the original AEON forecasting and residual decision mechanisms.

Native architectures differ in feature widths, sensory processing and computational requirements. Full-feature padding does not equalize effective parameter counts.

The matched representation condition uses a fixed projection rather than learned dimensionality reduction.

TRINITY retains its native serial cognitive mechanisms but is freshly calibrated for EDEN rather than using its historical symbol prediction weights.

The environment is shared in distribution and initialization, but experienced trajectories differ as actions diverge.

Stress is introduced after 150 adult steps; earlier deaths do not measure adaptation to that intervention.

## Verdict

Pending standard evaluation.