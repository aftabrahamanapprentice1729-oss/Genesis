# DREAM-0003C — PHANTASIA: Reconstruction

**Project:** GENESIS  
**Architectures:** AEON and TRINITY-S  
**Status:** Pending evaluation

## Background

PHANTASIA demonstrated poor extended nonlinear sequence generation.

PHANTASIA-B established that both architectures retain temporal information in their oscillator states. Additional readout compression was identified as a contributing bottleneck.

## Objective

Determine whether improved access to native and quadratic neural representations produces reliable extended autoregressive generation.

## Experimental Conditions

- NATIVE32
- NATIVE_FULL
- QUADRATIC32
- QUADRATIC_FULL

Controls:

- First-order Markov predictor
- Explicit three-event history predictor
- Oracle

## Methodology

Load the existing persistent architecture checkpoints.

Preserve each architecture's native sensory processing and neural dynamics.

Train independent ridge regression readouts using identical task-data sequences.

Evaluate internally generated trajectories without ground-truth feedback over horizons of 1, 2, 4, 8, 16 and 32 events.

Verify that original checkpoints, protected learned parameters and the physical environment remain unchanged.

## Acceptance Criteria

- Eight-step rollout accuracy of at least 80%.
- Improvement of at least 15 percentage points relative to NATIVE32.
- Improvement across at least four of five task-data seeds.
- Thirty-two-step rollout accuracy of at least 60%.
- Successful frozen-state and checkpoint integrity checks.

## Limitations

The experiment uses one persistent reference individual per architecture.

Task-data seeds are not independent brain topology seeds.

Full-dimensional prediction heads have different parameter counts.

The experiment uses externally initiated sensory-feedback generation rather than autonomous dreaming or direct latent-state prediction.

## Results

Pending.

## Verdict

Pending standard evaluation.