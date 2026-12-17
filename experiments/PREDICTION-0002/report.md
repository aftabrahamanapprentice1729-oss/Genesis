# PREDICTION-0002 — PERCEPTION

## Architecture

TRINITY v0.2.

CHRONOS-128: multiscale rotating temporal reservoir.

EQUINOX: nonlinear oscillator network.

RATE-S63: rate-based associative memory.

## Objective

Investigate whether associative perceptual reconstruction before temporal and nonlinear processing improves predictive robustness, and whether more effective online learning improves adaptation to environmental changes.

## Hypotheses

H1: Serial associative reconstruction reduces sensory corruption before information enters the temporal and nonlinear populations.

H2: Confidence-gated reconstruction preserves unfamiliar sensory information better than unconditional reconstruction.

H3: Recursive least squares improves adaptation to changing predictive relationships.

H4: Persistent prediction errors can provide an internally computed signal for regulating predictive learning.

## Experimental Design

Five independent seeds.

Three predictive environments.

Six architecture configurations.

Five sensory noise levels: 0%, 5%, 15%, 25% and 30%.

Five predictive learning policies evaluated at 0% and 15% noise.

Independent distant and related unfamiliar-pattern tests.

Clean training sequences and independent testing sequences.

Unannounced environmental rule change at trial 150.

Matched maximum 128-feature predictive readouts.

## Controls

Original parallel TRINITY.

CHRONOS and EQUINOX without associative features.

Unconditional associative sensory correction.

Confidence-gated associative correction.

Template-matching sensory correction.

Privileged clean-input oracle.

Frozen prediction weights.

Original and faster normalized online learning.

Ordinary recursive least squares.

Error-triggered recursive least squares.

## Measurements

Prediction accuracy.

Sensory reconstruction accuracy.

Exact sensory reconstruction.

Prediction error.

Adaptation speed.

Covariance-reset frequency.

Unfamiliarity rejection.

Architecture-level paired differences.

Measured processing time.

## Acceptance Criteria

At least 95% clean prediction accuracy per task.

At least 90% mean prediction accuracy at 15% sensory corruption.

At least 85% mean late adaptive recovery at 15% corruption.

At least three percentage points improvement over original perception and adaptation mechanisms, with positive differences across at least four of five seeds.

At least 95% rejection of distant unfamiliar patterns.

At least 80% rejection of related unfamiliar patterns.

## Limitations

The confidence gate uses manually selected thresholds.

Associative memory is acquired during separate familiarization and remains frozen during prediction.

The neural populations are not yet reciprocally connected.

Native observation durations remain inherited from previous implementations.

RLS introduces additional matrix storage and quadratic computational costs.

Outcome labels remain externally supplied.

Template matching and the oracle serve as engineering controls.

Unfamiliarity tests do not establish general-purpose novelty detection.

No autonomous world model, semantic understanding or consciousness has been established.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.