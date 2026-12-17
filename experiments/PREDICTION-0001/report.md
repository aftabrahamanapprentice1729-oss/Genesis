# PREDICTION-0001 — ANTICIPATION

## Objective

Investigate whether complementary temporal, nonlinear and associative neural mechanisms can support learned prediction of future sensory events.

## Architecture

TRINITY v0.1 integrates three independently operating neural populations.

CHRONOS-128:
Formerly ROT-M128. A multiscale rotating reservoir responsible for temporal representation.

EQUINOX:
Complex-valued nonlinear oscillator architecture.

RATE-S63:
Rate-based neural representation combined with dense Storkey associative memory.

The three populations contain 192 neural units in total. Their extracted representations produce 384 features before dimensionality reduction.

## Hypotheses

H1: CHRONOS improves predictions involving delayed dependencies.

H2: EQUINOX improves predictions requiring nonlinear relationships.

H3: RATE-S associative retrieval improves predictions under corrupted sensory input.

H4: Combined neural representations provide complementary predictive information.

H5: Online prediction-error learning supports adaptation after an environmental rule change.

## Experimental Design

Five fresh independent seeds.

Three predictive environments: transition, delayed dependency and nonlinear XOR.

Four sensory symbols represented by 64-component bipolar patterns.

600 training trials per environment.

300 testing trials per environment.

An unannounced rule change at test trial 150.

Fifteen percent sensory bit corruption in the noisy testing condition.

Maximum 128-feature primary decoder budget.

Additional unrestricted combined-architecture readouts.

## Controls

Individual neural architectures.

All three two-component architecture combinations.

TRINITY without associative retrieval.

RATE without associative retrieval.

Explicit linear and nonlinear history controls.

Frozen prediction weights.

Adaptive prediction weights.

## Learning Mechanisms

Separate RATE sensory encoding calibration.

Bounded recurrence-dependent familiarization.

Storkey associative consolidation.

Frozen associative memory during prediction.

Standardized feature fusion.

Ridge-trained initial prediction weights.

Normalized online prediction-error learning.

## Measurements

Stable prediction accuracy.

Noisy prediction accuracy.

Prediction error.

Early adaptation after environmental change.

Late adaptation after environmental change.

Paired architecture differences.

Sensory encoding accuracy.

Associative memory writes.

Component execution time.

## Acceptance Targets

Transition prediction of at least 95%.

Delayed and nonlinear prediction of at least 85%.

Mean noisy prediction of at least 75%.

Late adaptive recovery of at least 80%.

Architecture advantages must reach at least three percentage points and occur in at least four of five independent seeds.

## Limitations

TRINITY uses parallel feature fusion rather than reciprocal interconnection between neural populations.

The associative branch is a controlled Storkey-memory reimplementation, not a complete reproduction of MEMORIA-0003B.

Native neural observation durations are inherited from previous implementations and may differ from CHRONOS.

Prediction is evaluated through chronological replay of causal neural-state snapshots.

The predictor receives explicit outcome labels as learning feedback.

The prediction query times are defined by the experimental protocol.

The memory system is familiarized with the sensory vocabulary before prediction training.

The explicit-history controls receive privileged access to known sensory prototypes and context boundaries.

The combined architecture has a larger total neural and synaptic resource budget, despite its matched primary readout dimension.

No autonomous world model, consciousness, dreaming or scientific novelty has been established.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.

## Experimental Results

PREDICTION-0001 completed successfully.

216,000 prediction records, 2,880 seed-level summary groups and 576 aggregate groups were generated.

Prediction correctness, record uniqueness, seed-level metrics and aggregate means and standard deviations were independently verified.

Execution time: 247.3966 seconds.

## Clean Prediction

TRINITY achieved 100% transition, delayed and nonlinear prediction accuracy across all five seeds.

CHRONOS achieved 100% transition, 100% delayed and 27.6% nonlinear prediction accuracy.

EQUINOX achieved 100% transition, 94.4% delayed and 100% nonlinear prediction accuracy.

RATE-S63 achieved 100% transition, 24.5333% delayed and 25.0667% nonlinear prediction accuracy.

The CHRONOS–EQUINOX combination matched TRINITY's perfect clean prediction performance.

Complementary temporal and nonlinear representational capabilities were supported.

The necessity of the third associative-memory branch was not established.

## Noise Robustness

With 15% sensory bit corruption, TRINITY achieved:

- Transition: 99.8667%.
- Delayed: 51.6%.
- Nonlinear: 36.6667%.
- Average: 62.7111%.

The 75% mean robustness criterion failed.

HISTORY-NL achieved 100% across all three noisy tasks using privileged prototype access.

Associative retrieval improved TRINITY's mean noisy prediction accuracy by only 0.6222 percentage points relative to its memory-disabled counterpart.

## Environmental Adaptation

Following the rule change, late adaptive prediction accuracy was:

- Transition: 100%.
- Delayed: 9.6%.
- Nonlinear: 5.6%.

Mean late adaptive recovery was 38.4%.

The normalized online prediction update failed to achieve satisfactory adaptation in the delayed and nonlinear environments within the tested interval.

## Computational Measurements

Mean processing times per sensory observation:

- CHRONOS: 0.2614 ms.
- EQUINOX: 2.1708 ms.
- RATE encoding: 0.0810 ms.
- RATE associative retrieval: 0.0286 ms.

Native observation durations and numerical integration procedures differ.

## Limitations

Parallel feature fusion does not establish reciprocal neural cooperation.

RATE-S retrieval does not correct the sensory inputs entering CHRONOS and EQUINOX.

Prediction training uses externally supervised ridge regression.

Prediction intervals and outcome labels are externally defined.

The fast neural backbones remain frozen.

The sensory vocabulary contains only four familiar patterns.

The results establish constrained predictive processing, not autonomous general intelligence.

## Research Decision

Retain TRINITY v0.1 as the initial predictive reference.

Retain all individual and paired architecture controls.

Proceed to PREDICTION-0002, investigating confidence-gated associative perception and improved online predictive adaptation.

Do not claim superiority of the complete three-component architecture until its additional components demonstrate measurable functional benefits.