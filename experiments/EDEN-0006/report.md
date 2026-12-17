# EDEN-0006 — AWAKENING

## Objective

Determine whether previously developed temporal, nonlinear, associative and predictive mechanisms provide functional benefits to an artificial organism interacting with its environment.

## Hypotheses

H1: TRINITY neural representations improve survival relative to direct sensory value learning.

H2: Action-conditioned predictions improve decisions by estimating the consequences of candidate actions.

H3: Acquired associative memories provide additional behavioural benefits.

## Architecture

- CHRONOS-128: temporal neural representation.
- EQUINOX: nonlinear neural representation.
- RATE-S63: associative representation and selective consolidation.
- Compact quadratic feature integration.
- Expected SARSA action-value learning.
- Action-conditioned recursive least-squares world model.

## Experimental Controls

- RANDOM.
- DIRECT_SARSA.
- TRINITY_VALUE.
- TRINITY_PREDICT.
- TRINITY_FULL.

All configurations receive matched environment seeds.

Training and evaluation environments are separate. Learned weights remain frozen during evaluation.

## Measurements

- Survival duration.
- Survival probability.
- Mean and final energy.
- Positive energy acquisition events.
- Cumulative normalized energy reward.
- Sensory prediction error.
- Reward prediction error.
- Associative consolidation and retrieval activity.
- Paired performance differences.
- Computational runtime.

## Computational Efficiency

Pilot, standard and extended execution modes.

Shared neural feature calibration.

Compact predictive representations.

Checkpoint-based runtime budgets.

Incremental result storage.

## Limitations

The direct SARSA controller is a new baseline, not an exact reconstruction of the original trained ADAM v0.6.

The sensory-to-neural encoding is externally designed.

The quadratic feature map uses an engineered PCA and projection stage.

The organism's world model predicts one-step consequences rather than simulating long-term hypothetical futures.

Only the predicted immediate reward directly influences action selection. Predicted next sensory states are recorded for evaluation.

Positive energy acquisition events are an indirect food-acquisition measure and may undercount consumption near maximum energy.

Associative memory has a fixed storage capacity.

Evaluation measures retained learning in unseen environments rather than continuing adult-life adaptation.

Reinitializing the environment and transient neural activity between lifetimes is an experimental procedure, not biological reproduction.

No consciousness, autonomous reasoning or evolutionary superiority is established.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.