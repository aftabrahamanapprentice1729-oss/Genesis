# INSTINCT-0001 — The First Internal Regulatory System

## Driving Question

Can an artificial organism regulate its own behavioural mechanisms through persistent internal physiological signals?

## Motivation

EDEN established supported developmental learning, independent adult survival and useful retention of acquired behavioural knowledge.

EDEN-0005C demonstrated that action-selection dynamics substantially influence the expression of learned knowledge.

INSTINCT investigates whether these dynamics can be regulated by internal physiological conditions.

## Hypotheses

H1: Hunger-dependent increases in exploration improve survival under resource stress.

H2: Closed-loop physiological regulation provides benefits beyond externally varying temperature.

H3: The direction of regulatory coupling influences behavioural adaptation.

## Internal Dynamics

A bounded hunger variable tracks physiological energy deficit through first-order exponential relaxation.

Time constant: 10 environmental steps.

Temperature range: 0.05–0.15.

Reference temperature: 0.10.

## Experimental Design

Six conditions: fixed temperature, hunger regulation, reverse regulation, yoked temperature control, untrained control and greedy viability reference.

Five brain seeds and ten environment seeds.

600 protected juvenile steps and 300 independent adult steps.

Normal food energy: 18.

Resource-stress food energy: 12.

Learned adult conditions share matched juvenile states.

## Preserved Mechanisms

Continuous recurrent LIF activity, hybrid sensory representation, clipped-energy feedback and Expected SARSA.

Learning rate and neural architecture remain unchanged.

The Expected SARSA target uses the successor state's regulated action-selection temperature.

## Validation

Hunger dynamics, physiological bounds, softmax normalization, metabolic stress, reward scaling, fixed-temperature regression, independent experimental copies and frozen controls.

## Acceptance Criteria

Environmental viability and reference learning must be reproduced.

Hunger regulation should improve stress lifetime by at least 10%, survival by at least 10 percentage points and show a positive lifetime advantage across at least four brain initialization seeds.

Closed-loop regulation should outperform the yoked control.

## Limitations

The regulatory law is explicitly designed rather than learned or evolved.

Hunger is a computational physiological variable, not evidence of subjective experience.

The yoked control is not perfectly temperature-distribution matched because donor and recipient lifetimes may differ.

The regulatory state is not explicitly added to the learned value representation.

Resource stress consists of a single experimentally defined change in food energy.

## Results

Pending execution.

## Next Architectural Milestone

GEN-FRACTAL-0001 — Recursive Multiscale Neural Organization.

Further neuromodulatory development will depend on the results of INSTINCT-0001.

## Experimental Results

All mathematical, physiological, regulatory and EDEN regression tests passed.

600 adult evaluation records were generated across 12 experimental groups.

Normal environment survival:

- Fixed: 76%.
- Hunger-regulated: 88%.
- Reverse-regulated: 80%.
- Yoked: 88%.

Resource stress survival:

- Fixed: 74%.
- Hunger-regulated: 76%.
- Reverse-regulated: 80%.
- Yoked: 66%.

Hunger-regulated ADAM achieved the longest mean lifetime among learned architectures in both environments.

## Interpretation

Persistent physiological regulation successfully influenced action-selection dynamics.

Under resource stress, hunger regulation improved resource acquisition and achieved a modest advantage over fixed temperature.

Closed-loop hunger regulation outperformed the yoked control under stress, providing preliminary evidence of useful physiological coupling.

## Limitations

The primary stress-performance acceptance criteria were not met.

Differences in average temperature confound the interpretation of regulatory benefits.

Additional matched fixed-temperature controls would be required to distinguish temperature-level effects from closed-loop feedback effects.

The regulatory mechanism was designed rather than acquired through development or evolution.

## Status

Internal regulatory mechanism: VALIDATED.

Robust performance superiority: NOT ESTABLISHED.

HungerSignal retained as an optional experimental mechanism.

Fixed-temperature ADAM retained as the reference architecture.

## Computational Performance

Wall-clock execution time: 140.350 seconds.

## Next Experiment

GEN-FRACTAL-0001 — Recursive Multiscale Neural Organization.