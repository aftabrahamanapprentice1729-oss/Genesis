# EDEN-0005 — Learning to Live

## Objective

Investigate whether the predictive learning mechanism validated in EDEN-0004 supports autonomous knowledge acquisition, retention and adaptation within individual physiological lifetimes.

## Architecture

ADAM v0.5 retains the continuous recurrent LIF core, external sensory pathway and Expected SARSA learning mechanism.

Three physiological features are added to the action readout.

Hybrid architecture: 36 features and 144 adaptive action weights.

## Experiment A — Lifetime Acquisition

Compare newborn learning agents, frozen controls, previously experienced agents, random movement and greedy environmental viability controls.

Five brain seeds and twenty environment seeds.

## Experiment B — Knowledge Retention

Evaluate acquired newborn hybrid weights in fresh environments with plasticity disabled.

All individuals are included, regardless of lifetime length or survival outcome.

## Experiment C — Midlife Adaptation

Reduce food energy from 18 to 15 at age 150.

Compare experienced individuals whose trajectories are identical before the environmental change. Enable learning in only one condition after the change.

## Physiological Parameters

Initial energy: 60.

Maximum energy: 100.

Metabolic cost: 1 per step.

Collision cost: 0.2 additional energy.

Maximum observation period: 300 steps.

Exploration probability: 0.20.

## Learning

Expected SARSA with a fixed energy-derived reward scale.

Starvation is a terminal transition. Survival to the experimental limit is treated as time truncation.

## Acceptance Criteria

- Navigation verification: mean success at least 65%, every seed at least 50%.
- Greedy environmental survival at least 70%.
- Newborn hybrid restricted mean lifetime at least 10% above random.
- Newborn survival advantage at least 10 percentage points.
- Positive lifetime advantage across at least four brain seeds.
- Frozen retention lifetime improvement at least 10%.
- Positive midlife learning advantage without a material trade-off between survival and observed lifetime.

## Limitations

Frozen recurrent connectivity, conventional numerical motor readout, externally defined metabolism, simplified internal perception and limited environmental complexity.

The experiment does not establish indefinite survival, consciousness or general intelligence.

Transferred navigation knowledge is distinct from knowledge acquired during life.

The midlife comparison does not isolate change-specific adaptation from general benefits of enabling learning.

## Results

Pending execution.

## Next Milestone

INSTINCT — Adaptive regulation of internal needs and behavioural priorities, subject to experimental findings.

## Experimental Results

All implementation and metabolic validation checks passed. Navigation knowledge was verified across five seeds with a mean success rate of 88%.

A total of 1,400 physiological lifetimes were simulated.

Experienced adaptive ADAM achieved a mean lifetime of 234.82 steps and 55% survival, compared with 147.43 steps and 4% survival for experienced frozen ADAM.

Newborn hybrid ADAM achieved a mean lifetime of 152.80 steps and 15% survival, underperforming random movement across all five initialization seeds.

Frozen retention evaluation revealed a reduction in mean lifetime from 193.84 to 137.47 steps after newborn lifetime learning.

Midlife adaptation demonstrated a small positive effect, but only 19 matched pairs reached the environmental shift.

## Conclusion

Useful lifetime adaptation was established for individuals possessing prior navigation knowledge.

Reliable acquisition of survival behaviour from an untrained initial state was not established.

## Candidate Explanations

Insufficient developmental experience, changed sensory semantics, weak physiological credit assignment, reward clipping, limited exploration context and inadequate initial neural representations.

## Status

Environmental viability: PASSED.

Experienced lifetime adaptation: PASSED within the tested conditions.

Autonomous newborn learning: FAILED.

Knowledge retention: FAILED.

Midlife environmental adaptation: INCONCLUSIVE.

## Next Experiment

EDEN-0005B — Developmental Learning.

Investigate physiological reward design and developmental opportunity using controlled comparisons while preserving the validated predictive learning architecture.

Total wall-clock execution time: 87.263 seconds.