# EDEN-0004 — Learning Foundation Recovery

## Motivation

Previous EDEN experiments demonstrated persistent neural activity, physiological simulation and synaptic adaptation, but failed to establish reliable navigation or survival learning.

Further cognitive and evolutionary development is postponed until fundamental learning deficiencies are investigated.

## Objective

Determine whether predictive temporal-difference learning and information-preserving sensory representations can restore reliable navigation in the original EDEN environment.

## Hypotheses

H1: Conventional tabular Q-learning reproduces its previous navigation advantage.

H2: Expected SARSA provides effective predictive action learning.

H3: Direct sensory pathways reduce the information bottleneck associated with frozen recurrent representations.

H4: Continuous recurrent LIF features may provide additional useful decision information.

## Experimental Design

Eight conditions comprising random, greedy, tabular Q-learning, tabular Expected SARSA, direct sensory, recurrent, hybrid and exact-observation hybrid architectures.

Three initialization seeds.

900 training episodes per learned configuration.

Frozen evaluations at 0, 300 and 900 episodes.

Independent final evaluation using fresh environment seeds.

Post-training recurrent-feature ablation for both hybrid architectures.

## Parameters

Learning rate: 0.1.

Discount factor: 0.95.

Exploration: 0.85 decreasing to 0.05 over the first 300 episodes, then fixed at 0.05.

Original EDEN-0001 environment and reward function retained.

## Acceptance Criteria

All implementation assertions must pass.

Tabular Q-learning must achieve at least 65% legacy evaluation success after 300 training episodes.

At least one hybrid architecture should achieve at least 65% mean fresh success, with a minimum of 50% per seed, exceed random movement by at least 20 percentage points and remain within 15 percentage points of tabular Expected SARSA.

## Limitations

Conventional numerical action selection, frozen recurrent connectivity, partially observable environment, externally shaped rewards, approximate linear value functions and limited initialization seeds.

Representation probes measure controlled responses and do not fully characterize continuous neural representations.

Recurrent-feature ablation changes the trained model's input distribution and does not independently establish the general superiority of recurrence.

## Results

Pending execution.

## Advancement Criterion

Establish reliable navigation before transferring successful learning mechanisms into persistent physiological environments.

## Experimental Results — Completed

All mathematical validation checks passed.

Final fresh evaluation success across three initialization seeds:

- Random: 21.67%
- Greedy: 90.00%
- Tabular Q-learning: 83.89%
- Tabular Expected SARSA: 85.56%
- Direct adaptive: 78.33%
- Recurrent ADAM: 83.89%
- Hybrid ADAM: 87.78%
- Hybrid Exact: 87.22%

Hybrid ADAM achieved 158 successful trials out of 180, with zero wall collisions and a mean reward of 1.44.

## Recurrent Contribution

Hybrid ADAM without recurrent features achieved 86.11% success, compared with 87.78% for the complete architecture.

The recurrent-only architecture achieved 83.89% success, demonstrating that LIF-derived representations support effective navigation learning.

The advantage of recurrent processing itself remains insufficiently established.

## Representation Diagnostics

Isolated sensory probes revealed substantial neural silence, particularly for initialization seed 42. Further investigation is required to characterize sensory encoding during continuous environmental interaction.

## Acceptance Criteria

All predetermined engineering acceptance criteria passed.

## Computational Performance

Elapsed wall-clock time: 63.397 seconds.

16,200 training episodes and 5,400 evaluation records.

## Conclusion

Reliable navigation learning was established using predictive temporal-difference learning and information-preserving neural representations.

Hybrid ADAM is selected as the provisional reference architecture for subsequent experiments.

## Limitations

Limited initialization seeds, shaped environmental rewards, frozen recurrent connectivity, conventional numerical action selection and differing training budgets relative to previous experiments.

The results do not establish general intelligence, biological learning equivalence or statistical superiority over conventional reinforcement learning.

## Status

Navigation recovery: PASSED.

Next experiment: EDEN-0005 — Lifetime Learning and Survival Validation.