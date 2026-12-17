# DREAM-0002 — ECHO

**Architecture:** AEON  
**Previous experiment:** REVERIE  
**Status:** Pending standard

## Background

REVERIE failed to demonstrate spontaneous memory reactivation. Explicit associative dynamics demonstrated memory reconstruction but limited random-state recovery in AEON.

## Objective

Determine whether offline experience replay improves subsequent organism performance without additional physical interaction during the replay phase.

## Hypotheses

H1: Offline replay improves frozen adult survival relative to no replay.

H2: Chronological replay provides a measurable advantage over shuffled replay.

H3: Associative memory-guided replay outperforms uniform experience sampling.

H4: Offline replay reduces prediction error on matched evaluation transitions.

## Experimental Conditions

- NO_REPLAY
- ORDERED
- SHUFFLED
- UNIFORM
- ASSOCIATIVE
- EXTRA_REAL

All conditions originate from identical juvenile checkpoints.

All learning conditions receive matched additional update budgets.

## Method

Record actual AEON world-model features, actions, rewards and environmental consequences during juvenile development.

Use archived transitions for offline Expected SARSA-style value updates and the existing RLS world-model updates.

Associative replay generates retrieval queries using the learned associative matrix and selects archived transitions through projected RATE-feature similarity.

No fabricated environmental consequences are introduced.

Evaluate frozen and adaptive adulthood from matched physical checkpoints.

Evaluate prediction errors on a shared reference trajectory not used for replay.

## Acceptance Criteria

- At least 10 additional mean frozen adult lifespan steps relative to no replay.
- Positive lifespan differences in at least four of five seeds.
- No reduction in frozen survival rate.
- Lower matched prediction error.
- Associative replay must outperform uniform replay to establish a selection advantage.
- No physical or backbone-state changes during offline replay.

## Limitations

Replay is externally initiated.

Archived feature states are reused rather than regenerating full continuous neural trajectories.

Associative retrieval selects real archived experiences rather than creating imaginary experiences.

The extra-real condition receives additional environmental information and serves as a privileged data comparison.

The shared prediction evaluation trajectory represents reference-policy states, not every possible environmental state.

Five brain/world pairs provide limited statistical evidence.

## Results

Pending.

## Verdict

Pending pilot validation.