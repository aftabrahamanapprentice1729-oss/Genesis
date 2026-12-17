# MEMORIA-0003 — Internally Regulated Memory Acquisition

## Architecture Naming

EQUINOX-S denotes the EQUINOX oscillator backbone combined with Storkey-style associative plasticity.

EQUINOX-S63 uses 63 permitted associative connections per neuron.

EQUINOX-S32 uses 32 permitted associative connections per neuron.

RATE-S63 is the rate-neuron mechanistic comparison with dense Storkey associative memory.

## Driving Question

Can a continuously active neural system selectively acquire memories using internal familiarity and temporal stability signals rather than externally designated learning windows?

## Hypotheses

H1: Associative field alignment provides a useful internal familiarity signal.

H2: Temporal stability can reduce unnecessary learning from transient sensory input.

H3: Combining novelty and stability can reduce redundant synaptic updates while preserving recall.

H4: Previously learned associative feedback influences subsequent sensory representations.

H5: Selective acquisition reduces interference and preserves earlier experiences.

H6: EQUINOX-S may offer advantages over RATE-S during continuous closed-loop experience acquisition.

## Experimental Design

64 neural units.

Five independent experimental seeds.

Three neural configurations.

Six learning policies.

Random and correlated sensory experiences.

Persistent and duration-overlapping stream regimes.

Two successive environmental phases.

Sixteen recurring patterns, each encountered three times.

Forty-eight nonrecurring transient patterns.

Sixteen unseen patterns for familiarity evaluation.

Continuous neural states without intermediate resets.

Associative feedback active during experience acquisition.

Independent retrieval probes at both environmental checkpoints.

## Mathematical Mechanisms

Cosine alignment between current bipolar neural activity and its existing associative field.

Novelty defined as one minus associative alignment.

Temporal stability measured through consecutive-state Hamming distance.

A single-opportunity latch prevents repeated updates within a detected stable episode.

Bounded Storkey-style associative weight updates.

## Controls

Stability-only learning.

Always-learning.

Phase-wise update-budget-matched yoked random learning.

Externally informed oracle.

Frozen associative weights.

Simple rate-neuron backbone.

## Measurements

Missing-bit recall.

Full-pattern reconstruction.

Exact reconstruction.

Cue-free retention.

Correct memory identity.

First-phase memory retention.

Learning update frequency.

Recurring and transient memory updates.

Recurring-pattern acquisition coverage.

Familiarity discrimination.

Privileged prototype reconstruction baseline.

Visible-cue ambiguity.

Weight magnitudes and clipping frequency.

Continuous encoding accuracy.

## Acceptance Criteria

At least 80% missing-bit recall.

At least 75% correct memory identity.

At least 75% cue-free retention.

At least 15 percentage points improvement over frozen memory.

At least 35% fewer updates than stability-only learning.

No more than five percentage points recall reduction compared with stability-only learning.

At least five percentage points identity improvement over budget-matched random learning.

Paired consistency across at least four of five seeds where specified.

## Limitations

Observation intervals remain externally defined.

Novelty and stability thresholds are manually initialized.

The sensory encoding calibration remains external.

Fast recurrent weights remain frozen.

Associative weights are locally bounded, modifying the unbounded Storkey rule.

The oracle receives privileged experience identities and recurrence information.

The yoked condition matches the selective learner's update budget and eligible time indices, rather than independently detecting identical neural states.

The ability to identify novel experiences does not establish understanding, consciousness or human-like episodic memory.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.

## Experimental Results

MEMORIA-0003 completed successfully.

103,680 recall records, 68,364 stream observations, 288 aggregate groups, 1,440 seed-level groups and 300 paired comparisons were analyzed.

Raw recall and stream summaries, familiarity AUROC values, paired differences and all ten individual seed files were independently verified. No duplicate trial or stream records were detected.

Execution time: 237.2179 seconds.

## Primary Findings

EQUINOX-S63 achieved:

| Environment | Recall | Identity | Cue-free retention |
|---|---:|---:|---:|
| Random persistent | 99.6484% | 100% | 99.3066% |
| Correlated persistent | 93.3789% | 83.75% | 90.0879% |
| Random overlap | 72.3047% | 65.625% | 75.1855% |
| Correlated overlap | 67.9297% | 45.625% | 67.5098% |

Five of twelve architecture-environment configurations passed every predetermined criterion.

## Selective Plasticity

In persistent environments, EQUINOX-S63 learned all sixteen recurring experiences exactly once, without learning transient experiences, across all five seeds and both memory distributions.

The learned pattern-identity sequence matched the oracle in every persistent trial.

The selective mechanism reduced learning updates by approximately 66.53% relative to stability-only learning.

## Failure Analysis

In overlapping environments, all 152 transient episodes lasting two or three observation intervals were learned across the five seeds, in each memory distribution.

None of the 88 single-interval transient episodes were learned.

The current mechanism distinguishes temporal persistence but does not reliably distinguish persistent nonrecurring experiences from recurring experiences.

## Excessive Plasticity

Always-learning caused extensive weight saturation and poor associative recall despite bounded synaptic weights.

In the random persistent EQUINOX-S63 condition, always-learning produced 221,880 weight-clipping events across five seeds. Selective learning produced none.

## Memory Retention

Random persistent first-phase recall decreased from 99.8438% to 99.4922% following the second phase.

Correlated persistent first-phase recall decreased from 99.8047% to 89.5313%.

Interference remains relevant for overlapping representations.

## Mechanistic Comparison

EQUINOX-S63 and RATE-S63 produced identical selective learning-update schedules across every tested observation interval.

RATE-S63 achieved comparable or slightly better associative recall in most conditions.

The results do not establish a unique advantage of oscillatory dynamics for the current memory-acquisition task.

## Limitations

The learning gate, thresholds, calibration and observation intervals remain externally designed.

The favourable persistent environment provides a duration-based distinction between recurring and transient experiences.

The fast neural backbone remains frozen.

Recall probes use fresh electrical states and frozen associative weights.

The experiment demonstrates internally regulated associative learning under constrained conditions, not unrestricted autonomous cognition.

## Research Decision

Retain EQUINOX-S63 and RATE-S63 as reference architectures.

Retain selective novelty-stability gating for environments where its assumptions hold.

Proceed to MEMORIA-0003B, investigating bounded temporary memory traces and recurrence-dependent consolidation before advancing to PREDICTION.