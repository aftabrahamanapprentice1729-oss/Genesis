# MEMORIA-0003B — RECURRENCE

## Driving Question

Can temporary, decaying memory traces distinguish recurring experiences from persistent but nonrecurring experiences and thereby improve selective associative consolidation?

## Previous Evidence

MEMORIA-0003 demonstrated successful internally regulated selective memory acquisition in persistent environments.

However, performance deteriorated when recurring and nonrecurring experiences shared the same duration distribution.

The existing novelty-stability gate could not distinguish persistence within an encounter from recurrence across separate encounters.

## Hypotheses

H1: Recurrence-dependent consolidation suppresses transient memory writes.

H2: Temporary memory capacity influences acquisition coverage and associative recall.

H3: Decaying recurrence evidence provides useful temporal regulation.

H4: Recurrence-dependent consolidation improves memory identity and reduces interference.

H5: Associative consolidation provides useful retrieval capabilities beyond bounded temporary template storage.

## Experimental Design

64 neural units.

Five fresh independent experimental seeds.

Three neural configurations: EQUINOX-S63, EQUINOX-S32 and RATE-S63.

Random and correlated experiences.

Persistent and overlapping duration distributions.

Nine learning policies.

Temporary trace capacities of 16, 32 and 64.

Continuous neural dynamics without intermediate resets.

Two environmental phases.

Independent retrieval probes with 50% and 75% sensory erasure.

## Mathematical Mechanisms

Causal episode boundary detection through Hamming distance.

Bounded temporary storage of bipolar neural representations.

Exponential decay of recurrence evidence.

Recurrence time constant of 128 observation intervals.

Consolidation threshold of 1.25.

Lowest-evidence trace eviction with age-based tie breaking.

Bounded Storkey-style associative consolidation.

## Controls

Original selective learning.

Recurrence without decay.

Novelty-based acquisition at detected episode boundaries.

Phase-wise budget-matched random consolidation.

Externally informed oracle.

Frozen associative weights.

Simple rate-neuron backbone.

Direct cache-only template retrieval.

## Measurements

Missing-bit reconstruction.

Correct memory identity.

Cue-free retention.

Early-memory retention.

Recurring-experience coverage.

Transient and redundant synaptic updates.

Trace occupancy and eviction.

Ambiguous representation matching.

Maximum associative weight and clipping frequency.

Temporary cache array storage.

## Primary Configuration

Recurrence-32 is the predetermined primary mechanism.

Other capacities are exploratory comparisons.

## Acceptance Criteria

At least 80% missing-bit recall.

At least 75% correct memory identity.

At least 75% cue-free retention.

At least 87.5% recurring-experience coverage.

No more than 10% of consolidation writes assigned to transient experiences.

At least 15 percentage points improvement over frozen memory.

For overlapping environments:

At least five percentage points improvement over original selective recall.

At least 35% reduction in associative updates.

At least five percentage points identity improvement over matched random consolidation.

For persistent environments:

Preserve original selective recall and identity within five percentage points.

## Limitations

Temporary traces are explicit bounded arrays rather than emergent neural assemblies.

Episode detection and representation matching remain manually designed.

Recurrence is not equivalent to behavioural importance.

Rare but significant experiences may be missed.

The final pending episode is not artificially flushed.

Associative retrieval uses fresh neural states and frozen learned weights.

The cache-only comparator receives exact visible sensory bits and does not implement neural dynamics.

Fast recurrent connections remain frozen.

No autonomous dreaming, semantic understanding, consciousness or scientific novelty has been established.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.