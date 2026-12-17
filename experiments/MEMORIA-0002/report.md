# MEMORIA-0002 — Memory Efficiency and Interference

## Driving Question

Can experience-dependent associative memory become more connection-efficient, resistant to interference and suitable for continuous neural experience?

## Previous Reference

MEMORIA-0001 demonstrated 99.33594% missing-bit reconstruction accuracy using dense EQUINOX at eight stored experiences.

Sparse EQUINOX achieved 77.07031% under the same memory load.

## Hypotheses

H1: Intermediate connectivity can approach dense associative recall while substantially reducing associative connection requirements.

H2: Incremental Storkey-style plasticity reduces memory interference relative to conventional Hebbian learning.

H3: Correlated experiences are more difficult to distinguish than independent random experiences.

H4: Continuous sensory encoding preserves useful associative learning without resetting neural activity between experiences.

H5: Nonlinear oscillatory dynamics contribute measurable associative retrieval advantages beyond simple rate-based and linear neural controls.

## Experimental Design

64 neural units.

Five fresh experimental seeds.

Associative degrees: 8, 16, 32 and 63.

Memory loads: 1, 4, 8, 16, 24 and 32 experiences.

Sensory erasure: 50% and 75%.

Random and correlated memory distributions.

Hebbian and Storkey-style plasticity.

Learned, untrained and unrelated-memory controls.

Continuous encoding compared against independently reset encoding.

Matched local feedback/readout noise with normalized standard deviation 0.10.

## Mechanistic Controls

EQUINOX.

Uncoupled EQUINOX.

Coupled linear oscillators.

Uncoupled linear oscillators.

First-order rate neurons.

## Measurements

Missing-bit and full-pattern reconstruction.

Exact reconstruction.

Cue-free retention.

First-memory retention.

Memory identity and identity margin.

Familiarity discrimination AUROC.

Associative weight magnitude.

Paired differences across experimental seeds.

## Acceptance Criteria

At least 80% missing-bit reconstruction.

At least 15 percentage points improvement over both untrained and unrelated-memory controls.

Positive improvement in at least four of five seeds.

Recall within five percentage points of the dense Hebbian reference.

At least 75% full-pattern retention after cue-specific input removal.

At least 75% correct memory identity.

## Limitations

The fast recurrent neural backbone remains frozen.

Continuous encoding preserves electrical activity between experiences, but associative feedback does not participate during the encoding stream.

Learning windows remain externally designated.

The Storkey rule is adapted to directed sparse connectivity, where standard symmetric Hopfield convergence guarantees do not necessarily apply.

The memory matrices use signed effective connections.

Sparse masks reduce permitted connections, but the present implementation still allocates dense arrays.

The noise probe affects measured local activity rather than intrinsic neural dynamics.

One partial cue per pattern and erasure level is used in each seed.

No claim of scientific novelty, autonomous consolidation or consciousness is established.

## Literature

Storkey, A. (1997). Increasing the Capacity of the Hopfield Network Without Sacrificing Functionality.

Storkey, A. and Valabregue, R. (1999). The Basins of Attraction of a New Hopfield Learning Rule.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.

## Experimental Results

MEMORIA-0002 completed successfully.

132,960 trial records, 1,152 aggregate groups, 5,760 seed-level groups and 6,960 paired comparisons were generated.

All five individual seed files matched the complete evaluation dataset. No duplicate trial records were found. Aggregate recall, identity, familiarity AUROC and paired differences were independently recalculated and verified.

Execution time: 259.2047 seconds.

## Primary Findings

Dense EQUINOX with Storkey learning achieved random-memory recall accuracies of 100%, 99.8828%, 96.6146% and 88.5938% at loads of 8, 16, 24 and 32 experiences respectively.

At 24 random experiences, Storkey improved recall by 9.53125 percentage points relative to dense Hebbian learning.

Degree-32 Storkey achieved 99.0625% random-memory recall and 97.5781% correlated-memory recall at eight stored experiences, reducing the permitted associative connection budget by 49.2063%.

Four of 48 reduced-connectivity configurations passed all acceptance criteria. All successful configurations used degree 32 and eight stored experiences.

## Memory Identity

Dense Hebbian learning achieved 85.7422% bit reconstruction at 32 correlated memories but only 6.875% correct memory identity.

Prototype convergence is a plausible explanation, because the correlated memories share 56 of their 64 bits with their respective prototypes. Direct prototype-convergence measurement remains necessary.

Dense Storkey improved correct correlated-memory identity from 10% to 70% at 24 experiences.

## Weight Stability

Sparse Storkey-style plasticity exhibited substantial weight growth and declining reconstruction performance at higher memory loads.

At degree 8 and 32 random memories, the mean maximum absolute weight reached approximately 29.6276, with a worst observed value of approximately 31.6849.

Feedback saturation is a possible contributing mechanism requiring further investigation.

## Mechanistic Controls

Simple rate neurons achieved 97.5781% random-memory recall and 88.4896% correlated-memory recall at 24 experiences using dense Storkey learning.

Corresponding EQUINOX results were 96.6146% and 87.1615%.

Nonlinear oscillatory dynamics were therefore not necessary for strong associative recall under the tested conditions.

EQUINOX remains the temporal-processing candidate based on earlier COMPLEXUS results.

## Continuous Encoding and Robustness

Continuous sensory encoding achieved approximately 99.94% accuracy in EQUINOX.

Continuous and independently reset encoding produced comparable associative recall.

The tested local feedback noise caused only minor performance changes.

## Limitations

Continuous encoding is not equivalent to autonomous continual learning.

Learning windows remain externally designated.

Associative feedback remains separate from the frozen fast neural backbone.

The sparse implementation still uses dense matrix allocation.

Correlated-cue ambiguity has not been quantified against an ideal observer.

The experiment does not establish semantic memory, episodic memory, dreaming, consciousness or scientific novelty.

## Research Decision

Retain dense Storkey as the high-capacity associative memory reference.

Retain degree-32 Storkey as a connection-efficient candidate at eight stored experiences.

Reject unregulated degree-8 Storkey for high memory loads.

Retain simple rate neurons as an essential mechanistic control and possible future specialized memory substrate.

Proceed to MEMORIA-0003: internally regulated, selective memory acquisition.