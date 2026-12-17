# MEMORIA-0001 — Experience-Dependent Associative Memory

## Driving Question

Can the neural architectures developed during GENESIS acquire lasting experience-dependent representations that survive a complete reset of electrical activity and enable reconstruction from incomplete sensory information?

## Architectural Candidates

NEXUS: Recurrent spiking LIF network.

EQUINOX: Recurrent nonlinear oscillator network with growth parameter −0.0085.

PHASE_active: Autonomous uncoupled oscillator backbone with an additional learned associative feedback pathway.

HOPFIELD: Ideal mathematical associative-memory reference.

## Hypotheses

H1: Local activity-dependent Hebbian plasticity enables lasting associative recall.

H2: Learned associative connections provide experience-specific reconstruction beyond untrained and unrelated-memory controls.

H3: Different neural dynamical models exhibit different recall capacities and resistance to memory interference.

H4: Learned recurrent feedback can sustain reconstructed representations after cue-specific stimulation is removed.

## Experimental Design

64 neural units.

Five independent experimental seeds.

Memory loads of one, four and eight experiences.

50% and 75% sensory erasure.

Sparse associative connectivity: 512 permitted connections.

Dense associative connectivity: 4,032 permitted connections.

Five reconstruction cycles and three cue-free retention cycles.

Independent local sensory calibration.

Complete neural-state reset before retrieval.

## Controls

Untrained associative pathways.

Associative pathways trained on unrelated experiences.

Ideal Hopfield associative recall.

Independent sensory calibration validation.

Multiple integration steps for EQUINOX.

## Measurements

Hidden-bit reconstruction accuracy.

Full-pattern and exact reconstruction.

Cue-free retention.

First-memory retention after additional learning.

Familiarity discrimination AUROC.

Learned connection matrices.

Paired improvements across independent seeds.

## Limitations

The fast neural backbone remains frozen.

Associative pathways use signed effective weights and do not yet obey strict Dale-type constraints.

Learning is based on independently encoded sensory experiences and fixed local activity calibration.

Feedback operates on 100 ms activity windows rather than continuous synaptic transmission.

The dense associative condition increases the total connection budget.

The cue-free condition retains a nonspecific tonic current.

Familiarity scores are external measurements, not autonomous subjective recognition.

Associative recall does not establish episodic memory, dreaming or consciousness.

## Acceptance Criteria

At least 80% missing-bit reconstruction with 50% sensory erasure.

At least 15 percentage points of improvement over both untrained and unrelated-memory controls.

Positive improvements across at least four of five experimental seeds.

At least 75% full-pattern reconstruction after cue-specific stimulation is removed, evaluated separately.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.

## Experimental Results

MEMORIA-0001 completed successfully.

14,060 recall trial records, 114 aggregate result groups and 90 paired comparison records were analyzed across five experimental seeds.

All aggregate accuracy, familiarity AUROC and paired comparison calculations were independently verified against the raw CSV records. No duplicate trial records were found.

## Primary Findings

EQUINOX with dense associative connectivity achieved:

- 100% missing-bit recall for one stored experience.
- 99.84375% recall for four stored experiences.
- 99.33594% recall for eight stored experiences.
- 98.10547% full-pattern retention after cue-specific input removal at eight memories.
- 92.76042% missing-bit recall at eight memories with 75% sensory erasure.

At eight memories with 50% sensory erasure, 82.5% of trials achieved exact full-pattern reconstruction.

## Learning Specificity

Dense EQUINOX outperformed the untrained control by 49.21875 percentage points and the unrelated-memory control by 47.96875 percentage points at eight memories.

Both improvements were positive across all five experimental seeds.

This supports experience-specific storage in the learned associative connections.

## Sensory Encoding

EQUINOX and PHASE_active achieved 100% sensory encoding accuracy and independent calibration validation accuracy.

NEXUS achieved approximately 76.17% encoding accuracy and 76.27% calibration validation accuracy.

Differences in encoding quality may partially explain the observed recall differences.

## Memory Interference

Dense EQUINOX retained 99.6875% first-memory reconstruction accuracy after learning eight experiences.

Sparse EQUINOX achieved 73.4375% first-memory accuracy under the same load.

Dense connectivity substantially reduced interference under the tested conditions but required 7.875 times as many associative weight slots.

## Familiarity

Dense EQUINOX achieved a familiarity AUROC of 1.0 at all tested memory loads with 50% sensory erasure.

At eight memories with 75% sensory erasure, familiarity AUROC remained approximately 0.993.

## Acceptance Decision

Dense EQUINOX passed all predetermined associative recall and cue-free retention criteria across all tested memory loads.

Sparse EQUINOX passed at one and four memories but failed the recall and release thresholds at eight memories.

Dense PHASE_active passed all tested memory loads.

NEXUS did not pass the primary associative recall criteria.

## Numerical Validation

The tested dense EQUINOX four-memory condition achieved 100% recall and cue-free retention at integration steps of 1.0, 0.5 and 0.25 ms.

## Limitations

The associative memory mechanism uses an additional signed Hebbian feedback matrix.

Fast recurrent synapses remain frozen.

Sensory normalization is externally calibrated.

Learning uses independently encoded experiences and explicitly designated learning windows.

Simpler rate-based and linear oscillator controls have not yet been evaluated for associative recall.

The experiments do not establish episodic memory, autonomous consolidation, dreaming or consciousness.

## Research Decision

Retain dense EQUINOX with Hebbian associative feedback as the validated MEMORIA reference.

Investigate more efficient connectivity, interference-reducing plasticity, simpler mechanistic controls, correlated experiences and continuous sequential learning in MEMORIA-0002.

Execution time: 42.8071 seconds.