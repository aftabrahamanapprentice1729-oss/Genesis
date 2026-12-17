# COMPLEXUS-0002 — Dynamical Specialization

## Driving Question

Can heterogeneous neural dynamical regimes provide complementary computational capabilities relevant to developing artificial cognitive organisms?

## Motivation

COMPLEXUS-0001 demonstrated substantial temporal information-retention advantages in complex oscillator models. Active oscillators provided longer memory, while damped oscillators performed better on the initial temporal XOR task.

However, individual temporal filtering may explain much of the observed advantage.

## Hypotheses

H1: Intermediate oscillator growth parameters provide useful computational trade-offs.

H2: Recurrent coupling contributes information-processing capabilities beyond independent oscillator dynamics.

H3: Mixed active and damped populations preserve complementary computational properties.

H4: Bidirectional interaction between oscillators and spiking neurons provides useful computational advantages.

H5: Autonomous oscillatory activity can retain identifiable information about preceding sensory experiences.

## Experimental Design

Nineteen experimental conditions.

64 neural units per architecture.

128 accessible decoder features per architecture.

Five independent topology seeds, two oscillator frequency seeds and two sensory experiences.

380 main neural evaluations.

45 quiet cue-retention investigations with seven observation delays each.

Twelve additional numerical integration-step evaluations.

## CHIMERA

Heterogeneous oscillator populations containing 25%, 50% or 75% active oscillators.

## CHIMERA-X

32 LIF neurons, 16 active oscillators and 16 damped oscillators.

Compare bidirectional cross-population coupling against disconnected parallel populations.

## Controls

Uniform dynamical regimes, mean-growth-parameter control, uncoupled oscillators, linear oscillators, nonrotating oscillators, NEXUS, disconnected hybrid populations and explicit linear and nonlinear history representations.

## Measurements

Delayed stimulus decoding, extended memory, temporal XOR, three-bit temporal parity, input-combination-balanced accuracy, worst-combination accuracy, effective dimensionality, stimulus-specific quiet retention, active state requirements and integration-step sensitivity.

## Acceptance Criteria

CHIMERA-50 must preserve the primary and extended memory capabilities of active oscillators and the nonlinear processing capabilities of damped oscillators within predefined engineering margins.

CHIMERA-X must demonstrate complementary computational advantages over both NEXUS and disconnected hybrid populations.

## Limitations

Recurrent synapses remain frozen.

Oscillator parameters and cross-population coupling strengths are manually selected.

Oscillator and LIF dynamics have different internal state requirements despite identical unit and accessible feature budgets.

Disconnected controls contain fewer effective connections.

Temporal parity is a limited computational benchmark, not a complete measure of nonlinear processing.

Quiet cue retention measures accessible information, not spontaneous replay or dreaming.

Numerical convergence is screened on a limited subset.

No measurement establishes consciousness.

## Results

Pending execution.

## Research Decision

Select useful dynamical mechanisms based on controlled experimental evidence before integrating lasting memory, plasticity and developmental processes.

## Experimental Results

380 main neural evaluations, 315 quiet-retention observations, 840 paired comparison records and 12 additional integration-step evaluations were completed.

All recorded aggregate and paired calculations were independently verified against the uploaded CSV data.

## Primary Findings

PHASE_mean, provisionally named EQUINOX, achieved 93.78% primary temporal decoding accuracy, 30.18% extended memory accuracy and 71.68% balanced XOR accuracy.

PHASE_near_zero achieved 93.74% primary memory and 36.31% extended memory.

PHASE_active achieved the strongest extended memory among the tested conditions at 43.36%.

The growth-parameter sweep revealed a systematic trade-off between temporal persistence and nonlinear information transformation.

## Linear and Nonlinear Dynamics

LINEAR_coupled achieved 91.63% primary memory but only 50.74% balanced XOR accuracy.

Nonlinear amplitude regulation substantially improved XOR processing relative to the matched linear oscillator control.

Recurrent coupling provided additional computational benefits, particularly in damped oscillator populations.

## Quiet Cue Retention

After 1,000 ms without external stimulation:

- EQUINOX: 100% retuned decoding accuracy.
- PHASE_active_uncoupled: 95.83%.
- CHIMERA_X_linked: 85.00%.
- CHIMERA_50: 75.42%.
- PHASE_active: 62.50%.
- NEXUS: 25.00%.

The original fixed decoder generally failed to recover the stimulus after extended delays.

EQUINOX retained decodable information at relatively low residual amplitude. Noise-free numerical dynamics and feature standardization may contribute to these results.

Uncoupled topology-seed repetitions were identical and must not be interpreted as independent replications.

## Heterogeneous Architecture Decision

CHIMERA_50 passed three of four complementarity criteria but failed to preserve damped XOR performance.

CHIMERA_X_linked improved over NEXUS but failed to demonstrate sufficient superiority over its disconnected parallel control.

Heterogeneous integration remains an open research hypothesis.

## Computational Limitations

All neural configurations performed approximately at chance on three-bit temporal parity.

No architecture demonstrated durable synaptic memory, associative recall, spontaneous learned replay or consciousness.

## Numerical Validation

All six selected configurations passed the predefined integration-step sensitivity screen.

The screen was limited to one matched condition and did not include EQUINOX.

## Conclusion

COMPLEXUS established strong evidence that oscillatory dynamics provide useful temporal processing capabilities under the tested conditions.

EQUINOX is retained as a provisional oscillator reference. NEXUS remains the established spiking reference. Active uncoupled oscillators remain promising candidates for persistent dynamic memory.

Future experiments should investigate whether these dynamics can support experience-dependent lasting memory and functional integration.

Elapsed experiment time: 305.7007 seconds.