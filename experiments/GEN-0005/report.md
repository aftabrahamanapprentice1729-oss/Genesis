# GEN-0005 — THE SPARK

**Project:** GENESIS  
**Researcher:** Mir Aftab Rahaman  
**Date:** December 8, 2026  
**Phase:** SPARK  
**Status:** Proposed

## 1. Research question

Can a single externally initialized firing event initiate persistent neural activity in a recurrent spiking neural network without subsequent external stimulation?

## 2. Objectives

- Investigate the minimum synaptic strength required for single-spike transmission.
- Compare recurrent and feedforward architectures.
- Investigate the effect of an absolute refractory period.
- Distinguish finite-duration persistence from excessive firing-rate saturation.

## 3. Hypotheses

H1: Without initial stimulation, the deterministic network remains at its resting state.

H2: A sufficiently strong single synaptic event can produce postsynaptic firing.

H3: Recurrent connectivity can sustain activity after a single initial spike under suitable parameters.

H4: Introducing an absolute refractory period reduces the maximum attainable firing rate.

H5: Feedforward controls fail to maintain activity throughout the final observation windows.

## 4. Mathematical prediction

For the selected membrane and synaptic parameters, the continuous-time analytical single-spike transmission boundary is 0.60 nA.

Numerical integration and discrete threshold detection may shift the observed boundary.

## 5. Architecture

Three LIF neurons arranged in a directed excitatory ring. The initial spike is imposed on neuron 1 at time zero. Its synaptic consequences are delivered to neuron 2.

All subsequent external currents are zero.

## 6. Experimental parameters

- Resting and reset voltage: −70 mV
- Firing threshold: −55 mV
- Membrane resistance: 100 MΩ
- Membrane time constant: 20 ms
- Synaptic time constant: 10 ms
- Refractory periods: 0, 2 and 5 ms
- Synaptic weights: 0.40–1.20 nA
- Time step: 0.1 ms
- Simulation duration: 2,000 ms
- Initial forced spike count: 1
- Continuous external stimulation: 0 nA

## 7. Controls

- Feedforward architecture.
- Recurrent architecture without an initial spike.
- Original recurrent implementation without a refractory period.

## 8. Measurements

- Endogenous spike counts.
- First postsynaptic spike latency.
- Last endogenous spike time.
- Final mean firing rate.
- Minimum inter-spike interval.
- Maximum absolute synaptic current.
- Persistent activity classification.

## 9. Persistence criterion

All three neurons must fire at least once in each of the final two consecutive 250 ms observation windows.

Persistence is a finite-duration classification and does not establish indefinite activity.

## 10. Limitations

The network contains only excitatory connections. Refractory constraints do not constitute homeostasis or learning.

The initial spark is explicitly imposed. The experiment does not demonstrate spontaneous generation of cognition, consciousness or biological life.

## 11. Results

## Experimental Results and Analysis

**Date:** December 8, 2026  
**Execution status:** Completed  
**Analysis status:** Terminal summary reviewed; raw-data validation pending

### Experimental summary

A total of 45 simulations were executed, including 39 stimulated recurrent configurations, three feedforward controls and three unstimulated recurrent controls.

Twenty-four recurrent configurations satisfied the predefined finite-duration persistence criterion.

### Principal findings

1. Single-spike transmission failed at all tested weights from 0.40 to 0.59 nA.
2. Persistent recurrent activity was observed at all tested weights from 0.60 to 1.20 nA across all three refractory conditions.
3. The observed transmission boundary is consistent with the analytical prediction of 0.60 nA.
4. Networks without refractory periods reached the computational firing-rate ceiling of 10,000 Hz.
5. At 0.60 nA, introducing a 2 ms refractory period reduced the final mean firing rate to 238.67 Hz.
6. At the same weight, introducing a 5 ms refractory period reduced the final mean firing rate to 97.33 Hz while preserving persistent activity.
7. The 0.60 nA, 5 ms refractory configuration generated 573 endogenous spikes following a single imposed initial spike.
8. All feedforward controls generated two endogenous spikes and subsequently became silent.
9. All no-spark controls remained silent.

### Unexpected observation

Under the 5 ms refractory condition, increasing synaptic weight from 0.80 to 1.00 nA decreased the measured firing rate from 133.33 Hz to 128 Hz.

The mechanism responsible for this nonmonotonic behaviour remains unidentified. Potential explanations include differences in spike synchronization, refractory interactions, oscillatory dynamics and finite-window measurement effects.

### Hypothesis evaluation

All five proposed hypotheses are supported under the tested conditions.

### Scientific significance

The experiment demonstrates that a single imposed firing event can initiate persistent neural activity in a deterministic recurrent LIF circuit without subsequent external stimulation.

Introducing refractory constraints substantially reduces excessive firing while preserving persistence.

### Limitations

- Only three neurons are present.
- The recurrent architecture is exclusively excitatory.
- Synaptic weights remain fixed.
- Refractory constraints do not establish adaptive homeostasis.
- Numerical convergence has not yet been established.
- Full raw trajectories have not been independently reviewed.
- Persistence is demonstrated only within a finite two-second observation window.
- No evidence of learning, cognition or consciousness has been established.

### Conclusion

The initial single-spark activation hypothesis is supported within the selected mathematical model and experimental conditions.


## 12. Next experiment

GEN-0006 — Neural stability, parameter sensitivity and criticality investigation.
