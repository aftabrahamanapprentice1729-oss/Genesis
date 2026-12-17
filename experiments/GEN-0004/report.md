# GEN-0004 — Recurrent Neural Dynamics

**Project:** GENESIS  
**Research phase:** SPARK  
**Date:** December 8, 2026  
**Researcher:** Mir Aftab Rahaman  
**Status:** Proposed

## 1. Objective

Investigate whether recurrent synaptic connectivity enables neural activity to persist following the removal of external stimulation.

## 2. Research question

Under what synaptic weight conditions does a recurrent three-neuron LIF circuit exhibit persistent post-stimulation activity?

## 3. Hypotheses

H1: A feedforward circuit eventually becomes silent after external stimulation is removed.

H2: Recurrent connectivity with sufficiently strong excitatory synapses can sustain activity beyond the initial stimulation period.

H3: Weak recurrent connections fail to maintain neural firing.

H4: Increasing recurrent synaptic strength may produce excessive firing activity.

H5: Without initial stimulation, a deterministic network initialized at rest remains silent.

## 4. Architecture

Three LIF neurons connected in a directed ring. The feedforward control removes the connection from neuron 3 to neuron 1.

## 5. Parameters

- Number of neurons: 3
- Resting and reset voltage: −70 mV
- Firing threshold: −55 mV
- Membrane resistance: 100 MΩ
- Membrane time constant: 20 ms
- Synaptic time constant: 10 ms
- Time step: 0.1 ms
- Simulation duration: 2,000 ms
- Initial external stimulation: 0.30 nA
- Stimulated neuron: Neuron 1
- Stimulation duration: 50 ms
- Synaptic weight sweep: 0.10–1.20 nA

## 6. Independent variables

Synaptic weight and network connectivity.

## 7. Dependent variables

- Individual neuron spike counts.
- Post-stimulation spike counts.
- Last spike time.
- Final-window firing rate.
- Membrane voltage trajectories.
- Synaptic current trajectories.

## 8. Controls

Feedforward architecture with matching forward weights.

Recurrent architecture with zero external stimulation.

## 9. Operational definition of persistence

Activity is classified as persistent within the observation window when all three neurons produce at least one spike in each of the final two consecutive 250 ms observation windows.

This is a finite-duration experimental criterion and does not establish indefinite activity.

## 10. Results

## Experimental Results and Analysis

**Date:** December 8, 2026  
**Execution status:** Completed  
**Analysis status:** Summary reviewed; raw-data validation pending

### Principal results

| Synaptic weight (nA) | Feedforward final rate (Hz) | Recurrent final rate (Hz) | Recurrent persistence |
|---:|---:|---:|---|
| 0.10 | 0 | 0 | False |
| 0.20 | 0 | 0 | False |
| 0.30 | 0 | 0 | False |
| 0.40 | 0 | 0 | False |
| 0.50 | 0 | 5000 | True |
| 0.60 | 0 | 10000 | True |
| 0.80 | 0 | 10000 | True |
| 1.00 | 0 | 10000 | True |
| 1.20 | 0 | 10000 | True |

### Observations

1. All nine feedforward configurations became silent.
2. Recurrent connectivity at 0.40 nA extended the final spike time from 49.1 ms to 95.8 ms.
3. Five of nine stimulated recurrent configurations satisfied the finite-duration persistence criterion.
4. A transition from extinction to persistence was observed between tested weights of 0.40 and 0.50 nA.
5. Recurrent configurations at weights of 0.60 nA and above reached the computational firing-rate ceiling of 10,000 Hz.
6. The unstimulated recurrent control produced zero spikes.

### Interpretation

Recurrent synaptic feedback enables continued neural activity following the removal of external stimulation under suitable connection strengths.

However, the persistent activity observed in this experiment is characterized by excessive firing rather than demonstrated physiological regulation.

The absence of refractory periods, inhibitory feedback and homeostatic mechanisms permits repeated excitatory stimulation to drive the neurons toward their computational firing-rate ceiling.

### Hypothesis evaluation

All five proposed hypotheses are supported by the supplied summary under the tested experimental conditions.

### Identified limitations

- Absence of refractory periods.
- Exclusively excitatory recurrent architecture.
- Absence of homeostatic regulation.
- Fixed synaptic weights.
- Potential numerical time-step dependence.
- Coarse synaptic weight sampling.
- Finite observation duration.
- Raw voltage and current trajectories not independently verified.

### Conclusion

GEN-0004 demonstrates feedback-driven neural persistence within a finite simulation window.

The observed saturation highlights the necessity of biological constraints and regulatory mechanisms before developing a larger adaptive neural architecture.

The experiment does not establish learning, cognitive behaviour, consciousness or indefinite activity.

### Future investigations

- Single-spike initialization.
- Refractory-period implementation.
- Numerical convergence analysis.
- Excitatory-inhibitory recurrent networks.
- Fine-grained parameter sweeps.
- Homeostatic regulation.

## 11. Limitations

The network contains only excitatory synapses, fixed weights and simplified LIF neurons without refractory periods. Sustained activity does not establish homeostasis, learning or cognition.

## 12. Next experiment

GEN-0005 — Single-spark activation without prolonged external stimulation.