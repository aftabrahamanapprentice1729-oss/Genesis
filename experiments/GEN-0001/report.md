# GEN-0001 — Fundamental Dynamics of an Artificial Neuron

**Project:** GENESIS  
**Research phase:** SPARK  
**Date initiated:** December 7, 2026  
**Status:** Proposed  
**Researcher:** Mir Aftab Rahaman

## 1. Objective

To independently implement and validate a biologically inspired Leaky Integrate-and-Fire neuron and investigate its response to different stimulation conditions.

## 2. Research question

How do input intensity, membrane resistance, firing threshold and membrane time constant influence the internal state and firing behaviour of an artificial neuron?

## 3. Hypotheses

H1: In the absence of external stimulation, membrane voltage converges toward its resting potential.

H2: Constant input current below the theoretical firing boundary does not produce spikes when the neuron begins at rest.

H3: Constant input current above the theoretical firing boundary produces repetitive firing.

H4: Increasing the membrane time constant increases first-spike latency when all other parameters remain fixed.

## 4. Null hypotheses

For each directional hypothesis, the corresponding null hypothesis is that the predicted behaviour is not observed under the specified experimental conditions.

These predictions will be evaluated through deterministic numerical validation rather than statistical significance testing.

## 5. Mathematical model

Leaky Integrate-and-Fire neuron with threshold detection and instantaneous voltage reset.

## 6. Experimental parameters

- Resting voltage: −70 mV
- Reset voltage: −70 mV
- Firing threshold: −55 mV
- Membrane resistance: 100 MΩ
- Membrane time constant: 20 ms
- Simulation time step: 0.1 ms
- Simulation duration: 1,000 ms
- Initial voltage: resting potential
- Refractory period: none
- Numerical method: Forward Euler

## 7. Independent variables

Input current, membrane time constant and stimulation duration.

## 8. Dependent variables

Membrane voltage, total spike count, firing rate, first-spike latency and inter-spike intervals.

## 9. Experimental controls

Zero-input neuron, subthreshold stimulation and comparison against analytical solutions.

## 10. Validation criteria

Numerical voltage trajectories must agree with the analytical solution before firing. Reducing the numerical time step must reduce integration error.

Observed firing behaviour must be compared against theoretical predictions.

## 11. Results

Pending experimental execution.

## 12. Interpretation

Pending experimental execution.

## 13. Limitations

The model does not reproduce the complete biological action potential, ion-channel dynamics, synaptic plasticity or refractory mechanisms.

Neuronal firing does not constitute evidence of intelligence or consciousness.

## 14. References

Gerstner, W., Kistler, W. M., Naud, R., and Paninski, L. (2014). Neuronal Dynamics: From Single Neurons to Networks and Models of Cognition. Cambridge University Press.

## 15. Next experiment

GEN-0002 — Signal transmission between two artificial neurons.

## Experimental Stage A — Constant-Current Response

### Objective

To measure the response of an independently implemented Leaky Integrate-and-Fire neuron to six constant-current stimulation conditions.

### Method

Each simulation begins with a fresh neuron at its resting membrane potential. Simulations run for 1,000 ms using Forward Euler integration with a time step of 0.1 ms.

Input currents range from 0 to 0.30 nA. All other model parameters remain constant.

### Analytical prediction

The critical stimulation boundary is 0.15 nA.

For constant currents above this boundary, the first-spike latency is calculated using the analytical solution of the membrane potential differential equation.

### Recorded measurements

- Membrane potential at each computational time step.
- Binary spike events.
- First-spike latency.
- Total spike count.
- Observed firing rate.

### Raw data

Stored in the experiment's results directory as CSV files, accompanied by voltage trajectory plots.

### Observations

Pending local experimental execution.

### Limitations

The model uses a simplified instantaneous reset, excludes refractory periods, and detects firing at discrete computational time steps.

This experiment validates neural dynamics, not cognition.

### Further validation

Pulse response, zero-input decay, time constant variation, numerical convergence and independent simulator comparison remain necessary before GEN-0001 is considered complete.