# GEN-0006 — Stability and Perturbation

**Project:** GENESIS  
**Phase:** SPARK  
**Status:** Proposed

## Objective

Investigate activation boundaries, numerical convergence, perturbation recovery and nonmonotonic firing behaviour in a recurrent LIF network.

## Method

- Three recurrent LIF neurons.
- Single initial spike.
- Zero subsequent external current.
- Refractory period: 5 ms.
- Simulation duration: 3,000 ms.
- Fine synaptic weight sweep.
- Four numerical time-step resolutions.
- Membrane voltage perturbations between −10 and +10 mV.
- Extended firing-rate measurements.

## Hypotheses

H1: The activation boundary approaches the analytical prediction as the time step decreases.

H2: Small perturbations may preserve persistent activity and its mean firing rate.

H3: The previously observed nonmonotonic firing behaviour may persist under finer parameter sampling.

## Results

## Results — December 8, 2026

**Status:** Executed and analysed  
**Simulations:** 53

### Findings

- The activation boundary at a 0.1 ms time step lies between 0.596 and 0.598 nA.
- Persistent activity remained present across all tested numerical resolutions at weights of 0.60 nA and above.
- At 0.65 nA, reducing the time step from 0.2 to 0.025 ms changed the late firing rate from 111 to 112 Hz.
- All four nonzero voltage perturbations preserved persistent activity.
- The maximum late firing-rate deviation relative to the unperturbed control was approximately 0.30%.
- Nonmonotonic firing-rate behaviour was reproduced through a finer weight sweep.

### Conclusion

The recurrent network demonstrates finite-duration persistence and firing-rate robustness under the tested conditions.

### Limitations

Full numerical convergence, attractor stability, statistical criticality and the mechanism underlying nonmonotonic firing rates remain unverified.

## Limitations

Recovery of mean firing rate does not establish full dynamical stability. Finite networks and activation thresholds alone do not demonstrate statistical criticality.

## Next experiment

GEN-0007 — Adaptive homeostatic regulation.