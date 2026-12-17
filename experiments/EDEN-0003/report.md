# EDEN-0003 — Continuous Brain

## Objective

Investigate persistent neural dynamics, internal physiological perception, direct and recurrent sensory pathways, and temporal credit assignment during individual lifetimes.

## Architecture

- Nine external sensory inputs.
- Three internal physiological inputs.
- Twenty-four recurrent LIF neurons.
- Four stochastic movement outputs.
- Adaptive signed action weights.
- Persistent synaptic eligibility.

## Hypotheses

H1: Direct sensory pathways improve information preservation.

H2: Persistent neural state provides useful temporal context.

H3: Persistent eligibility improves learning from delayed consequences.

H4: Combined neural mechanisms improve lifetime resource acquisition relative to frozen and random controls.

## Experimental Design

Seven conditions, three initialization seeds and ten environment seeds.

Initial energy: 60.

Food energy: 18.

Maximum experimental age: 300 steps.

Neural timestep: 1 ms.

Neural processing per environmental decision: 20 ms.

## Results

Pending execution.

## Limitations

Frozen recurrent synapses, simplified internal perception, stochastic non-LIF action readout, approximate temporal policy-gradient eligibility, fixed architecture and unvalidated timestep approximation.

Environmental difficulty differs from EDEN-0002, preventing direct attribution of cross-experiment survival improvements to neural architecture.

## Next Milestone

INSTINCT — Adaptive internal regulation and behavioural priorities.

## Experimental Results

EDEN-0003 successfully implemented persistent recurrent LIF dynamics and physiological sensory inputs.

Across 210 individual lifetimes:

- Random movement mean age: 220.90.
- Direct adaptive mean age: 196.57.
- Recurrent adaptive mean age: 183.47.
- Hybrid reset mean age: 207.90.
- Hybrid immediate mean age: 195.53.
- Hybrid continuous mean age: 200.17.

Continuous hybrid ADAM achieved 23.33% survival to the experimental limit, compared with 33.33% for random movement.

Mean continuous hybrid firing rate: 21.39 Hz.

Total execution time: 17.046 seconds.

## Conclusion

Persistent neural activity was successfully implemented, but neither continuous recurrent processing nor temporal eligibility demonstrated a consistent survival advantage.

## Unresolved Issues

- Inefficient temporal credit assignment.
- Potentially inadequate sensory representations.
- Excessive collision rates.
- Environmental resource availability.
- Absence of predictive value estimation.

These are candidate explanations requiring controlled investigation.

## Next Experiment

EDEN-0004 — Predictive Adaptation using actor-critic learning and environmental viability controls.