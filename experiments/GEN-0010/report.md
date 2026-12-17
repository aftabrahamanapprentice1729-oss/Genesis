# GEN-0010 — Sensory Discrimination and Generalization

## Objective

Investigate whether experience-dependent synaptic plasticity enables recognition of previously unseen variations of learned sensory patterns.

## Architecture

Nine sensory LIF neurons, two response neurons and 18 plastic excitatory synapses.

## Method

Train on two binary visual patterns using trace-based STDP over 27 epochs.

Disable learning and teaching signals during evaluation.

Decode responses using first-spike latency, with abstention when both responses are equally early or absent.

## Evaluation

- Two clean patterns.
- Eighteen unseen single-pixel corruptions.
- Three rejection tests.
- Fixed-weight, delayed-training and swapped-association controls.

## Hypothesis

Learned receptive fields enable discrimination and limited generalization beyond the original training patterns.

## Results

Pending execution.

## Limitations

Supervised training, binary sensory encoding, externally designed latency decoder, limited pattern complexity and feedforward architecture.

## Next milestone

ADAM v0.1 — Integrated Adaptive Neural Architecture.

## Experimental Results — December 9, 2026

**Status:** Executed successfully.

Normal and swapped training achieved 100% accuracy across all 23 evaluation patterns, including 18 previously unseen single-pixel variations and three rejection tests.

Fixed-weight and delayed-training controls achieved 13.04% overall accuracy, correctly rejecting the three ambiguous or insufficient stimuli but failing all classification tests.

Learned receptive fields matched the spatial structure of the corresponding training patterns.

## Conclusion

Trace-based STDP enabled sensory discrimination and limited generalization through experience-dependent synaptic modification and first-spike latency decoding.

## Limitations

The architecture remains feedforward, training is supervised, and generalization is restricted to a small binary-pattern dataset. Autonomous learning and integrated recurrent cognition remain untested.

## Next milestone

PHASE II — ADAM v0.1.