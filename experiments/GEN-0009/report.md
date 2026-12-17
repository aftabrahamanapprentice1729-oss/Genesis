# GEN-0009 — Associative Memory

## Objective

Investigate whether trace-based STDP enables selective storage and retrieval of multiple stimulus-response associations.

## Method

Four LIF neurons represent two sensory cues and two associated responses.

All permitted synaptic weights initially equal 0.50 nA.

Trace-based STDP modifies connections during 30 training epochs. Recall is evaluated using isolated sensory cue stimulation without teaching signals or additional plasticity.

## Controls

- Fixed weights.
- Delayed spike pairing.
- Swapped training associations.

## Hypothesis

The network selectively retrieves associations according to its training history.

## Results

Pending execution.

## Limitations

Training events are externally prescribed. The experiment tests elementary feedforward associative recall, not autonomous learning or recurrent pattern completion.

## Next experiment

GEN-0010 — Sensory discrimination.

## Results — December 9, 2026

**Status:** Executed successfully.

Normal and swapped associative training increased recall accuracy from 50% to 100%. Individual cue recall improved from 0% to 100%.

Fixed-weight and delayed-training controls remained at 50% overall accuracy.

Successfully trained connections reached approximately 0.86392 nA, while unrelated connections remained approximately 0.50 nA.

## Conclusion

Trace-based STDP successfully encoded multiple selective associations into synaptic weights. Learned associations remained retrievable after resetting temporary spike traces and disabling plasticity.

## Limitations

- Four-neuron feedforward architecture.
- Externally prescribed training events.
- Limited recall test set.
- Memory interference, forgetting and generalization remain untested.
- Autonomous recurrent learning remains unverified.

## Next experiment

GEN-0010 — Sensory discrimination and generalization.