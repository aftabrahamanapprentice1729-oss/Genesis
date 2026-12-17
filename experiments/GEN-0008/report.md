# GEN-0008 — Spike-Timing-Dependent Plasticity

## Objective

Investigate whether spike-timing-dependent synaptic modification produces persistent experience-dependent changes in neural signal transmission.

## Method

Two LIF neurons connected by an initially weak excitatory synapse of 0.50 nA.

Conduct pre-training and post-training single-spike transmission tests separated by 30 controlled, isolated spike-pair updates.

Compare positive timing, negative timing, simultaneous firing, distant spike timing and fixed-weight controls.

## Hypotheses

- Presynaptic-before-postsynaptic firing strengthens the connection.
- Reversed spike order weakens the connection.
- Closely spaced spike pairs produce larger modifications.
- Training can enable previously unsuccessful signal transmission.

## Results

## Experimental Results — December 9, 2026

**Status:** Executed and analysed.

All eight experimental conditions matched the analytical predictions.

Positive spike-timing differences produced synaptic potentiation, while reversed spike ordering produced synaptic depression.

Training with positive timing differences of 5, 10 and 20 ms enabled previously unsuccessful single-spike transmission.

Stronger learned connections also reduced postsynaptic firing latency.

### Conclusion

The implemented STDP mechanism produces persistent experience-dependent changes in synaptic strength and subsequent neural behaviour.

### Limitations

Training spike pairs were externally prescribed. Autonomous learning, associative recall and learning within continuously active recurrent networks remain untested.This experiment validates a local plasticity rule and its functional consequences rather than autonomous learning in a recurrent network.


## Reference

Gerstner et al., Neuronal Dynamics, Section 19.2 — Models of Hebbian Learning.
https://neuronaldynamics.epfl.ch/online/Ch19.S2.html

## Next experiment

GEN-0009 — Associative memory.