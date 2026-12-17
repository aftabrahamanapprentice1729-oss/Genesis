# GEN-0002 — Synaptic Transmission Between Two Artificial Neurons

**Project:** GENESIS
**Research phase:** SPARK
**Date:** December 7, 2026
**Researcher:** Mir Aftab Rahaman
**Status:** Proposed

## 1. Objective

Investigate whether a presynaptic artificial neuron can influence the internal state and firing behaviour of a postsynaptic neuron through a mathematically defined synaptic connection.

## 2. Research question

How do synaptic weight and synaptic decay time influence signal transmission between two LIF neurons?

## 3. Hypotheses

- H1: A zero-weight connection produces no postsynaptic response.
- H2: Positive synaptic weights produce postsynaptic depolarization.
- H3: Sufficient excitatory stimulation can induce postsynaptic firing.
- H4: Negative synaptic weights produce postsynaptic hyperpolarization in the selected current-based model.
- H5: Closely spaced presynaptic spikes produce temporal summation.

## 4. Architecture

Two LIF neurons connected by one directional current-based synapse. External stimulation is supplied exclusively to the presynaptic neuron.

## 5. Experimental parameters

- Resting voltage: −70 mV
- Reset voltage: −70 mV
- Threshold voltage: −55 mV
- Membrane resistance: 100 MΩ
- Membrane time constant: 20 ms
- Synaptic time constant: 10 ms
- Simulation duration: 1,000 ms
- Time step: 0.1 ms
- Presynaptic external current: 0.30 nA
- Postsynaptic external current: 0 nA

## 6. Independent variables

Synaptic weight, synaptic decay time and presynaptic stimulation intensity.

## 7. Dependent variables

Presynaptic and postsynaptic voltages, synaptic current, spike counts, firing rates and first-spike latencies.

## 8. Controls

Zero-weight connection and zero external stimulation.

## 9. Limitations

Simplified current-based synapse, fixed weights, no learning, no refractory period and no separately modelled axonal conduction delay.

## 10. Results

Pending execution.

## 11. References

Gerstner et al. (2014), Neuronal Dynamics, Chapters 1 and 3.

## 12. Next experiment

GEN-0003 — Excitatory and inhibitory neural circuits.