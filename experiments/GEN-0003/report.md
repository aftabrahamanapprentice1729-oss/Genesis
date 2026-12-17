# GEN-0003 — Excitatory and Inhibitory Neural Integration

**Project:** GENESIS  
**Phase:** SPARK  
**Date:** December 7, 2026  
**Researcher:** Mir Aftab Rahaman  
**Status:** Proposed

## Objective

Investigate how competing excitatory and inhibitory synaptic inputs influence the membrane potential and firing behaviour of a target neuron.

## Hypotheses

H1: Increasing inhibitory weight while maintaining constant excitatory input reduces target firing under the selected experimental conditions.

H2: Equal and opposite synaptic inputs with identical temporal dynamics cancel in the current-based model.

H3: Differences in synaptic decay constants can disrupt this cancellation.

H4: Multiple synaptic sources enable spatial summation.

## Architecture

Three LIF neurons connected by two unidirectional exponential synapses. The excitatory and inhibitory source neurons receive constant external stimulation. The target neuron receives exclusively synaptic input.

## Parameters

- Membrane resting/reset voltage: −70 mV
- Firing threshold: −55 mV
- Membrane resistance: 100 MΩ
- Membrane time constant: 20 ms
- Source stimulation: 0.30 nA per neuron
- Default synaptic time constants: 10 ms
- Excitatory weight: 0.50 nA
- Inhibitory weight: Variable
- Time step: 0.1 ms
- Duration: 1,000 ms

## Independent variables

Inhibitory synaptic weight and inhibitory synaptic decay constant.

## Dependent variables

Target firing rate, spike count, membrane potential and net synaptic current.

## Controls

Excitation-only condition and equal-weight, equal-time-constant cancellation condition.

## Results

Pending experimental execution.

## Limitations

The experiment uses fixed current-based synapses and synchronized source neurons. It excludes conductance-based inhibition, refractory periods, feedback, learning and biological noise.

The cancellation condition does not establish network stability or homeostasis.

## Next experiment

GEN-0004 — Recurrent neural circuits.