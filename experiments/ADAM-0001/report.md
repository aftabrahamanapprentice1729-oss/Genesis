# ADAM-0001 — Genesis of ADAM

**Project:** GENESIS  
**Phase:** II — ADAM  
**Model:** ADAM v0.1  
**Generation:** 0  
**Researcher:** Mir Aftab Rahaman  
**Date:** December 9, 2026

## Objective

Integrate previously investigated neural mechanisms into a single adaptive spiking neural architecture.

## Architecture

- 9 sensory neurons.
- 18 excitatory core neurons.
- 6 inhibitory core neurons.
- 2 response neurons.
- Randomly initialized connectivity.
- Recurrent neural dynamics.
- Refractory periods.
- Intrinsic current bias.
- Adaptive firing thresholds.
- Trace-based STDP.
- Persistent neural parameter checkpoints.

## Hypothesis

Integrated neural dynamics and local plasticity can produce experience-dependent sensory discrimination and limited generalization.

## Method

Train the model using binary visual stimuli and teaching currents. Actual internal spike timing is determined by LIF dynamics.

Evaluate using frozen weights and thresholds without teaching signals.

Compare the complete architecture with plasticity, homeostasis and recurrence ablations.

## Results

Pending execution.

## Limitations

The architecture uses supervised training, externally specified sensory encoding and response decoding, episodic electrical-state resets and manually selected adaptation parameters.

The initial experiment uses one random seed. Autonomous goal-directed learning, checkpoint restoration fidelity and continuous lifetime dynamics require subsequent validation.

## Next milestone

Establish reliable integrated learning before introducing the interactive EDEN environment.