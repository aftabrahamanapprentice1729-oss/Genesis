# GEN-FRACTAL-0003 — Multiscale Neural Dynamics

## Driving Question

Can coupling recursive structural organization with multiple neural timescales provide useful temporal information-processing advantages?

## Motivation

GEN-FRACTAL-0002 successfully repaired the activity imbalance of exact recursive connectivity but failed to establish superiority over random and modular architectures.

## Hypotheses

H1: Multiple synaptic timescales improve temporal information retention.

H2: Hierarchical assignment of timescales provides advantages beyond randomly assigned timescales.

H3: Recursive spatial organization and temporal dynamics jointly influence computational capability.

## Method

64 LIF neurons and 512 recurrent synapses per configuration.

Five previously unused topology seeds and two independent sensory experiences per seed.

Nine experimental conditions and 90 neural evaluations.

Local, regional and distant synaptic time constants of 5, 10 and 20 ms.

Discrete integrated synaptic current is preserved independently for each synapse.

Temporal decoding delays range from 0 to 640 ms.

The primary memory metric remains mean decoding accuracy across 20, 40, 80 and 160 ms.

## Controls

Uniform random connectivity, uniform modular connectivity, uniform fractal connectivity, reversed hierarchical timescales, shuffled fractal timescales, mixed random timescales and uniformly slow synapses.

## Acceptance Criteria

Current decoding accuracy of at least 95%, absence of substantial neural silence, at least five percentage points of improvement over random and modular references, and at least two percentage points of improvement over additional mechanistic controls.

Positive differences across at least four of five topology seeds for each comparison.

## Limitations

Fixed recurrent connectivity, limited topology and sensory seeds, externally trained linear decoder, manually selected synaptic timescales and no physical conduction delays.

Integrated current normalization does not guarantee identical firing statistics.

The reversed hierarchy does not have an identical global timescale distribution.

Decodable temporal information does not establish episodic memory or consciousness.

## Results

Pending execution.

## Architectural Decision

Adopt the hierarchical multiscale fractal architecture only if the predefined superiority criteria are satisfied.

Otherwise retain the strongest supported reference architecture and revisit fractal developmental organization during future research.