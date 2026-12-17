# GEN-FRACTAL-0001 — Recursive Multiscale Neural Organization

## Driving Question

Can recursive mathematical rules generate neural architectures with useful information-processing and temporal-retention properties that could support subsequent cognitive development?

## Motivation

GENESIS has established primitive neural dynamics, adaptive behaviour, supported developmental learning, physiological survival and initial internal regulation.

This experiment investigates the computational consequences of brain geometry independently of environmental navigation.

## Hypotheses

H1: Recursive hierarchical connectivity supports useful temporal information retention.

H2: Nested organization provides advantages beyond single-scale modularity.

H3: Recurrent neural interactions support information retention beyond isolated LIF membrane dynamics.

H4: Brain topology influences activity propagation and perturbation response.

## Architecture

64 LIF neurons, comprising 48 excitatory and 16 inhibitory neurons.

512 directed recurrent synapses.

Eight incoming and outgoing connections per neuron.

Six excitatory and two inhibitory inputs per neuron.

Fractal construction uses four-way recursive subdivision at three levels, with a geometric scaling ratio of one-third.

## Experimental Conditions

- Random recurrent.
- Spatial recurrent.
- Modular recurrent.
- Fractal hierarchical.
- Non-recurrent LIF.
- Direct sensory input control.

## Method

Five matched initialization seeds.

Identical sensory currents and independent random training and testing sequences across architectures.

1000 training stimuli and 500 testing stimuli per configuration.

Stimulus duration: 20 ms.

Temporal decoding delays: 0, 20, 40, 80 and 160 ms.

Frozen recurrent connectivity.

External ridge-regression readouts measure information available in spike counts and membrane potentials.

Paired perturbation experiments measure sensitivity to a brief additional current pulse.

## Acceptance Criteria

All structural and numerical validation checks must pass.

Fractal temporal-decoding accuracy should exceed random and modular controls by at least five percentage points on average, with positive differences across at least four of five seeds.

Results must also be interpreted using sensory encoding, firing activity, non-recurrent controls and perturbation response.

## Limitations

Finite recursive geometry is not proof of a mathematical graph fractal dimension.

Physical coordinates do not directly affect conduction delays in this implementation.

Graph rewiring creates controlled but nonuniform samples from possible architectures.

The selected synaptic strengths, stimulus duration and decoder regularization are experimental parameters.

Only five initialization seeds are evaluated.

Recurrent synapses remain frozen.

Decodable neural information is not equivalent to episodic memory, understanding or consciousness.

## Results

Pending execution.

## Next Milestone

Investigate the relationship between multiscale neural organization, persistent information and experience-based memory.