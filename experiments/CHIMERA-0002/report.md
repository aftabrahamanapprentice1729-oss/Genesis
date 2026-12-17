# CHIMERA-0002 — Architecture Selection

## Objective

Determine whether the temporal information-processing advantages previously observed in complex-valued oscillator networks can be reproduced or surpassed by simpler real-valued rate networks.

## Hypotheses

H1: Multiscale rate dynamics can retain more temporal information than uniform-timescale rate dynamics.

H2: Complex-plane rotation provides additional temporal representational capacity.

H3: Recurrent coupling improves temporal information retention.

H4: Rate-based architectures may offer superior computational efficiency without sacrificing essential neural capabilities.

## Architecture Comparisons

Existing neural models:
- EQUINOX backbone from EQUINOX-S63.
- RATE backbone from RATE-S63.

Controlled mathematical models:
- RATE64.
- RATE128.
- RATE-M128.
- RATE-M128 without recurrent coupling.
- ROT-M128.

The existing models are evaluated without their learned Storkey associative matrices to investigate fast neural dynamics independently.

## Experimental Design

Five independent seeds.

Four sensory symbols.

1,400 training observations.

700 independent testing observations.

Temporal delays of 0, 1, 2, 4, 8, 16 and 32 observation intervals.

Ten percent sensory bit corruption.

Twenty-five percent decoder-feature ablation.

Independent input-free retention sequences.

Fixed, delay-shared and delay-specific decoding.

Matched 64-feature readouts and unrestricted native feature readouts.

## Measurements

Primary temporal memory.

Long-delay temporal memory.

Balanced XOR accuracy.

Balanced parity accuracy.

Noise robustness.

Readout ablation robustness.

Input-free information retention.

Decoder feature dimensionality.

Execution time.

Paired architecture differences across independent seeds.

## Acceptance Criteria

A mean paired improvement of at least three percentage points across at least four of five seeds constitutes a preliminary engineering advantage.

Architecture selection must additionally consider nonlinear computation, robustness and computational cost.

## Limitations

The exact original CHIMERA evaluator is not reproduced.

Historical NEXUS and FRACTA measurements are contextual references rather than freshly matched controls.

ROT-M is a controlled rotating reservoir, not the original EQUINOX oscillator.

Native observation-window duration is inherited from MEMORIA. Native and controlled delay scales must not be pooled without verifying physical duration.

Native raw-state extraction requires inspection of the identified state attributes.

Feature ablation is not equivalent to neuronal lesioning.

Temporal decoding demonstrates accessible information, not autonomous reasoning.

The exact-history control represents a theoretical positive-control ceiling.

## Results

Pending execution.

## Research Decision

Pending experimental evidence.