# GEN-FRACTAL-0002 — Controlled Hierarchical Variation

## Driving Question

Can recursive neural organization retain its structural advantages while allowing sufficient local differentiation to support useful neural dynamics?

## Motivation

GEN-FRACTAL-0001 established recurrent temporal information retention but failed to demonstrate fractal superiority.

Fractal seed 43 exhibited severe neural activity imbalance and poor delayed stimulus decoding.

## Hypotheses

H1: Excessive XOR-based structural symmetry contributes to poor temporal information retention.

H2: Hierarchy-preserving regional and distant rewiring improves neural diversity and memory.

H3: Structural variation reduces the occurrence of pathological neural configurations.

## Experimental Design

Five architectures: random, modular, exact fractal, mildly varied fractal and strongly varied fractal.

64 neurons and 512 directed recurrent synapses per architecture.

Ten topology seeds, including five previously unused seeds.

Two independently selected sensory mapping seeds and two stimulus sequence seeds.

200 neural evaluations.

## Structural Controls

Preserve incoming and outgoing degrees, excitatory and inhibitory connectivity, presynaptic weight magnitudes and per-neuron hierarchical connection counts.

Preserve all local cluster connections.

Apply 64 or 512 accepted regional and distant edge swaps.

Measure XOR symmetry, retained original edges and weighted-matrix eigenvalues.

## Primary Candidate

Strongly varied fractal architecture.

## Acceptance Criteria

At least five percentage points of delayed decoding improvement over exact fractal, random and modular controls on fresh topology seeds, with positive advantages across at least four of five seeds.

Preserved current-stimulus decoding and absence of substantial neural silence.

## Limitations

Rewiring alters multiple graph properties, not symmetry exclusively.

Physical coordinates do not influence synaptic transmission delays.

Local connectivity motifs remain unchanged.

External linear decoding measures accessible temporal information, not subjective memory.

Recurrent synapses remain frozen.

## Results

Pending execution.

## Next Phase

MEMORIA — Neural information encoding, retention and retrieval.
## Experimental Results

All structural invariants and the original seed-43 neural trajectory regression passed.

200 neural evaluations were conducted across 50 distinct connectivity configurations.

Mean delayed decoding accuracy:

- Random: 55.78%.
- Modular: 55.58%.
- Exact fractal: 48.09%.
- Mild fractal: 54.99%.
- Strong fractal: 55.14%.

Both varied fractal architectures improved delayed decoding across all ten topology seeds.

Substantial neural silence failures decreased from 11 of 40 evaluations in the exact fractal condition to zero in both varied conditions.

## Fresh Topology Results

Strong fractal improved mean delayed decoding by 8.11 percentage points over exact fractal across all five fresh topology seeds.

However, strong fractal remained 0.54 percentage points below random and 0.13 percentage points below modular connectivity.

## Seed-43 Diagnosis

The original pathological configuration was reproduced successfully.

Its behaviour depended on the interaction between connectivity and sensory conditions.

Both mild and strong hierarchy-preserving rewiring eliminated observed neural silence and substantially recovered temporal information retention.

## Structural Findings

Controlled rewiring reduced XOR symmetry and spectral radius while preserving local connectivity, hierarchical connection counts and total synaptic budget.

These observations support the usefulness of structural differentiation but do not establish symmetry or spectral radius as the sole causal mechanism.

## Conclusion

Hierarchical architectural repair: PASSED.

Fractal computational superiority: NOT ESTABLISHED.

Six of eight predefined engineering criteria passed.

## Computational Performance

Wall-clock execution time: 162.072 seconds.

## Next Experiment

GEN-FRACTAL-0003 — Multiscale Neural Dynamics.

Investigate whether hierarchy-dependent synaptic timescales provide computational advantages beyond structural hierarchy alone.