# COMPLEXUS-0001 — Comparative Mathematical Brain Architectures

## Driving Question

Can complex-plane geometry, nonlinear complex dynamics or iterative complex generative laws provide computational or developmental capabilities useful to an artificial cognitive organism?

## Reference Architectures

NEXUS: Random recurrent LIF network with charge-normalized 20 ms synaptic dynamics.

FRACTA: Hierarchically organized recurrent LIF network with controlled structural differentiation and 20 ms synaptic dynamics.

## Experimental Families

HELIX: Phyllotaxis, logarithmic spirals and polar geometries with spatial-angular connectivity rules.

JULIA: Quadratic Julia-set and Mandelbrot-boundary-derived connectivity.

PHASE: Complex nonlinear oscillator dynamics and oscillatory modulation of LIF neurons.

## Experimental Design

- 64 neural units per configuration.
- 512 recurrent connections for connected configurations.
- Five previously unused topology seeds.
- Two matched sensory experiences.
- Seventeen experimental conditions.
- 170 neural evaluations.
- 25 structural generative mutation tests.

## Measurements

Delayed stimulus decoding, temporal XOR, effective dimensionality, noise robustness, lesion robustness, autonomous activity, phase order, structural clustering, recurrent spectral properties, connectivity preservation under generator mutation and computational cost.

## Controls

Random spatial geometry, distance-only connectivity, nonrotating oscillator dynamics, uncoupled dynamics, shuffled oscillatory modulation and nonrecurrent LIF dynamics.

## Hypotheses

H1: Complex spatial organization can improve useful neural information processing.

H2: Iterative complex generative rules can produce viable architectures whose connectivity responds systematically to parameter variation.

H3: Complex oscillator dynamics provide useful temporal or nonlinear computational properties.

H4: Oscillatory modulation can improve spiking neural computation.

## Screening Criteria

Compare matched topology-level performance differences.

Investigate primary memory improvements of at least two percentage points, nonlinear XOR improvements of at least five percentage points and robustness improvements of at least two percentage points.

Require consistent positive differences across at least four of five topology seeds before treating an advantage as a strong screening result.

## Limitations

Recurrent synapses remain frozen.

Complex-valued dynamics have mathematically equivalent real-valued representations.

Geometric connectivity does not yet implement physical conduction delays.

The Julia and Mandelbrot point clouds are finite numerical approximations.

Generator mutations differ in mathematical meaning between architecture families.

Structural mutation robustness does not establish evolutionary fitness.

Persistent oscillations do not demonstrate memory replay or dreaming.

Effective dimensionality and information-processing metrics do not establish consciousness.

Pareto frontiers are descriptive and require independent confirmation.

## Results

Pending execution.

## Research Decision

Retain mechanisms based on experimentally supported computational or structural properties, including those potentially relevant to subsequent memory, developmental and evolutionary investigations.

## Experimental Results

All mathematical generator, NEXUS regression, complex-real equivalence and decoder positive-control checks passed.

170 neural evaluations, 85 architecture configurations, 25 structural mutation tests and 750 paired comparison records were analyzed.

All aggregate performance calculations were independently verified against the evaluation records.

## Primary Findings

PHASE_active achieved 87.70% primary temporal decoding accuracy, outperforming NEXUS by 29.15 percentage points across all five seeds.

PHASE_damped achieved 83.10% primary memory accuracy and 70.43% temporal XOR accuracy.

PHASE_active retained 56.11% decoding accuracy at a delay of 320 ms and exhibited persistent autonomous oscillations.

Removing rotation from PHASE_damped reduced primary memory by 24.49 percentage points. Removing recurrent coupling reduced primary memory by 2.50 percentage points.

These findings suggest that individual oscillator dynamics contribute substantially to the observed memory advantage.

## Computational Trade-offs

Active dynamics improved extended temporal retention but reduced temporal XOR performance relative to damped dynamics.

The nonrecurrent LIF control achieved 69.55% temporal XOR accuracy, indicating that this benchmark alone cannot establish sophisticated nonlinear recurrent computation.

The tested hybrid oscillator-LIF architecture did not demonstrate meaningful memory superiority.

## Generative Findings

JULIA_set achieved 59.41% primary memory and 51.41% damaged-network memory.

Its normalized wiring length was lower than the NEXUS reference, but Julia-specific computational superiority over random spatial geometry was not established.

Julia generator mutation preserved only 15.78% of original connections on average. HELIX_polar preserved 75.20%.

Mutation results may be confounded by unstable neuron correspondence and graph-generation sensitivity. Mutated-network functional performance remains untested.

## Limitations

Recurrent synapses remain frozen.

Oscillatory memory may be substantially explained by temporal filtering.

Persistent autonomous activity does not demonstrate replay, dreaming or consciousness.

Additional linear-filter controls, independent stimulus conditions, numerical convergence tests and functional mutation tests are required.

## Conclusion

Complex oscillatory dynamics demonstrated substantial temporal information-retention advantages in the current screening experiment.

Geometry-based computational superiority was not established.

NEXUS remains the validated spiking reference. PHASE is prioritized for mechanistic validation. JULIA and FRACTA remain developmental candidates.

## Next Experiment

COMPLEXUS-0002 — Dynamical Specialization.

Investigate active-damped transitions, heterogeneous oscillator populations, collective dynamics and stimulus-specific internal information retention.

Wall-clock execution time: 241.099 seconds.