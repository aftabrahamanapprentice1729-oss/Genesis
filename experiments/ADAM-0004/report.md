# ADAM-0004 — Reward-Modulated Synaptic Plasticity

## Objective

Investigate whether spiking action neurons can acquire useful behaviour through reward-dependent synaptic eligibility traces.

## Architecture

- 9 sensory neurons.
- 24 frozen recurrent core neurons.
- 3 LIF action neurons.
- 54 reward-modulated excitatory synapses.

## Learning mechanism

Causal synaptic eligibility traces retain recent presynaptic activity associated with the winning action neuron.

Environmental reward determines subsequent synaptic modifications.

Exploration is introduced through stochastic action-neuron currents.

## Evaluation

Evaluate clean recognition, unseen-pattern generalization, rejection accuracy, balanced accuracy, confusion matrices and learning curves.

Compare meaningful reward, random reward and frozen-weight conditions across three random seeds.

## Results

Pending execution.

## Limitations

Frozen recurrent core, simplified causal eligibility rule, immediate contextual rewards, externally assigned abstention when no unique output spike occurs and episodic electrical-state resets.

Checkpoint restoration remains to be validated.

## Next milestone

EDEN-0001 — Interactive environmental learning.

## Experimental Results — December 9, 2026

**Status: Successful**

Across three independent random seeds, meaningful reward learning achieved:

- Training success: 99.78% ± 0.31%.
- Clean recognition: 100%.
- Unseen recognition: 92.59% ± 6.93%.
- Overall accuracy: 91.30% ± 7.10%.
- Balanced accuracy: 88.15% ± 8.81%.

Random-reward and frozen controls achieved 39.13% and 26.09% overall accuracy, respectively.

Reported variability represents population standard deviation across the three experimental seeds.

## Conclusion

Reward-dependent causal synaptic eligibility successfully enabled spiking action neurons to acquire useful stimulus-dependent behaviour and generalize to unfamiliar sensory patterns.

## Remaining limitations

- Frozen recurrent core.
- Simplified causal plasticity rather than complete reward-modulated STDP.
- Externally assigned abstention.
- Synaptic saturation.
- Restricted sensory domain.
- Checkpoint restoration and sequential behaviour remain untested.

## Milestone

ADAM v0.1 has demonstrated elementary adaptive neural behaviour.

Proceed to PHASE III — EDEN.