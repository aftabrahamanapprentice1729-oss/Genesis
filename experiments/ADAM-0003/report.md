# ADAM-0003 — Reward-Dependent Decision Learning

## Motivation

ADAM-0002 revealed high firing-rate representation similarity and nearly identical output weight directions following integrated STDP training.

However, temporal neural representations retained distinguishable information.

## Objective

Determine whether a reward-trained decision mechanism can extract useful information from ADAM's existing neural representations.

## Method

Freeze the spiking neural core and train a probabilistic decision readout using policy-gradient updates based on scalar environmental rewards.

Compare temporal and firing-rate representations, trained and untrained cores, random rewards and disabled decision learning.

## Results

Pending execution.

## Limitations

The decision readout is mathematical rather than spiking. Core activity is episodic and cached. The experiment uses a simple contextual decision task, not a sequential environment.

This is not yet reward-modulated STDP.

## Next milestone

Integrate consequence-dependent learning into ADAM's neural architecture and introduce EDEN.

## Experimental Results

The trained temporal policy achieved 95.33% recent training success, compared with 33.33% for both random-reward and frozen controls.

Temporal representations supported better training performance than aggregate firing-rate representations.

The untrained temporal core achieved the highest unseen accuracy of 55.56% and overall accuracy of 60.87%.

## Interpretation

The recurrent spiking core contains stimulus-dependent temporal information sufficient to support reward-dependent decision learning.

Previous unrestricted STDP training may have reduced representation diversity and generalization.

## Limitations

- Single random seed.
- Three training stimuli.
- Frozen, cached neural representations.
- Non-spiking policy readout.
- Limited generalization.
- Overall accuracy is sensitive to class imbalance.
- Sequential decision-making remains untested.

## Conclusion

Elementary consequence-dependent behavioural adaptation has been demonstrated under controlled experimental conditions.

## Next Experiment

ADAM-0004 — Reward-modulated synaptic plasticity and spiking action selection.