# EDEN-0002 — The First Lifetime

## Objective

Investigate whether lifetime reward-dependent neural adaptation improves survival in a persistent resource environment.

## Environment

A 7×7 world containing renewable food, obstacles, metabolic expenditure, individual age and energy reserves.

Food replenishes internal energy rather than terminating an episode.

## Learning

Stochastic categorical action selection using spike-derived recurrent features and reward-modulated policy-gradient eligibility.

Feedback is derived from changes in internal energy.

## Controls

Frozen neural architecture, random feedback, direct sensory learning and random movement.

## Experimental Scale

Three brain seeds, twenty environment seeds and five conditions, producing 300 individual lifetimes.

## Results

Pending execution.

## Limitations

Frozen recurrent core, cached sensory responses, no persistent membrane state between actions, fixed metabolism, simplified local perception, forced movement and externally designed energy-derived learning signal.

The stochastic action readout is not the previous deterministic LIF threshold competition. Random feedback is not exactly distribution-matched.

Individuals surviving to the experimental age limit are censored observations, not confirmed deaths.

## Next Step

Evaluate lifetime adaptation before introducing structural development and reproduction.