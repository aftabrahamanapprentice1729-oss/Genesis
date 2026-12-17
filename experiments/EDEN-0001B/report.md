# EDEN-0001B — Motor Activation Recovery

## Objective

Investigate whether adaptive common motor stimulation can prevent reward-induced neural inactivity.

## Results

Across three initialization seeds:

- Mean unseen success: 13.89%.
- Mean recent training success: 38.67%.
- Mean stationary decisions during evaluation: 0.
- Mean evaluation reward: −7.3694.
- Execution time: 58.053 seconds.

Seed 42 improved from 0% to 31.67% unseen success, while seed 43 remained unchanged and seed 44 deteriorated.

## Conclusion

Adaptive common motor stimulation successfully eliminated observed motor inactivity in the reward-learning evaluation condition.

However, robust navigation learning was not established. Average unseen success remained below the random movement baseline.

## Limitations

Immediate reward learning, frozen recurrent architecture, episodic neural resets, simplified sensory information and substantial dependence on initialization and exploration.

## Status

Motor recovery: successful.

Navigation learning: partial and unreliable.

Proceed to EDEN-0002 — Persistent Artificial Life.