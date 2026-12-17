## Experimental results

Full ADAM achieved 17.39% overall accuracy, compared with its initial 13.04%.

Removing plasticity or homeostasis improved accuracy to 47.83%. Removing recurrence produced 13.04% accuracy.

The integrated architecture failed to demonstrate reliable sensory discrimination or generalization.

## Identified implementation flaw

The firing-rate estimator resets every 100 ms experience despite having a 200 ms estimation time constant.

This can systematically underestimate ongoing neural activity and incorrectly drive threshold adaptation toward increased excitability.

## Follow-up

ADAM-0001B preserves firing-rate estimates across training experiences while retaining the remaining architecture and experimental conditions.

Further investigation will examine internal representation similarity and the functional consequences of synaptic plasticity.