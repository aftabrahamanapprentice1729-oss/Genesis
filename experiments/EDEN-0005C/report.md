# EDEN-0005C — Exploration and Knowledge Stability

## Objective

Determine whether inadequate exploration and dependence on continuous learning explain the survival-retention limitations observed in EDEN-0005B.

## Hypotheses

H1: Gradual softmax action preferences reduce maladaptive behavioural dominance.

H2: Juvenile development produces knowledge that remains useful when adult learning is disabled.

H3: Exploration policy influences frozen survival performance.

H4: Behaviour without detectable food represents a major remaining limitation.

## Method

Compare epsilon-greedy and softmax Expected SARSA using the existing continuous LIF architecture and clipped-energy reward.

Use 600 protected developmental steps followed by 300 independent adult steps.

Create exact experimental copies at adulthood, differing only in whether learning continues.

Evaluate juvenile and final action weights in fresh environments under four action-selection policies.

Five brain seeds and ten environment seeds.

## Limitations

Externally designed developmental protection, frozen recurrent connectivity, conventional numerical action selection, limited seed count and fixed softmax temperature.

Fresh-environment evaluations reset electrical and physiological state.

Post-training policy changes can alter behaviour without improving the underlying acquired knowledge.

## Results

Pending execution.

## Next Phase

INSTINCT — Internal regulation of behavioural priorities, subject to implementation validation.

## Experimental Results

All implementation validation tests passed.

1,150 evaluation records were generated across 23 experimental groups.

Softmax adaptive ADAM achieved a mean adult lifetime of 282.12 steps and 86% survival.

Softmax frozen ADAM achieved a mean lifetime of 264.18 steps and 74% survival.

The protected untrained control achieved a mean lifetime of 179.98 steps and 18% survival.

## Key Finding

Frozen juvenile weights acquired under epsilon-greedy learning achieved 6% survival with epsilon-0.2 evaluation and 82% survival with softmax evaluation.

Across 50 matched evaluations, softmax improved lifetime in 46 cases, tied in four cases and worsened none.

This demonstrates that action selection substantially influences the expression of acquired behavioural knowledge.

## Limitations

Limited brain and environment seeds, externally supported juvenile development, fixed recurrent architecture and conventional numerical action selection.

Softmax improved survival but did not consistently reduce collision rates relative to adaptive epsilon-greedy learning.

The best evaluation configuration requires independent confirmation for stronger scientific claims.

## Conclusion

Supported developmental learning, independent adult survival and useful frozen knowledge generalization have been established within the tested conditions.

ADAM v0.6 is designated the provisional developmental predictive reference architecture.

## Computational Performance

Wall-clock execution time: 240.326 seconds.

## Status

EDEN phase: COMPLETE within the defined engineering scope.

Next phase: INSTINCT.

Subsequent architectural milestone: GEN-FRACTAL-0001.