# DREAM-0004B — ONEIROS: Consolidation

**Project:** GENESIS  
**Candidates:** AEON and TRINITY-S  
**Status:** Implementation validated; standard evaluation pending.

## Objective

Identify the effects of value-representation compression, probability calibration and imagined-experience quantity on offline decision learning.

## Experimental design

Value representations:

- QUAD32
- QUAD_FULL
- NATIVE_FULL

Augmentation conditions:

- NO_OFFLINE
- REAL_REPLAY
- EXTRA_REAL
- DREAM_RAW
- DREAM_CAL

Additional experience budgets: 0.5×, 1×, 2× and 4×.

Environmental transition uncertainty: 20% and 35%.

Mathematical controls: random, learned explicit history and oracle.

## Primary evaluation

Compare 1× DREAM_RAW against NO_OFFLINE and matched REAL_REPLAY for each quadratic representation.

Compare QUAD_FULL against QUAD32 under matched conditions.

Assess calibration independently using held-out Brier scores and matched DREAM_RAW versus DREAM_CAL policies.

Treat dosage selection as exploratory.

## Acceptance criteria

- Dream-learning return gain of at least 0.05, with improvement in at least four of five task-data seeds.
- Representation improvement of at least 0.05, with improvement in at least four of five seeds.
- Mean dream-learning deficit relative to matched real replay no greater than 0.05.
- Calibration improves held-out Brier score in at least four of five seeds.
- Checkpoint and protected parameter integrity preserved.

## Limitations

Full-dimensional readouts differ in parameter counts.

The latent model does not reconstruct all native neural features. Consequently, NATIVE_FULL is evaluated only with genuine experience and real replay.

Calibration uses a separate real-experience validation dataset.

Additional real episodes provide new stochastic outcomes from archived prompts and action sequences, rather than entirely new environments.

The candidates retain different developmental histories and native sensory interfaces.

One persistent individual per architecture is used.

Autonomous dream initiation and structural neural plasticity remain unestablished.

## Results

Pending standard evaluation.

## Verdict

Pending.