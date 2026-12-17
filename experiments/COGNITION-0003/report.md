# COGNITION-0003 — SOPHIA

**Partially passed.** Two-branch imagination improved open-loop horizon-8 goal attainment for every neural candidate. Receding-horizon execution improved it further with real observations. Explicit history solved all 32 reachable horizon-8 tasks with the same branch planner, and the linear reservoir matched or exceeded two neural candidates in that comparison. The history ablations support a causal contribution of neural context within each candidate. They provide no consistent advantage over the history and reservoir controls.

The final pilot completed all ten stage/split blocks in **62.88 seconds** of the 180-second budget. It produced 11,952 query records, 4,589 diagnostic records and four matched traces. This is a descriptive pilot using one frozen checkpoint per architecture and two task-data splits.

## Evidence and protocol

The archived COGNITION-0002 success rates at horizons 4 and 8 were verified directly in its saved summary. TRINITY-S scored 90.625% and 68.75%, AEON 68.75% and 43.75%, AEON-S2-K1 78.125% and 71.875%, and explicit history 96.875% at both horizons. The new batched baseline reproduced the archived actions and actual outcomes for all three neural candidates and the two count controls at all four horizons. COGNITION-0001 and DREAM-0003C/D informed the separate real-state, native-readout and autoregressive diagnostics. DREAM-0004B informed the use of validation-only score calibration.

SOPHIA kept the same four-symbol, two-action world and the original 36 matched goal queries, with 18 per evaluation seed. There were 8, 28, 32 and 32 reachable goals at horizons 1, 2, 4 and 8 respectively. The controlled temporal and switching tests have six matched pairs each at horizon 2, where their first-action constraints apply. The oracle supplies reachability to the evaluator only. Candidate searches receive the fitted model, observed state and goal. Training task data used seeds 82001/82002. Evaluation used 82101/82102 and the existing sensory permutation seed 701.

At 288 task transitions, each model used 12 episodes and 324 symbol presentations. For each split, 24 independently sampled calibration prompts and 16 tuning prompts had starting triples disjoint from each other and from the evaluation prompts. The calibrator used 192 teacher-forced next-symbol labels and 288 labelled goal endpoints per split. The tuning stage evaluated candidate policies on 48 goal/horizon configurations per split using real validation outcomes. These labels add task experience beyond the transition-fit budget. The sample-efficiency stage uses the uncalibrated baseline at every budget, so its curves exclude that extra calibration experience.

| Candidate | Frozen lineage | Baseline latent / native width | Fitted planning coefficients |
|---|---|---:|---:|
| TRINITY-S | Canonical serial SYNAPSE reference, seed 172, 1,200-event calibration | 24 / 128 | 5,000 |
| AEON | Parallel AEON juvenile, seed 46, development world 47000 | 16 / 64 | 2,312 |
| AEON-S2-K1 | Serial S2-K1 juvenile, seed 46, development world 47000 | 24 / 128 | 5,000 |
| Explicit history | Three-symbol successor counts and current-symbol fallback | 3 symbol IDs | 544 count cells |
| Current observation | One-symbol successor counts | 1 symbol ID | 32 count cells |
| Linear reservoir | Fixed 16-wide orthogonal recurrence with spectral radius 0.8 and identical LOGOS fit | 16 | 2,312 |

The repository contains additional historical AEON juvenile seeds in DREAM replay artifacts. EDEN-0007 has same-seed or common-controller artifacts from a different protocol, and the stored K5 model has different input routing from K1. A balanced set of independently seeded, comparable TRINITY-S and S2-K1 checkpoints is unavailable. [Replication configuration](replication.json) records the intended roster, admissible provenance and proposed task splits. The fixed linear reservoir supplies a conventional recurrent baseline within NumPy. A GRU and independent developmental training were deferred.

## A — Failure diagnosis

The teacher-forced head starts every prediction from a genuinely observed state. Symbol-conditioned feedback advances the learned latent with the true next symbol as a diagnostic. Modal rollout advances it with its own prediction. Fixed probes use the same eight actions across all models. The table shows terminal fixed-probe accuracy and normalized latent MSE against the real state. Selected-step and fixed-step diagnostics are in the CSV.

| Candidate | First-step accuracy | Step 8 teacher | Step 8 modal | Step 8 true-symbol feedback | Step 8 MSE modal / true-symbol feedback |
|---|---:|---:|---:|---:|---:|
| TRINITY-S | 88.9% | 94.4% | 63.9% | 94.4% | 0.844 / 0.025 |
| AEON | 75.0% | 88.9% | 50.0% | 88.9% | 1.301 / 0.011 |
| AEON-S2-K1 | 77.8% | 86.1% | 61.1% | 88.9% | 1.030 / 0.007 |
| Explicit history | 88.9% | 83.3% | 58.3% | 83.3% | — |
| Current observation | 30.6% | 19.4% | 25.0% | 19.4% | — |
| Linear reservoir | 86.1% | 91.7% | 55.6% | 91.7% | 1.320 / <0.001 |

One-step errors started the feedback chain. Correct symbol feedback removed most terminal latent error and recovered most of the terminal accuracy gap for all three candidates. That intervention supplies information unavailable at planning time. The latent norm exceeded its training 99th percentile on none of the terminal fixed-probe imagined states for the three neural models. Real endpoint exceedance was 2.8–8.3%. No fixed-probe latent coordinates clipped. Norm exceedance measures radial excursions only, so directional or local off-manifold drift remains unresolved.

The search-breadth diagnostic compares nested, outcome-blind random subsets of the same 510 length-1-to-8 candidates. False goal forecasts as the cap rose from 2 to 510 changed from 5.6% to 38.9%, 11.1% to 61.1%, and 27.8% to 36.1% for TRINITY-S, AEON and AEON-S2-K1. Intermediate caps were nonmonotonic. Full-search mean target scores were 1.00, 0.98 and 0.99, versus 0.25, 0.21 and 0.23 on matched-length ordinary probes. The fixed probes had false-goal forecast rates of 8.3%, 13.9% and 11.1% respectively. This supports optimistic selection as a contributor, alongside model error propagation.

Over all teacher-forced probe steps, the native linear heads scored 84.4%, 68.1% and 79.5%, versus 89.9%, 84.4% and 86.8% for compressed quadratic heads. This compares both feature representations and readout form. The matched-width window results below also favor compressed access on long tasks, so the pilot gives little support to compression loss as the main cause of the observed degradation.

## B — Causal contribution of history

Reset, shuffled and intact conditions use valid observations through the original sensory hooks. The reset condition supplies only the current symbol to a fresh clone of the checkpoint. The shuffle permutes observed two-symbol prefixes among training windows, keeping the real current symbol and target. Testing draws donor prefixes from the training pool, shared within each paired query. Separate readouts and transitions fit under each intervention. The first four arms use training-only PCA to 16 coordinates and identical quadratic readout capacity. Current-only input has effective rank three. The uncompressed arm uses a linear symbol head with symbol-conditioned affine dynamics to keep the full native representation computationally practical.

| Candidate and input | H4 / 32 | H8 / 32 | Lag-2 recall | Temporal / 6 | Switch / 6 |
|---|---:|---:|---:|---:|---:|
| TRINITY-S intact native window | 21 | 16 | 77.8% | 3 | 5 |
| TRINITY-S reset current | 6 | 6 | 27.8% | 0 | 0 |
| TRINITY-S shuffled | 10 | 8 | 16.7% | 0 | 0 |
| TRINITY-S compressed window | 31 | 26 | 100.0% | 3 | 5 |
| TRINITY-S uncompressed native | 32 | 23 | 100.0% | 4 | 6 |
| AEON intact native window | 24 | 16 | 77.8% | 3 | 5 |
| AEON reset current | 6 | 6 | 27.8% | 0 | 0 |
| AEON shuffled | 13 | 9 | 33.3% | 0 | 0 |
| AEON compressed window | 30 | 25 | 100.0% | 2 | 6 |
| AEON uncompressed native | 24 | 11 | 94.4% | 2 | 4 |
| AEON-S2-K1 intact native window | 25 | 18 | 69.4% | 3 | 5 |
| AEON-S2-K1 reset current | 6 | 6 | 27.8% | 0 | 0 |
| AEON-S2-K1 shuffled | 7 | 5 | 22.2% | 0 | 0 |
| AEON-S2-K1 compressed window | 30 | 21 | 100.0% | 4 | 6 |
| AEON-S2-K1 uncompressed native | 26 | 21 | 100.0% | 2 | 6 |
| Explicit history | 31 | 31 | 100.0% | 3 | 6 |
| Linear reservoir | 27 | 23 | 100.0% | 4 | 5 |

The native intact windows gained 10, 10 and 12 H8 successes over reset and solved three temporal pairs each, versus zero after either intervention. Shuffling also removes valid temporal continuity between successive fit windows. The reset contrast provides a separate check. Access to older observations helped these neural representations, and the conventional representations also exploited that history.

## C — Reliable internal imagination

The unchanged baseline scores each nonempty action prefix by its final modal rollout score. The calibrated variant maps the raw terminal score and length to a fitted logistic estimate. The uncertainty variant subtracts a validation-selected multiple of mean path entropy. Branch imagination keeps two weighted symbol histories per action prefix and estimates the successor marginal. It reports probability mass pruned from the beam and distributes discarded terminal mass uniformly in the predictive marginal. Step probabilities use validation-selected temperature scaling. The reliable variant maximizes the calibrated branch goal estimate minus an uncertainty term and action cost. Penalties were chosen from the configured grid on tuning outcomes. Search priority breaks ties by shorter length and then lexicographic actions. The deterministic environment cannot separate model uncertainty from environmental randomness, and beam entropy is a heuristic.

Cells in the next table show reachable successes at H4/H8. Disagreement is measured over all 36 H8 queries and compares a modal goal flag for the baseline, a 0.5-thresholded estimate for calibrated variants, or the last committed forecast for the receding variant. Modal disagreement on the same open-loop queries is also retained in the exports. Random and oracle H4/H8 were 9/9 and 32/32, respectively. Neural greedy H4/H8 results were 22/24, 20/20 and 20/22 in candidate order. History, current and reservoir greedy achieved 22/22, 5/7 and 20/21.

| Candidate | Modal | Calibrated | Entropy penalty | Two branches | Reliable | Receding | H8 disagreement modal → reliable → receding |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRINITY-S | 29/22 | 29/23 | 29/25 | 29/30 | 29/29 | 31/32 | 38.9% → 16.7% → 8.3% |
| AEON | 22/14 | 22/16 | 22/18 | 24/25 | 25/26 | 29/31 | 61.1% → 36.1% → 8.3% |
| AEON-S2-K1 | 25/23 | 25/23 | 27/25 | 28/28 | 27/27 | 31/32 | 36.1% → 25.0% → 8.3% |
| Explicit history | 31/31 | 28/23 | 31/31 | 32/32 | 32/32 | 32/32 | 13.9% → 5.6% → 0.0% |
| Current observation | 6/6 | 7/6 | 8/6 | 5/7 | 5/7 | 20/27 | 55.6% → 19.4% → 66.7% |
| Linear reservoir | 27/23 | 27/21 | 28/22 | 29/30 | 29/30 | 31/32 | 36.1% → 19.4% → 8.3% |

Paired H8 wins/losses/ties for branch versus modal were 9/1/22, 14/3/15 and 8/3/21. TRINITY-S and AEON gained in both splits. AEON-S2-K1 lost one net goal in 82101 and gained six in 82102. Entropy-only search added two successes over calibrated modal search for each neural candidate, all in the first split. The second split retained a zero entropy penalty for TRINITY-S, while AEON and S2 used nonzero settings without a gain on that split. The reliable selector's added cost and penalty terms gained one H8 success for AEON relative to branch alone and lost one each for TRINITY-S and S2. Explicit history and the reservoir kept zero extra penalty and cost in both splits.

| Candidate | H8 fixed-plan Brier raw → calibrated modal | H8 selected-plan Brier raw → reliable | H8 selected-plan NLL raw → reliable | H8 selected-plan ECE raw → reliable |
|---|---:|---:|---:|---:|
| TRINITY-S | 0.066 → 0.080 | 0.387 → 0.144 | 4.347 → 0.451 | 0.387 → 0.228 |
| AEON | 0.144 → 0.139 | 0.587 → 0.214 | 3.698 → 0.605 | 0.588 → 0.183 |
| AEON-S2-K1 | 0.100 → 0.109 | 0.354 → 0.173 | 2.865 → 0.512 | 0.351 → 0.206 |
| Explicit history | 0.117 → 0.098 | 0.139 → 0.033 | 2.878 → 0.102 | 0.139 → 0.074 |
| Current observation | 0.163 → 0.140 | 0.176 → 0.165 | 0.539 → 0.515 | 0.182 → 0.094 |
| Linear reservoir | 0.134 → 0.117 | 0.358 → 0.123 | 3.294 → 0.391 | 0.355 → 0.188 |

The baseline values diagnose the original scores as probability forecasts. The selected-plan comparison changes the decisions as well as the scoring rule. Fixed-plan scores isolate terminal calibration and show mixed neural effects. Separately, temperature scaling lowered teacher-forced NLL from 0.863 to 0.765, 1.086 to 0.908 and 1.035 to 0.883, but raised teacher-forced Brier and ECE for all three candidates. Calibration improved specific measures, with no uniform reliability gain across score metrics.

## D — Adaptive execution and cost

The adaptive planner uses the reliable scorer with the remaining action budget, executes one action, updates its state with the genuine observation and stops on a witnessed goal. The open-loop planner executes the full chosen sequence and judges success at the terminal step. Separately checking whether the open-loop sequence ever visited the goal distinguishes the gain from early stopping alone. At H8, receding recovered 3/3, 5/6 and 5/5 neural open-loop reachable failures. After excluding sequences that visited the goal before failing at the endpoint, it recovered 2/2, 4/5 and 4/4 across the three candidates. It recovered 3/3, 7/8 and 6/6 reachable cases in which its own first-step forecast was wrong at least once. The current-symbol control also climbed from 7 to 27 H8 successes under real feedback.

| Method | H8 ms modal / branch-reliable / receding | H8 replans and feedback observations per query | H8 receding candidates / state evaluations | H2 temporal / switch pairs, reliable → receding |
|---|---:|---:|---:|---:|
| TRINITY-S | 2.64 / 5.08 / 10.16 | 3.00 | 782 / 1,559 | 3 and 6 → 5 and 6 |
| AEON | 1.99 / 3.57 / 7.98 | 3.17 | 798 / 1,591 | 2 and 4 → 4 and 5 |
| AEON-S2-K1 | 2.60 / 5.36 / 10.56 | 3.17 | 811 / 1,617 | 1 and 4 → 2 and 4 |
| Explicit history | 0.78 / 1.98 / 4.05 | 2.69 | 764 / 1,523 | 3 and 6 → 5 and 6 |
| Current observation | 0.60 / 1.63 / 4.97 | 4.83 | 895 / 1,781 | 0 and 0 → 0 and 0 |
| Linear reservoir | 1.94 / 3.57 / 8.80 | 3.69 | 850 / 1,693 | 4 and 4 → 5 and 4 |

Temporal and switch columns give two counts, each out of six. Open loop had one planning call and zero feedback observations. At H8, it evaluated 510 action prefixes, with 510 modal or 1,018 branched state evaluations. Neural receding execution added 9.91–12.12 ms per query for observations and state updates, separate from search and initial warm-up. Calibration and penalty tuning took 1.26–1.48 seconds per neural fit and 0.19–0.32 seconds per control fit. The cost of receiving additional observations is part of the adaptive result.

## E — Task sample efficiency

Each budget nests the previous episodes and uses identical evaluation scenarios. Entries show H8 reachable successes out of 32, with mean H8 fixed-action symbol accuracy in parentheses.

| Method | 72 transitions | 144 | 288 | 576 |
|---|---:|---:|---:|---:|
| TRINITY-S | 14 (38.9%) | 17 (53.8%) | 22 (76.0%) | 31 (84.7%) |
| AEON | 15 (28.5%) | 19 (56.2%) | 14 (59.7%) | 28 (49.7%) |
| AEON-S2-K1 | 12 (44.1%) | 22 (46.5%) | 23 (68.8%) | 25 (66.3%) |
| Explicit history | 20 (44.4%) | 22 (57.3%) | 31 (73.3%) | 32 (94.8%) |
| Current observation | 4 (28.8%) | 3 (23.6%) | 6 (25.7%) | 2 (21.9%) |
| Linear reservoir | 14 (39.6%) | 16 (60.1%) | 23 (64.6%) | 27 (58.3%) |

At 576 transitions, mean neural feature collection took 2.05, 2.18 and 2.46 seconds per split, and the corresponding ridge fits took 11.9, 4.8 and 11.7 ms. Explicit history achieved the strongest H8 success at that budget, with a fit time under 1 ms. Additional task experience improved the three neural endpoints relative to 72 transitions, with nonmonotonic goal and prediction measures along the way. The frozen developmental histories add unequal prior experience, so the curves describe only newly supplied task experience.

## Verdicts and milestones

| Proposed improvement | Classification | Result |
|---|---|---|
| Identify the dominant long-rollout failure modes | Passed in the pilot | Teacher forcing and true-symbol feedback implicate autoregressive error accumulation. Increasing search breadth exposed optimistic selection, especially for AEON. |
| Use native temporal information | Passed in the pilot | Intact history beat reset and shuffled input for all three candidates. |
| Improve outcome calibration | Partially passed | Selected-plan scores improved and teacher NLL fell. Fixed-plan and teacher calibration metrics disagreed, and goal attainment barely changed with calibration alone. |
| Use an explicit uncertainty penalty | Partially passed | Each neural method gained two H8 goals over calibrated modal search on one split, with no gain on the other. |
| Preserve competing futures by branching | Passed in the pilot | H8 actual wins improved on all three architectures and several controls. Branching reduced the long-horizon loss, and its best conventional control still led. |
| Improve branch choices with added reliability penalties and cost | Failed as a general improvement in this pilot | Reliable versus branch-only H8 changes were −1, +1 and −1 goals for TRINITY-S, AEON and S2. |
| Recover with receding-horizon execution | Passed in the pilot | All three neural methods gained H8 successes on both splits with real feedback. The same strategy helped conventional controls. |
| Establish a task sample-efficiency advantage | Inconclusive | More task data helped neural goal attainment at the endpoints. Explicit history remained competitive or stronger and the project lacks matched developmental budgets. |
| Establish an advantage attributable to a neural architecture | Inconclusive | Native history helps within each candidate, but controls with history match or exceed the best results. One checkpoint per architecture limits inference. |

The reliable open-loop model met the H8 85% target for TRINITY-S only. Branch-only also met it for AEON-S2-K1. All three reliable models met the at-most-five-point H4-to-H8 degradation target, but none met 15% H8 disagreement by the calibrated threshold. All receding neural models met these three targets using last-committed-step disagreement. Only TRINITY-S met the neural temporal and objective-switch targets together, with 5/6 and 6/6 pairs under receding execution. Explicit history reached the same pair counts and 32/32 H8 goals with receding execution. Checkpoint integrity passed for every candidate.

The experimental unit for architecture comparisons is the checkpoint, with one observed individual per candidate. Scenario groups reuse histories and task splits share one deterministic rule. Paired counts and split-level differences are descriptive. Confidence intervals about neural populations would require independent checkpoints, and intervals over repeated scenario rows would overstate precision. The best open-loop intervention to replicate is two-branch imagination with explicit history and the reservoir as matched controls. A follow-up can compare search-aware calibration with fixed-plan calibration and test additional trusted independent checkpoints.

## Integrity, commands and artifacts

The original file SHA-256 fingerprints, frozen parent states, protected learned weights, fitted task readouts, and calibration digests matched before and after evaluation. The experiment preserved the existing Python 3.14.10 and NumPy 2.5.5 environment. All 17 COGNITION-0002 and SOPHIA tests passed, including archive replay, separation of validation contexts, deadline persistence, checkpoint pinning, and trace-to-query consistency.

The initial 59.94-second execution was kept as a preliminary run. The final execution changed the history shuffle to a permutation of real donor prefixes, added a matched fixed-plan calibration assessment and checked the open-loop prefix stopping counterfactual. Both executions used the same command, baseline, task splits and model settings.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python experiments/COGNITION-0003/experiment.py

env GENESIS_SOPHIA_RUN=experiments/COGNITION-0003/results/20261217-015723-704890 \
  GENESIS_COGNITION_0002_RUN=experiments/COGNITION-0002/results/20261217-004836-151199 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m unittest discover -s tests -p 'test_cognition_*.py' -v
```

Modified project files are `GENESIS_CONTEXT.md` and the reserved `experiments/COGNITION-0003/{experiment.py,config.json,report.md}`. New implementation files are `src/cognition/reliability.py`, `experiments/COGNITION-0003/models.py`, and `experiments/COGNITION-0003/protocol.py`. New documentation and validation files are `experiments/COGNITION-0003/{telemetry.md,replication.json}` and `tests/test_cognition_0003.py`.

Both result directories, `results/20261217-015723-704890/` (final) and `results/20261217-015448-645755/` (preliminary), contain `config.json`, `decision.json`, `summary.csv`, `diagnostics.csv`, `ablations.csv`, `calibration.csv`, `learning_curves.csv`, `queries.csv`, `paired_comparisons.csv`, and `integrity.csv`. Each contains `demos/82101-basic-00-0-h2.json`, `demos/82101-temporal-00-0-h2.json` and `demos/82102-temporal-00-0-h2.json`. The final run adds `demos/82101-switch-00-0-h4.json`. The matches include reachable failures and successes. The [telemetry format](telemetry.md) documents which data come from genuine native observation replays and which estimates come from the learned rollout.
