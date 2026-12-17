# COGNITION-0002 — The Thought Experiment

**Verdict: Partially passed.** The checkpoint-backed pilot completed 1,728 of 1,728 queries in 13.70 seconds. All three neural planners reached goals using models fitted before the goals were supplied. At horizon 4, TRINITY-S, AEON and AEON-S2-K1 reached 29, 22 and 25 of 32 reachable goals, respectively. The explicit-history planner reached 31. TRINITY-S solved both goals in all six horizon-2 objective-switch pairs. All three neural planners missed some temporal pairs that required opposite actions from the same latest observations.

## Mechanism and protocol

The deterministic world emits four symbols and accepts two actions. Given the reset or retained observation triple ((x_{t-2},x_{t-1},x_t)), it returns

[
x_{t+1}=(x_t+x_{t-2}+1+a_t(1+(x_{t-1}mod 2)))mod 4.
]

The episode starts with three reset observations. Each subsequent symbol is produced by applying the selected action in the world. Experimental models learn from observed symbols and actions. The scenario designer and oracle use the true rule for reachability and matched fixtures. The initial histories encode past symbols. The neural sensory stream receives symbols, and observed actions condition the fitted transition heads. Learned search accepts only the fitted model, its initial representation, a goal and an action budget. Actual environment execution occurs after plan selection and supplies the outcome label.

Each task split used 12 episodes of 27 symbols, giving 324 sensory presentations and 288 fitted transitions per candidate. Training seeds 82001 and 82002 covered 103 and 115 of 128 possible history/action keys. Evaluation scenario seeds 82101 and 82102 each supplied 18 queries at horizons 1, 2, 4 and 8. The symbol-to-sensory permutation seed was 701 throughout. Training and evaluation share the world rule and can revisit the same histories. Goals and complete evaluation queries are excluded from fitting.

- **Basic** supplies four one-step, four shortest-three-step and four horizon-8-unreachable goal queries across the two splits.
- **Temporal** supplies six pairs with the same latest two symbols and goal, differing only at lag 2. Each member has a two-step solution and requires the opposite first action at horizon 2.
- **Switch** supplies six pairs starting in the same context with different terminal goals. Each goal requires a different first action at horizon 2, and at least one goal in each pair needs two steps. Each fitted method answers both goals from one prepared initial state.

For LOGOS, the frozen sensory stream returns a native vector (n_t) and compressed oscillator vector (p_t). The lag-2 ridge head reads (n_t). The planner uses (z_t=(p_t-mu)/sigma), quadratic features of (z_t), and the ridge head for action (a). It floors the four raw scores at (10^{-6}), normalizes their sum to one, and takes the modal symbol (hat x). The latent transition is the fitted symbol-conditioned affine update (z_{t+1}=operatorname{clip}([z_t,1]W_{hat x},-8,8)). Imagined steps consume the predicted mode and model state. A separate fixed-action probe measures multistep prediction with identical actions across methods, regardless of each method's goal search.

Exhaustive search enumerates all nonempty action sequences up to the horizon, sharing transition calculations for common prefixes. It maximizes the last step's goal score, breaks ties by shorter length, then uses lexicographic action order. Greedy methods compare the two next-action scores at each imagined state and stop at a modal goal or the horizon. Random samples uniformly from the same bounded sequence set. The learned history control uses empirical successor frequencies from triples, falling back to the observed current-symbol/action distribution for unseen keys. The current-symbol control uses that distribution alone. Both use a uniform distribution for an unseen current-symbol/action key. The oracle uses one-hot scores from the true transitions and establishes the upper bound at each horizon.

### Checkpoint-backed candidates

| Candidate | Native architecture and developmental history | Native / planning dimensions | Fitted planning coefficients | Recall coefficients | Mean fit time per task split |
|---|---|---:|---:|---:|---:|
| TRINITY-S | Canonical TRINITY SYNAPSE reference, brain seed 172, 1,200-event synthetic calibration and fresh serial RATE/context stream into CHRONOS and EQUINOX | 128 / 24 | 5,000 | 516 | 1.084 s |
| AEON | Reproduced AEON juvenile, brain seed 46, world 47000, 600 developmental steps, parallel CHRONOS/EQUINOX/RATE and native integration | 64 / 16 | 2,312 | 260 | 1.176 s |
| AEON-S2-K1 | S2 reference juvenile, brain seed 46, world 47000, serial contextual processing and S2 fusion, one presentation | 128 / 24 | 5,000 | 516 | 1.254 s |
| Explicit history | Learned count model, three-symbol context and fallback table | Three symbols | 544 count cells | Direct lookup | <0.001 s |
| Current observation | Learned count model, one-symbol context | One symbol | 32 count cells | Unavailable | <0.001 s |

The LOGOS fit also builds native one-step prediction heads, excluded from goal search. Their coefficient counts are 1,032, 520 and 1,032 in table order. The fitted normalization arrays contain 2,112, 1,024 and 2,112 scalars. These totals describe task-fitted LOGOS readouts and transitions. Native checkpoint architectures and developmental experience vary. Each architecture contributes one checkpointed individual, reused across the two task splits. Brain seed 46 refers to distinct architecture/configuration checkpoints.

## Results

### Actual goal attainment

Counts include only queries where the oracle found a solution within the specified horizon. The remaining queries were unreachable within the horizon and had zero successes for every method. Overall there were 100 reachable and 44 unreachable queries per method across horizons. The four zero-reachability basic goals at horizon 8 also appear at shorter horizons.

| Method | H1 / 8 | H2 / 28 | H4 / 32 | H8 / 32 | Pooled / 100 | H2 temporal pairs / 6 | H2 switch pairs / 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRINITY-S | 8 | 22 | 29 | 22 | 81 | 2 | 6 |
| AEON | 7 | 18 | 22 | 14 | 61 | 1 | 3 |
| AEON-S2-K1 | 8 | 23 | 25 | 23 | 79 | 3 | 4 |
| TRINITY-S greedy | 8 | 13 | 22 | 24 | 67 | 0 | 0 |
| AEON greedy | 7 | 14 | 20 | 20 | 61 | 0 | 1 |
| AEON-S2-K1 greedy | 8 | 15 | 20 | 22 | 65 | 1 | 1 |
| Explicit history | 8 | 25 | 31 | 31 | 95 | 3 | 6 |
| Explicit history greedy | 8 | 16 | 22 | 22 | 68 | 1 | 1 |
| Current observation | 4 | 6 | 6 | 6 | 22 | 0 | 0 |
| Current observation greedy | 4 | 5 | 5 | 7 | 21 | 0 | 0 |
| Random | 4 | 6 | 6 | 11 | 27 | 1 | 0 |
| Oracle | 8 | 28 | 32 | 32 | 100 | 6 | 6 |

A pair counts only when both members succeeded. All successful horizon-2 temporal and switching pairs had opposite first actions. On the four basic shortest-three-step queries at horizon 4, TRINITY-S, AEON and AEON-S2-K1 succeeded on 4, 2 and 3 respectively. Explicit history and oracle each succeeded on all four. Random succeeded on one and current observation on zero.

### Prediction and cost

Horizon 4 metrics below average over all 36 queries per method, including unreachable goals. Forecast success is the fraction whose terminal modal symbol equals the objective. Disagreement is the fraction with different predicted and actual success flags. Probe accuracy uses all four predictions of the fixed-probe rollout. Mean length, count and runtime pool the 144 queries per method over the four horizons.

| Method | Forecast success | Disagreement | H4 probe accuracy | Lag-2 recall | Mean plan length | Mean candidates | Mean search ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRINITY-S | 100.0% | 19.4% | 81.3% | 97.2% | 3.34 | 137 | 11.46 |
| AEON | 100.0% | 38.9% | 60.4% | 88.9% | 3.24 | 137 | 10.96 |
| AEON-S2-K1 | 100.0% | 30.6% | 70.8% | 94.4% | 3.29 | 137 | 11.13 |
| TRINITY-S greedy | 86.1% | 25.0% | 81.3% | 97.2% | 2.01 | 4.01 | 0.37 |
| AEON greedy | 91.7% | 36.1% | 60.4% | 88.9% | 1.88 | 3.75 | 0.33 |
| AEON-S2-K1 greedy | 83.3% | 33.3% | 70.8% | 94.4% | 1.97 | 3.93 | 0.35 |
| Explicit history | 100.0% | 13.9% | 77.8% | 100.0% | 1.68 | 137 | 1.33 |
| Explicit history greedy | 91.7% | 30.6% | 77.8% | 100.0% | 1.87 | 3.74 | 0.05 |
| Current observation | 55.6% | 55.6% | 26.4% | — | 1.60 | 137 | 0.90 |
| Current observation greedy | 55.6% | 52.8% | 26.4% | — | 2.38 | 4.75 | 0.05 |
| Random | — | — | — | — | 3.22 | 1 | 0.03 |
| Oracle | 88.9% | 0.0% | 100.0% | — | 1.53 | 137 | 0.43 |

Time includes building the trajectory tree and choosing a plan. The full tree cost is attributed to each goal for a per-query estimate, even when goals share the tree in the actual run. Fit time includes loading the checkpoint. Search time excludes sensory warm-up, the fixed-action probe, actual execution and trace writing. At horizons 1, 2, 4 and 8, exhaustive search evaluates 2, 6, 30 and 510 nonempty candidate trajectories. Horizon 8 increased forecast error and reduced achieved goals for each neural exhaustive planner relative to its horizon-4 result. AEON's disagreement rose from 38.9% to 61.1%.

### Matched differences

Cells show percentage-point difference in success on the same 32 reachable horizon-4 queries, followed by wins/losses/ties. These are paired descriptive comparisons. Full records include all horizons, both task splits and per-query forecast, accuracy and cost differences.

| Exhaustive method | Own greedy | Random | Current observation | Explicit history | Oracle |
|---|---:|---:|---:|---:|---:|
| TRINITY-S | +21.9 (9/2/21) | +71.9 (23/0/9) | +71.9 (24/1/7) | −6.3 (0/2/30) | −9.4 (0/3/29) |
| AEON | +6.3 (4/2/26) | +50.0 (17/1/14) | +50.0 (16/0/16) | −28.1 (0/9/23) | −31.3 (0/10/22) |
| AEON-S2-K1 | +15.6 (10/5/17) | +59.4 (21/2/9) | +59.4 (21/2/9) | −18.8 (1/7/24) | −21.9 (0/7/25) |

TRINITY-S exceeded explicit history by 3.5 percentage points on the horizon-4 fixed-action probe, while explicit history won more goal queries. The neural planners' advantage over the current-only control is consistent with useful temporal information. The explicit-history planner improved substantially on the same control with a smaller and faster learned model.

## Objective assessment

| Objective | Classification | Evidence |
|---|---|---|
| Acquire action-dependent knowledge from observations and actions | Passed in the pilot | All supported neural fits used the same 288 transitions per task split. All three achieved higher horizon-4 fixed-action prediction accuracy than the current-symbol model. |
| Retain relevant prior events | Passed in the pilot | The neural lag-2 readouts recovered 32–35 of 36 held-out reset prompts. The explicit-history lookup recovered 36. |
| Receive a new goal after fitting | Passed | Fits consumed observed episode symbols and actions. Each goal entered search after fitting and prompt observation. |
| Generate and score alternative futures | Passed | Learned transition models supplied action-dependent modal trajectories, and exhaustive search scored every bounded candidate. |
| Select and execute appropriate plans | Partially passed | All neural methods solved some mandatory multistep cases. At horizon 4 the neural exhaustive methods missed 3, 10 and 7 reachable goals in table order. |
| Compare imagined and actual outcomes | Passed | All queries recorded execution and reachability. Prediction-capable methods also recorded terminal disagreement and multistep prediction accuracy. |
| Use temporal context when current input is ambiguous | Partially passed | Neural exhaustive methods solved both members of 1–3 of six opposite-action pairs. Current-only search solved zero complete pairs. |
| Switch objectives with frozen weights | Partially passed | TRINITY-S, AEON and AEON-S2-K1 solved both goals in 6, 3 and 4 of six pairs with the same prepared neural state. All fitted and protected-weight digests remained fixed. |
| Show planning superiority over explicit history | Failed in this pilot | Explicit history reached 95 of 100 reachable queries pooled across horizons. The neural planners reached 61–81. |
| Establish a general architecture ranking | Inconclusive | One individual per architecture, two task splits, different latent capacity and developmental histories. |

The search and objective scoring are externally implemented, so these results establish bounded functional planning behavior for the combined system. The experiment had no measure of subjective experience or general intelligence.

## Limits and next experiment

The environment is small, clean and deterministic. The initial three-symbol history is seeded at reset, with training and evaluation drawn from the same transition rule. Evaluation deliberately enriches ambiguous and multistep cases, so pooled rates depend on the chosen scenario mix. The observed task splits share the same three checkpoints and may share contexts. No uncertainty intervals or independent neural replication are claimed. The fitted latent transition follows a single modal symbol, and exhaustive scoring can favor overconfident long rollouts. The pilot used one experience budget, so it measures performance after 288 transitions per split without estimating how much experience is necessary.

Run a preregistered independent-brain replication using matched goal queries and multiple training budgets. Pair the existing planners with a neural ablation that presents only the current symbol to a reset stream. This would test the causal contribution of recurrent history more directly. Report paired horizon-wise differences against the explicit-history model and track whether increasing model confidence predicts better execution at longer horizons.

## Integrity and validation

All three checkpoint file SHA-256 fingerprints matched the recorded COGNITION-0001 fingerprints before the pilot and after completion. The parent state, protected native weights, and fitted LOGOS parameters matched before and after evaluation. Learned planning left the full live neural state unchanged while goals changed. Both pilot iterations agreed on all 1,728 query records after excluding runtime. This pilot retained the same settings across both completed runs and added paired and unreachable demos to the final export. The final run used Python 3.14.10 and NumPy 2.5.5 from the existing virtual environment. All nine targeted tests passed, including an explicit deadline interruption check and validation of trace records against query outcomes.

The bounded pilot command was run twice after correcting an argument error in the initial attempts. The final command and export-aware tests were:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python experiments/COGNITION-0002/experiment.py

env GENESIS_COGNITION_0002_RUN=experiments/COGNITION-0002/results/20261217-004836-151199 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m unittest discover -s tests -p test_cognition_0002.py -v
```

## Files delivered

Modified reserved files and context:

- `GENESIS_CONTEXT.md`
- `experiments/COGNITION-0002/config.json`
- `experiments/COGNITION-0002/experiment.py`
- `experiments/COGNITION-0002/report.md`

New implementation, documentation and tests:

- `src/cognition/planning.py`
- `experiments/COGNITION-0002/world.py`
- `experiments/COGNITION-0002/metrics.py`
- `experiments/COGNITION-0002/telemetry.py`
- `experiments/COGNITION-0002/telemetry.md`
- `tests/test_cognition_0002.py`

Under [results/20261217-004836-151199](results/20261217-004836-151199/):

- `config.json` preserves the run settings.
- `decision.json` records completion, timing, checkpoint fingerprints and trace index.
- `summary.csv` contains 192 method, condition and horizon summaries.
- `queries.csv` contains 1,728 per-query evaluations.
- `paired_comparisons.csv` contains 3,168 matched candidate/control differences.
- `scenario_pairs.csv` contains 576 temporal and switching pair evaluations.
- `fits.csv` contains 10 training and integrity records.
- `demos/82101-basic-00-0-h2.json`
- `demos/82101-basic-04-0-h4.json`
- `demos/82101-switch-00-0-h2.json`
- `demos/82101-switch-00-1-h2.json`
- `demos/82101-temporal-02-0-h2.json`
- `demos/82101-temporal-02-1-h2.json`

Each demo compares all 12 methods. The set includes basic success, an unreachable target, both sides of a successful goal switch, and a reachable temporal query where all learned methods failed. AEON traces contain recorded ADAM spike events and both AEON candidates expose association cues. The standalone path reports unavailable spikes alongside real RATE and oscillator measurements.

### Earlier run records

The run directories `results/20261217-004612-029756/`, `results/20261217-004617-785931/` and `results/20261217-004621-191962/` each contain `config.json`, `decision.json`, `summary.csv`, `queries.csv`, `paired_comparisons.csv`, `scenario_pairs.csv` and `fits.csv`. The first two decisions record initialization errors before the first query. The third is the preliminary pilot used for deterministic replay comparison. Its three additional files are `demos/82101-basic-00-0-h2.json`, `demos/82101-switch-00-0-h2.json` and `demos/82101-temporal-02-1-h2.json`. All numerical tables above use the final run alone.
