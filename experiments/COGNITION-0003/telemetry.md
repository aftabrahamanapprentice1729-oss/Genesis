# SOPHIA planning trace format

Version `genesis.cognition.planning/2`. This format carries forward the genuine observation-event payload from [COGNITION-0002](../COGNITION-0002/telemetry.md) and adds a list of planning calls, model-derived uncertainty, terminal calibration and committed-action forecasts. Read `decision.json` for the trace index.

| Field | Meaning |
|---|---|
| `experiment`, `scenario`, `scenario_group`, `task_seed`, `condition` | Experiment and matched fixture identifiers. |
| `history`, `goal`, `actions`, `horizon` | Initial real symbols, target terminal symbol, available actions and maximum action budget. Both action IDs and all symbol indices retain their LOGOS meaning. |
| `runs[].method`, `variant`, `checkpoint_fingerprint` | Native candidate or conventional control, planning method and original checkpoint SHA-256 when applicable. |
| `initial_observations` | The version-1 event payload replayed on the frozen checkpoint, containing real oscillator endpoints, associative routing, RATE activity, and ADAM spike events wherever the actual component stepped. Missing measurements carry an explicit reason. |
| `planning_calls[]` | One complete search for open-loop execution, or one search per committed action for receding execution. The latter includes `step`, `executed_action`, `real_observation` and `prediction_error`. |
| `planning_calls[].selection` | Selected action sequence, estimated terminal goal score, uncertainty, objective and predicted symbols. The rule maximizes the stated objective, then breaks ties by shorter length and lexicographic actions. |
| `planning_calls[].candidates[]` | Every evaluated action sequence, including rejected alternatives. `trajectory` stores model outcome scores, modal symbols and the retained mass at each prefix. In the branched variant its symbols are marginal modes and can differ from an individual retained hypothesis. |
| `terminal_goal_score`, `calibrated_goal_score`, `uncertainty`, `retained_mass` | Raw model target score, logistic estimate fitted on calibration trajectories, normalized path entropy with a discarded-mass term for branch search, and probability mass retained by the two-path beam. The baseline has a null calibrated score. Uncertainty is a model-derived heuristic rather than a confidence interval. |
| `penalty`, `action_cost`, `objective` | Validation-selected weights and goal estimate minus uncertainty and action costs. No costs are learned from evaluation outcomes. |
| `execution` | Executed actions, actual observations and recorded native states from replay. `predicted` aligns with the final open-loop plan or the first-step prediction of each online replan. `prediction_error_per_step` compares this vector to actual symbols. |
| `outcome` and `cost` | Actual terminal success, bounded reachability, disagreement, recovery from open-loop failure, number of observations given back to the planner, candidate and state evaluations and measured runtime. |

The native event attachments are real observations and executions. Generated futures contain model trajectories and have an explicit unavailable status for native activity. For open-loop comparisons, execution observations are recorded after plan selection and provide zero planning feedback. Online trials pass each real observation to the live encoder before the next plan. The outcome replay is checked against `queries.csv` before export.
