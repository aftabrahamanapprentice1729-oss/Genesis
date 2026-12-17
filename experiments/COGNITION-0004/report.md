# COGNITION-0004 — NOESIS

**Verdict — Partially passed.** Every neural candidate solved unfamiliar compositions with learned dynamics. Delayed native recall failed the primary criterion, and the explicit-history and learned relational controls solved every reachable composition. A separate diagnostic stored an accurate cue-time neural readout and restored all three candidates to 18/18 unfamiliar solutions. Generated replay yielded one additional success for TRINITY-S, no gain for either AEON candidate, and substantially less benefit than matched additional real experience.

The final run completed all nine stage/world blocks in **49.67 seconds** against a 240-second limit. It recorded 5,734 execution queries, 648 inference records, 11,974 matched comparison rows and four checked demonstration traces. The original checkpoints, fitted readouts, learned dynamics and validation calibrators passed the integrity checks.

## Prior evidence and design

COGNITION-0001 established frozen-core readouts, COGNITION-0002 compared predicted and actual plans, and SOPHIA established useful temporal information on its specific task and gains from branching and observation feedback. SOPHIA's history control reached 32/32 at H8 under branch planning. MEMORIA-0002 showed strong learned bit reconstruction but weaker identity under overlapping memories. MEMORIA-0003 and 0003B showed that stability and recurrence scheduling changed storage and retrieval. SYNAPSE and DREAM-0003C established readout sensitivity. DREAM-0003D and DREAM-0004/4B separated direct latent generation, replay, extra real experience and calibration. NOESIS reuses these mechanisms where applicable, and tests them on a different world with an explicit split of ordered object relationships.

The relay workbench has 12 objects. A temporary cue identifies one of two modes, and each of two actions changes the active object according to the mode and current object. The four underlying maps are directed cycles with different seeded object orders. Training provides observations of actions and resulting objects. The native sensor sees each event as three ordinary LOGOS symbols encoding its role and payload. The checkpoint is cloned for inference. The next object can be observed after each committed action in the feedback condition. Objectives enter the external search after the task models have been fitted.

The two graph worlds use seeds 94001 and 94004, the first two seeds in the construction check that supplied every required paired and depth stratum. Before learning, each world assigns three roots each to compound training, calibration, the main test and fresh offline evaluation. Each training set comprises all 48 individual mode/object/action transitions plus 12 two-action, same-action episodes, for 72 observed transitions. The training root restriction applies to compound episodes. A familiar test uses the same action twice from a different root. An unseen depth-2 test requires two different actions, and every depth-3 and depth-4 test requires at least that many transitions. No complete evaluation solution appears among the training episodes. Planning is scored on reachable goals with the given action budget. Depth denotes the shortest valid plan, and valid plans can be nonunique.

There are 24 main composition queries, including 6 familiar and 6 at each of three unseen depths, plus 32 delayed memory queries and six paired objective switches. The controlled memory pairs share the source, goal and entire post-cue observation sequence, and require opposite first actions at the two-action limit. Delays are 2, 4, 8 and 16 semantic events, or 6–48 native symbol presentations between the cue and source. The readout training corpus has 192 balanced cue prompts per candidate, with constant filler tokens and two crossed filler identities. Test prompts alternate those same filler identities, while validation reverses their order and uses separate root contexts. The latest object reader is fitted on the 12 distinct object codes separately. The training of the readout and learning of environmental relations are distinct sources of experience.

The fixed-action inference evaluator gave each test context one solving action word and one non-solving word in randomized order, with the objective withheld from the predictor. It also supplied a one-edge probe. The simulator provided labels for these probes and for calibration on 32 independently generated action sequences per world at the validation roots. The candidate search API receives a learned belief, learned transitions, an objective and a budget. The isolated oracle evaluates the true transition rule and all candidates under its budget, and is excluded from the learned fit.

## Mechanisms and controls

Standardized LOGOS ridge heads estimate the earlier mode from the full native endpoint and the current object from a fresh read of its three-digit event. The transition learner uses one-hot source and joint mode/source features, with a separate fitted ridge matrix per action. The relational control uses empirical mode/action edges bound to explicit object IDs, with current-object pooled counts as a fallback. The history control retains the actual cue token from the complete observation list and uses the same ridge dynamics as the neural candidates. The current control keeps only the latest object and uses equal mode weights. The reservoir runs a fixed 24-dimensional linear recurrence with three decay scales over exactly the same tokens. Random draws from nonempty bounded action sequences.

The search propagates the joint belief over mode and active object. For action (a), it updates (b'(m,j)=sum_i b(m,i)T_a(m,i,j)) and scores a prefix by the resulting target-object marginal. It exhaustively searches action prefixes, maximizes the learned terminal target score, and breaks ties by shortest length then lexicographic order. Greedy chooses just the next action by the same target score. The receding planner uses the same fitted matrices, executes one action and conditions the propagated belief on the subsequent observed object. The neural feedback decoder reads that object with a fresh one-event stream. Receding execution stops when the object reader recognizes the goal. Both execution policies get the same maximum action budget in each paired planning test. Non-switch planning evaluations allow one action of slack beyond the shortest path. The separate composition table uses the shortest budget.

Belief propagation keeps all object branches, avoiding re-encoding model predictions as genuine native observations. The planner is external. The transition probabilities come from observed samples and the held-out trajectories are their composition, rather than an externally supplied rule for predicting the next object. The validation fit applies SOPHIA's logistic map to terminal score and length for reporting only. The estimated trajectory uncertainty is normalized terminal entropy. Neither quantity controls the reference action ranking. The neural contribution in this design is perceptual and contextual state estimation.

| Candidate | Native cue width | Cue / object coefficients | Transition coefficients or count cells | Prior development |
|---|---:|---:|---:|---|
| TRINITY-S | 128 | 258 / 1,548 | 888 | Canonical serial RATE/context, CHRONOS and EQUINOX, brain seed 172, 1,200-event SYNAPSE calibration |
| AEON | 64 | 130 / 780 | 888 | Parallel integrated state, juvenile brain seed 46, development world 47000 |
| AEON-S2-K1 | 128 | 258 / 1,548 | 888 | Serial context and K1 native fusion, juvenile brain seed 46, development world 47000 |
| Explicit history | Observed event list | Direct cue and object reading | 888 | Task observations |
| Current observation | Latest event | Direct object reading | 888 | Task observations |
| Linear reservoir | 24 | 50 / 300 | 888 | Fixed random recurrent weights |
| Relational | Observed cue and object IDs | Direct cue and object reading | 576 | Task observations |

A GRU was deferred. The fixed reservoir supplied a conventional recurrent comparison with the existing NumPy dependency. There are two independent workbench worlds and one trained checkpoint per architecture, not two independent brains. Earlier AEON experiments contain alternate juvenile checkpoints. The available S2-K5 is a different configuration, and the other common-controller checkpoints do not establish a balanced set of independently seeded developmental matches. The [replication configuration](replication.json) records a balanced roster and fresh task splits for a future run.

## A — Delayed contextual memory

The table gives terminal successes out of 8 at each delay. Each delay has four opposite-action pairs across the two worlds. Cue recall for all three full native candidates and the reservoir was exactly 4/8 at each delay. Explicit history and the relational control retrieved 8/8. Random supplies no memory prediction, and oracle mode is privileged.

| Method | Delay 2 | Delay 4 | Delay 8 | Delay 16 | Both members solved / 16 |
|---|---:|---:|---:|---:|---:|
| TRINITY-S | 4 | 4 | 4 | 4 | 0 |
| AEON | 4 | 5 | 4 | 4 | 1 |
| AEON-S2-K1 | 4 | 4 | 4 | 4 | 0 |
| Explicit history | 8 | 8 | 8 | 8 | 16 |
| Current observation | 4 | 4 | 4 | 4 | 0 |
| Linear reservoir | 4 | 4 | 4 | 4 | 0 |
| Relational | 8 | 8 | 8 | 8 | 16 |
| Random | 0 | 1 | 0 | 2 | 0 |
| Oracle | 8 | 8 | 8 | 8 | 16 |

Reset and shuffled-history readouts each scored 50% cue recall and 16/32 goals for all three architectures. The shuffle permutes actual cue histories within matched source, delay and filler training blocks and shares an outcome-blind donor between test counterparts. The CHRONOS-only and EQUINOX-only probes change the learned readout inputs, while the native pathways still execute normally. S2-K1's CHRONOS probe performed best at 20/32 recall and 20/32 goals, with both members solved in four pairs. Its compressed oscillator probe also recalled 20/32 modes but solved 17/32 goals. AEON compressed recall reached 18/32, with 16/32 goals. The other CHRONOS and EQUINOX readouts stayed at 16/32 goals.

Two exploratory diagnostics separate perception from delayed retention. Reusing the training filler format gave native goal success of 21/32, 17/32 and 20/32 and cue recall of 21/32, 20/32 and 19/32. The reservoir reached 32/32 under that format. A two-example cue-time ridge probe with an explicit external cache gave all three neural candidates and the reservoir 32/32 memory goals and 18/18 unseen composition goals. This demonstrates a usable initial neural cue and a large gain from storing it explicitly. The cache result supplies no evidence of native delayed retention. The original primary cutoff remained 65% recall and a 15-point margin over both disrupted histories in recall and downstream success.

## B and C — Inference and compositional generalization

| Method | Atomic inference / 24 | Unseen inference endpoints / 36 | Familiar goals / 6 | Unseen depth 2 / 6 | Depth 3 / 6 | Depth 4 / 6 | Unseen goals / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRINITY-S | 15 | 15 | 4 | 2 | 3 | 3 | 8 |
| AEON | 18 | 21 | 6 | 4 | 4 | 2 | 10 |
| AEON-S2-K1 | 18 | 20 | 6 | 4 | 4 | 3 | 11 |
| Explicit history | 24 | 36 | 6 | 6 | 6 | 6 | 18 |
| Current observation | 19 | 20 | 5 | 4 | 3 | 1 | 8 |
| Linear reservoir | 20 | 23 | 2 | 4 | 4 | 3 | 11 |
| Relational | 24 | 36 | 6 | 6 | 6 | 6 | 18 |
| Random | — | — | 0 | 0 | 2 | 2 | 4 |
| Oracle | 24 | 36 | 6 | 6 | 6 | 6 | 18 |

The neural familiar-minus-unseen success gaps were 22.2, 44.4 and 38.9 percentage points. They solved unfamiliar depth-4 cases in all three architectures, while none met the preset 65% unseen endpoint inference or goal attainment targets. Neural unseen-plan symbol accuracy was 52.8%, 57.4% and 64.8%, and predicted-versus-actual goal disagreement was 44.4%, 55.6% and 50.0%. The paired split counts for unseen goals were 5/9 and 3/9 for TRINITY-S, 5/9 and 5/9 for AEON, and 6/9 and 5/9 for S2-K1. Both explicit-memory controls solved 9/9 per split, and the reservoir went from 4/9 to 7/9. Perfect conventional performance is expected in this pilot when an interpretable model learns all true local edges and reads the mode correctly. The task isolates composition under complete atomic coverage before the later reduced-data tests.

## D — Planning and robustness

| Method | Unseen at shortest budget, greedy → open / 18 | Unseen with one extra action, open → receding / 18 | Both switched goals, open → receding / 6 | Mean receding feedback events |
|---|---:|---:|---:|---:|
| TRINITY-S | 7 → 8 | 7 → 10 | 3 → 3 | 3.56 |
| AEON | 7 → 10 | 8 → 14 | 4 → 4 | 3.39 |
| AEON-S2-K1 | 6 → 11 | 10 → 15 | 4 → 4 | 3.28 |
| Explicit history | 10 → 18 | 18 → 18 | 6 → 6 | 3.11 |
| Current observation | 6 → 8 | 6 → 15 | 4 → 6 | 3.44 |
| Linear reservoir | 2 → 11 | 11 → 13 | 3 → 3 | 3.39 |
| Relational | 5 → 18 | 18 → 18 | 6 → 6 | 3.00 |
| Random | — → 4 | 2 → — | 0 → — | — |
| Oracle | — → 18 | 18 → — | 6 → — | — |

Neural open-loop wins/losses/ties against matched greedy were 2/1/15, 4/1/13 and 6/1/11. AEON and S2 exceeded the 10-point planning margin. Neural receding execution gained 3, 6 and 5 queries with no paired losses and with real observations after committed actions. Some gains would be possible by stopping when the open plan first visits the goal. Among reachable cases where the open execution never visited the goal, receding recovered 3/9, 5/9 and 4/7, respectively. The rising scores under feedback include new evidence about the object and route. None of the neural candidates met the 70% paired switch target under either policy. Fitted dynamics and readouts stayed fixed throughout switching.

Open-loop search with slack used 35.3 candidate prefixes per unseen query on average and zero real feedback events. The neural receding search averaged 61.2–61.8 candidate prefixes and about 0.36–0.39 ms of search per query, compared with 0.20–0.21 ms open-loop. Decoding and conditioning on real feedback took another 0.09–0.11 ms per receding query, excluding initial prompt encoding. The small exact learned belief kernel contains 4,608 bytes of transition matrices per fitted model. Native decoder fitting, including obtaining features, took 2.32–3.28 seconds per architecture. The final process peak was 299,172 KiB, about 292 MiB, including NumPy, frozen checkpoint clones, feature caches and results.

For robustness, missing replaces the cue with an explicit erasure. Corruption independently substitutes the cue payload or changes one of the source's two payload digits with a configured probability of 0.20. Both yield valid semantic codes. Irrelevant observations vary the filler payload while preserving its role. Every method receives the same perturbed tokens. Across the 56 matched queries, the realized corrupted cue and object rates were 15/56 and 12/56.

| Method | Clean / 56 | Missing cue / 56 | Corrupted / 56 | Irrelevant / 56 |
|---|---:|---:|---:|---:|
| TRINITY-S | 28 | 29 | 22 | 35 |
| AEON | 33 | 29 | 28 | 32 |
| AEON-S2-K1 | 33 | 29 | 27 | 33 |
| Explicit history | 56 | 29 | 33 | 56 |
| Current observation | 29 | 29 | 24 | 29 |
| Linear reservoir | 29 | 30 | 26 | 33 |
| Relational | 56 | 31 | 32 | 56 |
| Random | 7 | 7 | 7 | 7 |
| Oracle | 56 | 56 | 56 | 56 |

The three neural candidates met the maximum 20-point corruption drop criterion but started far below clean explicit history. Refitting the native readouts after bypassing associative reconstruction changed no success flags across 672 matched neural comparisons, including the 22, 28 and 27 corrupted successes. The traces show gate activity and real reconstruction forwarding. A valid but incorrect code is a different problem from erased or noisy bits within the same pattern. This intervention gives no evidence that native associative reconstruction improved semantic robustness here.

## E — Task sample efficiency and generated replay

The 24, 48 and 72 transition fits use nested prefixes of the observed data with the sensory readout experience fixed. The 48-transition budget has all atomic edges. Each score below is an unseen goal count out of 18. Sample efficiency reuses the main unseen roots, while the offline study uses disjoint fresh roots with a low-data base of 24 transitions.

| Method | World fit 24 / 48 / 72 | No offline | Real replay | Generated | Extra real | Shuffled replay |
|---|---:|---:|---:|---:|---:|---:|
| TRINITY-S | 3 / 8 / 8 | 3 | 3 | 4 | 7 | 2 |
| AEON | 3 / 9 / 10 | 6 | 6 | 6 | 11 | 6 |
| AEON-S2-K1 | 4 / 11 / 11 | 6 | 6 | 6 | 12 | 6 |
| Explicit history | 3 / 18 / 18 | 7 | 7 | 7 | 14 | 4 |
| Current observation | 4 / 8 / 8 | 6 | 6 | 6 | 11 | 6 |
| Linear reservoir | 1 / 11 / 11 | 4 | 4 | 4 | 9 | 4 |
| Relational | 4 / 18 / 18 | 6 | 6 | 4 | 13 | 5 |

Each offline arm with learning added 24 transition samples and refit the same world-model family, keeping the sensory decoder fixed. Real replay resampled every base transition once, which left the result unchanged. Synthetic and extra-real trajectories used the same starting modes, roots and action templates, with synthetic outcomes sampled exclusively from the base learned model. The shuffled replay permuted successor labels. All replay streams are recorded. TRINITY-S's generated replay improvement over real and shuffled replay crossed the five-point pooled thresholds by a single net query over real replay, entirely in the second world. It still lagged extra real by three successes. Earlier development and sensory readout training were held fixed and are excluded from the 24/48/72 transition counts. The sample curves describe task fits, with no demonstrated native sample-efficiency advantage.

## Scientific assessment

| Objective | Classification | Evidence |
|---|---|---|
| Learn and use local object relationships | Passed in the pilot | Known cues and learned local edges supported every unseen task in the history, relational and cached-cue arms. |
| Retain context in the full native temporal state | Failed at the preset criterion | All three primary cue readouts were at 50% at every delay. Matched-format and CHRONOS/S2 diagnostics showed limited accessible information. |
| Infer unfamiliar composed consequences | Partially passed | Neural candidates predicted 15–21 of 36 unseen terminal objects. Controls with explicit context predicted all 36. |
| Generalize using native cue and object representations | Partially passed | Neural open-loop candidates solved 8–11 of 18 unfamiliar tasks, including depth four. All missed the 65% goal milestone. |
| Improve decisions through learned imagination | Partially passed | Open-loop imagination improved all three neural scores over matched greedy in aggregate. Two met the 10-point margin. |
| Switch objectives and recover through observation feedback | Partially passed | Replanning improved unseen goals with real evidence. Switching stayed below the neural paired target of 70%. |
| Maintain performance under perceptual perturbation | Partially passed | Corruption drops fell within the engineering bound. Missing cues and valid symbol substitutions exposed representational limits. |
| Show benefit from native associative reconstruction | Failed in this pilot | Association bypass matched measured outcomes. This does not establish a null effect for native bit corruption or other sensory protocols. |
| Improve through internally generated experience | Inconclusive for TRINITY-S, failed for both AEON candidates in this pilot | One nonreplicated improvement, no improvement for the other candidates, and stronger matched additional real gains. |
| Establish an architectural or sample-efficiency advantage | Inconclusive | One checkpoint per architecture, shared planning, and strong history, graph and reservoir controls. |

The task uses a small deterministic world with complete local-edge coverage at the main budget. Its output is sensitive to cue coding, filler format and world structure. The matched-format training and diagnostic prompts can repeat; the latter tests readout access in distribution. Paired counts are descriptive. Two task-world seeds and a single checkpoint per architecture do not support uncertainty intervals about independent neural populations. External scheduling and belief search account for every imagined trajectory and replay update. The next research action is to train a cue decoder on a broader, predetermined set of filler patterns and test memory on disjoint event sequences, alongside the causal cue-cache control and a balanced independent checkpoint roster.

## Integrity, commands and files

The local checkpoint SHA-256 fingerprints matched the trusted LOGOS manifest before and after evaluation. The native parent and protected-weight digests, cue and object heads, world models and calibrators remained unchanged within their fitted trial arms. Offline learning fitted new task models from each approved data source. All 24 targeted and COGNITION-0002/0003 regression tests passed in Python 3.14.10 and NumPy 2.5.5.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python experiments/COGNITION-0004/experiment.py

env GENESIS_NOESIS_RUN=experiments/COGNITION-0004/results/20261217-025841-378845 \
  GENESIS_SOPHIA_RUN=experiments/COGNITION-0003/results/20261217-015723-704890 \
  GENESIS_COGNITION_0002_RUN=experiments/COGNITION-0002/results/20261217-004836-151199 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m unittest discover -s tests -p 'test_cognition_*.py' -v
```

- Modified `GENESIS_CONTEXT.md` and the reserved `experiments/COGNITION-0004/{experiment.py,config.json,report.md}`.
- Created `src/cognition/composition.py`, `experiments/COGNITION-0004/{noesis_world.py,sensors.py,noesis_metrics.py,replication.json,telemetry.md}` and `tests/test_cognition_0004.py`.
- [Final results](results/20261217-025841-378845/) contain `config.json`, `design.json`, `decision.json`, `summary.csv`, `memory.csv`, `inference.csv`, `generalization.csv`, `planning.csv`, `robustness.csv`, `dream_learning.csv`, `ablations.csv`, `sample_efficiency.csv`, `composition_diagnostics.csv`, `queries.csv`, `paired_comparisons.csv`, `integrity.csv` and `offline_experience.json`.
- The `demos/` directory contains `planning-94201-test-unseen-4-2-0-clean.json`, `planning-94201-test-unseen-4-0-0-clean.json`, `robustness-94201-memory-8-0-0-corrupted.json` and `dream-94401-dream-unseen-4-1-0-clean.json`. They cover successful and unsuccessful held-out executions and show real observation replays with the original spike and oscillator provenance conventions.
- Earlier pilot directories `results/20261217-025425-986636/` and `results/20261217-025712-828420/` retain the same files and trace names except `composition_diagnostics.csv`. The second execution corrected the history permutation, oracle cost accounting and telemetry provenance. The final execution added two exploratory diagnostics without changing the primary thresholds or outcomes. The scientific tables use the final run alone.
