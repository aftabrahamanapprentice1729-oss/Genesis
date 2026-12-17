# COGNITION-0002 trace format

Version `genesis.cognition.planning/1`. Each UTF-8 JSON file under a run's `demos/` directory is a complete comparison for one scenario and horizon. Use the file list in `decision.json` as the index. Six neural runs cover the three architectures and their same-model greedy controls. The remaining runs cover both search modes of the history and current-symbol controls, random and oracle. Array order is significant. Probabilities and vectors are serialized as finite JSON numbers.

## Envelope

| Field | Meaning |
|---|---|
| `schema`, `experiment` | Version identifier and experiment ID. |
| `task_seed`, `horizon` | Evaluation scenario seed and maximum number of actions. |
| `symbols`, `available_actions` | Ordered symbol IDs `[0,1,2,3]` and action IDs `[0,1]`. Goal score vectors use symbol order. |
| `scenario.id`, `scenario.group`, `scenario.condition` | Stable query ID, matched group ID and condition (`basic`, `temporal`, `switch`). Use the group ID and horizon to align the two members of a temporal or switching example. |
| `scenario.history` | Three observations, oldest first. The last symbol is current. |
| `scenario.goal` | User-specified goal encoded as the desired terminal symbol. A query with a different objective has a different goal ID. |
| `scenario.probe_actions` | Matched eight-action prediction probe, truncated at the file's horizon during evaluation. The probe is scored separately from the plan. |

## Run stages

| Field | Meaning |
|---|---|
| `method`, `architecture`, `checkpoint_fingerprint` | Method ID, native architecture and SHA-256 of the checkpoint file. Non-neural controls have null architecture and fingerprint. |
| `observation` | Real replay of the initial history, with one ordered event per observation. |
| `memory` | Lag-2 target, recalled symbol and source. A null recall means unavailable. The explicit-history control reads the retained symbol directly. The neural sources use the fitted native ridge readout. |
| `imagination.candidates` | Searched action sequences and their trajectories. Each candidate has `actions`, `predictions`, `terminal_symbol` and `terminal_score`. Each prediction has a modal `symbol`, four `scores`, `latent` and `clipped`. The latent vector contains the normalized state after taking the action. `clipped` counts coordinates bounded by the LOGOS dynamics. Non-neural controls use null latent and clipping fields. Random contributes a single sampled plan with empty predictions and null terminal fields. |
| `imagination.fixed_probe`, `imagination.native_activity` | Separate model rollout on matched probe actions, or null for random. Native activity during imagination is unavailable because the planner advances the learned model only. |
| `decision` | Selected `actions`, tie-breaking `criterion`, `predicted_symbol` and terminal goal `score`. Scores from neural predictors are normalized positive ridge outputs. |
| `execution` | Actual environment symbols in action order. Its optional native states come from a deterministic checkpoint replay with the exact initial observations and actual symbols. |
| `outcome` | Bounded `reachable`, nullable `shortest_length`, actual and predicted goal flags, their binary disagreement, absolute error of the goal score against the actual binary outcome, selected-plan symbol accuracy and fixed-probe symbol accuracy. The goal must hold after the last selected action. |
| `search` | Number of candidate action sequences considered and seconds spent constructing the tree and scoring for this query. Greedy counts both action choices at each visited node. Exhaustive search counts every nonempty bounded prefix, up to 510 at horizon 8. |
| `integrity` | Whether initial trace replay matched the original full live-state digest and the frozen fitted-model digest shared by the query's goal searches. |

## Native observations

Measurements use either `{"status":"available","value":…}` or `{"status":"unavailable","reason":"…"}`. Non-neural controls expose no native measurements. The same structure applies to an unavailable submeasurement such as a pre-gate reconstruction.

- `event` is a one-based stream observation index. The first execution event follows the last initial observation. `symbol` is the actual observed ID.
- `neural` contains the original LOGOS feature arrays when accessible. Available keys include `chronos`, `equinox`, `rate`, `native`, `latent` and `forwarded`. TRINITY-S reports its mean RATE activity over the repeated input. The AEON candidates expose the native RATE endpoint.
- `oscillators.chronos` reports phase and amplitude of each measured CHRONOS channel pair. `oscillators.equinox` uses the oscillator's actual complex state. Phase is in radians. Each entry is an observation endpoint, with no samples between endpoints.
- `association` reports the actual forwarded code and gate acceptance. AEON and AEON-S2-K1 also expose the cue. The pre-gate reconstruction is unavailable on this recording path. Gate acceptance and forwarded state are distinct from the lag-2 readout.
- `spikes` records actual returned spikes from ADAM's feature pathway when the checkpoint executes it. `tick` is one-based within this observation, `unit` is zero-based, and `tick × dt_ms` is the local event time. An available empty event list denotes an observation window with zero recorded spikes. The ADAM feature pathway runs during AEON observation, while planning uses the cognitive oscillator latents. The standalone path has no stepped spiking component.
- `recall_lag2_scores` becomes available after the third real observation.

Render observation, memory, imagination, decision and execution separately. A trace's model-generated symbols and latents are suitable for alternative-future playback. The recorded native endpoints and spikes belong to the real observation and execution replays.
