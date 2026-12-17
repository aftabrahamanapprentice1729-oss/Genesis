# MNEMOSYNE trace schema

Version `genesis.cognition.mnemosyne/1`. The trace index lives in `decision.json`. Traces reuse the [NOESIS event codec](../COGNITION-0004/telemetry.md). Each semantic observation is a three-digit token, and the digits pass through the original checkpoint sensor.

## Workbench traces

- `world_seed`, `scenario_id`, `observations`, `condition`, `goal` and `delay` identify the original experiment format and actual observed input.
- Each run supplies the architecture, checkpoint SHA-256 and arm. `continuous_native_events` is a real replay through the original sequential observation path. The additive memory encoder's fresh-frame sensor path is distinct. Its stored vectors and gate outputs appear in `memory.updates`.
- A memory update contains the observed token, gate score, applied write coefficient, state before and after, and whether a write occurred. On the first closed gate both states can be null. An empty read contributes an equal mode prior.
- `memory.retrieved` is the actual latent vector supplied to the mode readout. The default workbench has one unkeyed context. It requires no item similarity search.
- `cue_scores` and `recall_correct` document retrieval. Each future records the model's object distribution at every simulated action. `selected_actions` and `actual` give the chosen plan and real object sequence. The estimated entropy belongs to the model's prediction.
- Render the continuous measurements, optional working-memory updates, imagined trajectories and real outcome as distinct stages. Imagined activity advances the learned object belief. No native activations or memory writes are observed inside that imagination.

## Keyed binding traces

The binding trace records a load, condition, expected cue and address, plus the actual visible query digits. A null query digit marks a missing payload digit. Runs carry the native architecture, checkpoint SHA-256 and actual measured fresh-frame events wherever a native encoder is used. `result.updates` includes the supervised gate score, effective write, affected slot and stored value snapshots. `query_vector`, `similarity_scores` and `retrieved_state` are returned by the implemented retrieval. Similarities are newest-first. The expected address and cue appear only as outcome labels. They are never passed to retrieval.

Native spike and oscillator conventions are inherited from LOGOS. Missing or inapplicable measurements carry a reason. The external cue-cache arm is a control, and the learned persistent state and associative store are additive software memory modules.
