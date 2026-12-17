# COGNITION-0005 — MNEMOSYNE

**The hybrid passed all preset engineering targets.** TRINITY-S, AEON and AEON-S2-K1 each retained 36/36 cues at every tested delay through 64 intervening events and solved 18/18 unfamiliar compositions across two fresh NOESIS worlds. The original native-only systems still failed the delayed memory test. Conventional explicit memory and a linear reservoir with the same add-on matched the clean result.

**Final demonstrator.** Use **AEON with the learned write gate and persistent state**, alongside explicit history and the learned relational model as visible comparators. AEON matched the other hybrids with a 512-byte value buffer and 260 active gate and recall coefficients. The 128-wide versions need 1,024 bytes and 516 coefficients. This selects the smallest tied neural add-on on this benchmark.

## Diagnosis

MNEMOSYNE verified 2,304 archived NOESIS records against their original selected actions, actual paths and cue correctness. The original primary native readouts were at 50% recall in the 32 matched memory queries. Unfamiliar open-loop success was 8/18, 10/18 and 11/18 for TRINITY-S, AEON and AEON-S2-K1. Explicit history, the relational control and the explicit cue cache reached 18/18.

The new diagnostic compared a pair of continuous native streams that differ only in the initial cue. It collected the original bipolar sensory code, RATE, CHRONOS, EQUINOX, forwarded associative code, native fusion and compressed LOGOS features. The ungated reconstruction candidate is unavailable on the reused recording path. The original NOESIS classifier was evaluated on an observation-state copy followed by its expected object frame. That fork did not reset or modify the continuous probe. The recorded stream event counts followed the expected three native digits per semantic event, and no accidental reset or frozen-core change was identified.

Linear and regularized quadratic decoders were fitted by layer and delay on training seed 95101. Validation and test sequences use separate seeds 95102 and 95103. Matched sequences use filler payloads 0–3; held-out fillers use 8–15. Each cell has six paired prompts. The linear probe table gives percentages at delays **0 / 1 / 2 / 4 / 8 / 16 / 32 / 64**, measured in intervening semantic events.

| Candidate | CHRONOS, matched | CHRONOS, held-out | Native fusion, held-out |
|---|---|---|---|
| TRINITY-S | 100 / 100 / 92 / 67 / 67 / 50 / 50 / 50 | 100 / 83 / 92 / 50 / 67 / 58 / 50 / 50 | 100 / 92 / 67 / 50 / 50 / 50 / 50 / 50 |
| AEON | 100 / 75 / 100 / 83 / 58 / 50 / 50 / 50 | 100 / 92 / 58 / 50 / 58 / 50 / 50 / 50 | 100 / 58 / 50 / 50 / 50 / 50 / 50 / 50 |
| AEON-S2-K1 | 100 / 75 / 100 / 83 / 58 / 50 / 50 / 50 | 100 / 92 / 58 / 50 / 58 / 50 / 50 / 50 | 100 / 58 / 50 / 50 / 50 / 50 / 50 / 50 |

**Cue perception succeeded.** Every measured layer achieved 12/12 immediate linear decoding. With the new immediate prompt followed by the object frame, the old NOESIS head scored 0/12, 0/12 and 6/12. An out-of-distribution readout can fail while the underlying state still carries cue information. At matched delay 2, CHRONOS read 11–12/12 in the three checkpoints while the native fused head read 7–10/12. TRINITY-S compression improved one matched delay-2 comparison, from 10/12 to 12/12, but the compressed probe scored 6/12 with held-out fillers. Quadratic fits occasionally improved early predictions and failed to restore stable long-delay decoding. A general claim that PCA destroyed the memory is unsupported.

**Accessible cue separation decayed.** RATE and forwarded associative vectors rapidly became uninformative as succeeding events arrived. At delay 64, held-out paired CHRONOS RMS differences were approximately 3.3e-10, 8.4e-9 and 8.4e-9. The fused vectors also retained nonzero numerical differences. These results support the loss of reliably accessible cue information under interference and decay, with additional readout and input distribution effects. They do not establish that all cue information disappeared.

MEMORIA-0001 through MEMORIA-0003B motivate separating storage from the fast representation and controlling interference at writes. Here the original native associative routing forwards the present code. It did not reliably expose an earlier cue to the task readout. A separate stable state was the minimal verified intervention.

## Mechanism and controls

Each frame still goes through the original architecture, using the NOESIS three-digit observation codec. The added scorer encodes each frame in a fresh sensor stream. A standardized ridge head sees the first native digit endpoint and learns whether to write from training examples. The publicly observable first digit is the frame's role. No evaluation cue labels, correct addresses, future objectives or designated event indices are supplied at inference. This is **externally framed storage with a learned write gate**. The gate learns the observable role convention; autonomous relevance selection is outside the tested mechanism.

Training gate fillers use payloads 0–3, validation fillers are 4–7, and retention fillers are 8–15. The same two cue identities define the known category vocabulary. Validation compared first-digit and endpoint features at thresholds 0.50 and 0.75. All three selected first-digit at 0.50. AEON scored 11/11 on the selected gate and 9/11 on the endpoint gate. Stable ordering favors first-digit at 0.50 when scores tie.

For native state x, the stored vector is v = tanh((x − μ)/σ), with training centering and a 0.05 scale floor. Initially empty, the memory updates **m′ = (1 − g)m + gv**. The selected hard gate applies g = 1 to a write and g = 0 to a rejected frame, retaining the state exactly between writes. The always-write control uses g = 1 and the fixed slow-decay control uses g = 0.03. The recall head maps a stored value to two mode scores. An empty buffer returns an equal prior. Values remain in [−1, 1], normalized scores remain in [0, 1], and the finite ridge coefficients are regularized without an elementwise cap.

The associative version stores up to eight pairs of a 12-coordinate object key and a bounded native value. It compares the observed query with occupied keys by cosine similarity, requires at least 0.05 similarity and resolves ties by recency. Exact key rewrites replace that entry. At capacity, eviction removes the oldest entry. A partial query averages the native encodings of vocabulary entries compatible with the supplied digits. The key to retrieve is supplied only after all associations and distractors. The conflicting-write trial uses latest-value semantics for an updated address and checks that unrelated earlier addresses remain retrievable. The original unkeyed NOESIS context reduces associative retrieval to one entry; the separate keyed trials establish multi-item retrieval.

The persistent read is converted into a mode belief before planning. The original NOESIS learned object dynamics and exhaustive action scoring are preserved, and so is the receding planner's feedback interface. Search receives only the retained belief, learned transitions and current goal. Imagined futures use copies of the belief, so search cannot write to the live experience store. The buffer and associative store also support independent copies, tested directly. The fixed reservoir and raw-input conventional store use the same add-on and observed inputs; full explicit history remains a reference with access to the observed sequence. A trainable GRU was deferred because the simpler matched controls answer the main comparison.

## Retention, interference and retrieval

Each standalone retention cell uses 36 prompts from three fixed seeds. All three persistent neural arms, the reservoir add-on and the raw-input gated control scored 36/36 at all eight delays. The explicit cue-time diagnostic did likewise. Both reset and shuffled controls gave 18/36. Always-write reduced every neural candidate to 18/36 after one intervening frame. At delay 16, fixed slow decay gave TRINITY-S 18/36, AEON 19/36 and AEON-S2-K1 26/36. All three reached 18/36 under slow decay at delay 64. This separates protection at the write gate from slow persistence alone.

All keyed neural and conventional arms recovered the correct item and cue on 24/24 trials at loads 1, 2, 4 and 8 with complete addresses. All also reached 24/24 on load-eight distractor and conflict trials. The single-value control gave 16/24 cues on load-eight clean and distractor trials and 11/24 after a conflicting write. The keyed mechanism solves late selection among observed associations with complete addresses.

| Load-eight retrieval | Clean item / cue | Partial address item / cue | Corrupted address item / cue |
|---|---:|---:|---:|
| TRINITY-S keyed | 24 / 24 | 12 / 17 | 0 / 11 |
| AEON keyed | 24 / 24 | 12 / 17 | 0 / 11 |
| AEON-S2-K1 keyed | 24 / 24 | 10 / 17 | 0 / 11 |
| Linear reservoir keyed | 24 / 24 | 12 / 20 | 0 / 8 |
| Conventional cosine store | 24 / 24 | 11 / 17 | 0 / 11 |
| Bounded explicit history | 24 / 24 | 11 / 17 | 0 / 11 |

Each count is out of 24. A wrong item can share the correct binary cue, so item identity is the primary retrieval measure under corruption. A valid but incorrect address defeats all tested matchers. The success claim covers storage and selected retrieval under distractors and complete keys. It is limited for erased digits and fails for substituted address digits.

## Original and fresh cognition

Historical worlds 94001 and 94004 retain the original NOESIS episodes, tasks, limits and success definitions. Fresh worlds 94008 and 94019 come from the previously written NOESIS replication roster. Their evaluation contexts and compositions were held out from compound training and gate tuning. Each world uses the unchanged 72-transition fit and separate validation roots.

| Method | Original memory goals / 32 | Fresh memory goals / 32 | Original unfamiliar open loop / 18 | Fresh unfamiliar open loop / 18 | Fresh unseen inference / 36 |
|---|---:|---:|---:|---:|---:|
| TRINITY-S native-only | 16 | 16 | 8 | 14 | 24 |
| AEON native-only | 17 | 16 | 10 | 11 | 25 |
| AEON-S2-K1 native-only | 16 | 17 | 11 | 13 | 30 |
| TRINITY-S with persistent memory | 32 | 32 | 18 | 18 | 36 |
| AEON with persistent memory | 32 | 32 | 18 | 18 | 36 |
| AEON-S2-K1 with persistent memory | 32 | 32 | 18 | 18 | 36 |
| Explicit history | 32 | 32 | 18 | 18 | 36 |
| Learned relational model | 32 | 32 | 18 | 18 | 36 |
| Current observation | 16 | 16 | 8 | 9 | 16 |
| Linear reservoir alone | 16 | 16 | 11 | 6 | 14 |
| Linear reservoir with persistent memory | 32 | 32 | 18 | 18 | 36 |

Every clean neural hybrid achieved 6/6 familiar goals, a zero familiar-to-unseen gap, zero unseen prediction-to-reality disagreement and 6/6 frozen objective-switch pairs on both partitions. All also had 18/18 unfamiliar open-loop and receding success under the paired extra-action budget. Native-only fresh open-loop under the same budget scored 13/18, 12/18 and 16/18; feedback raised those to 15/18, 15/18 and 18/18. The added memory gave the system relevant context before action. Feedback offers another path to recovery when the cue is inaccessible. The cue-time cache and the single-key associative diagnostic matched the clean gated result.

Each persistent neural system reached 56/56 under clean or irrelevant observations in the 56 matched fresh robustness trials, 30/56 with the cue erased and 42/56 with valid code substitutions. Explicit history obtained the same totals. The relational control achieved 56, 56, 32 and 41, in that order. Retention solves neither absent evidence nor misleading input interpreted as valid evidence. The added arms report raw model decisions and disagreement, with terminal calibration unavailable for those arms.

## Cost and final verdict

A single AEON value requires 512 array bytes, and an eight-slot AEON key/value store requires 4,864 bytes. The other neural values require 1,024 bytes and their eight-slot stores require 8,960 bytes. These totals exclude checkpoint, Python, feature-cache and dynamics allocations. The gate and added readout use 130 + 130 active coefficients for AEON, and 258 + 258 for each other neural candidate. The existing object and dynamics heads are unchanged. The cached memory path took roughly 0.24–0.26 ms per fresh composition query, compared with 0.06–0.07 ms for the original cached endpoint and 0.02–0.03 ms for explicit memory controls. Search was approximately 0.09–0.11 ms. These timings exclude initial checkpoint load and do not measure a cold real-time sensor. Added fitting took about 0.08–0.11 s per neural candidate.

| Objective | Verdict |
|---|---|
| Diagnose the native failure | Passed for the tested protocol. The cue was initially present, short-term separability depended on layer and fillers, and useful readout access declined. |
| Achieve native-only long-delay recall | Failed in this task. Traces retain small numerical differences that the tested decoders did not use reliably. |
| Protect context with gated persistence | Passed. All preset recall targets and the 15-point margins over reset and shuffle were met. |
| Retrieve multiple stored associations | Passed with complete addresses; partially passed for missing digits; failed for corrupted addresses. |
| Restore planning and transfer to fresh compositions | Passed for the hybrid. All three met the predefined goal, gap, memory and interference milestones. |
| Establish an advantage of native neural memory | Inconclusive. Conventional explicit memory and the reservoir with the add-on matched the result. |
| Establish a benefit from dream-assisted learning | Deferred here. NOESIS recorded no convincing advantage over matched additional real experience. |

There is one checkpointed individual per architecture. Task-world replications are separate from neural replication. The existing [replication plan](../COGNITION-0004/replication.json) specifies independently seeded and development-matched checkpoints. Historical AEON alternatives alone do not supply a balanced roster. No redevelopments were launched. Probe cells and paired results are descriptive; they do not justify interval estimates across neural individuals.

## Project conclusion

PROJECT GENESIS demonstrated a bounded form of **functional machine cognition**. A system learned local relationships, stored relevant observed context, composed learned transitions into imagined consequences, selected a plan and used real feedback when needed. LOGOS exposed these components. SOPHIA improved reliability through branch-aware prediction and replanning. NOESIS showed that composition could work while delayed context failed. MNEMOSYNE separated the failure from immediate perception and restored the pipeline with a supervised gate and stable storage.

Finalize the **AEON hybrid** for demonstration, with explicit history or the relational model on the same cases. Include one successful fresh composition and one erased-cue or corrupted-address failure. If finalization means establishing self-sufficient native working memory, close with the negative finding instead. The checkpoints do not meet that criterion under this protocol.

## Reproduction and files

The pilot finished all stages in **144.16 seconds** of the 240-second limit. It produced 8,560 execution queries, 2,016 fixed-action inference rows and 2,304 unchanged historical comparisons. All original checkpoint hashes, fitted heads, learned transition matrices, calibration and module weights passed integrity checks. All 30 targeted and COGNITION-0002/0003/0004 regression tests passed. A separate binding export checks its predictions against the archived trial records. Its first attempt indexed the eight-item trials without replaying the earlier seeded loads. The corrected export follows the full fixed schedule; the scientific measurements were unchanged.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python experiments/COGNITION-0005/experiment.py

env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python experiments/COGNITION-0005/experiment.py --export-bindings \
  experiments/COGNITION-0005/results/20261217-133712-041326

env GENESIS_MNEMOSYNE_RUN=experiments/COGNITION-0005/results/20261217-133712-041326 \
  GENESIS_NOESIS_RUN=experiments/COGNITION-0004/results/20261217-025841-378845 \
  GENESIS_SOPHIA_RUN=experiments/COGNITION-0003/results/20261217-015723-704890 \
  GENESIS_COGNITION_0002_RUN=experiments/COGNITION-0002/results/20261217-004836-151199 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m unittest discover -s tests -p 'test_cognition_*.py' -v
```

- Modified GENESIS_CONTEXT.md and the reserved experiments/COGNITION-0005/{experiment.py,config.json,report.md}.
- Added src/cognition/working_memory.py, experiments/COGNITION-0005/{diagnose.py,memory_protocol.py,telemetry.md} and tests/test_cognition_0005.py.
- The [run directory](results/20261217-133712-041326/) contains config.json, split_manifest.json, decision.json, diagnostics.csv, memory_retention.csv, memory_capacity.csv, interference.csv, retrieval.csv, ablations.csv, noesis_regression.csv, heldout_generalization.csv, inference.csv, queries.csv, paired_comparisons.csv, summary.csv, historical_verification.csv and integrity.csv.
- The indexed demo files are clean-94208-test-unseen-4-0-0.json, missing-94208-test-unseen-4-0-0.json, binding-distractor-95201-0.json and binding-corrupted-95201-0.json under demos/. The [telemetry schema](telemetry.md) identifies observed, stored, retrieved and imagined quantities.
