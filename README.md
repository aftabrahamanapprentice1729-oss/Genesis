# PROJECT GENESIS

**GENESIS Research Preview v0.1 · RELEASE-0001**

Created by **Mir Aftab Rahaman (Jackwardveni)**.

Explore the [live Cognitive Observatory](https://aftabrahamanapprentice1729-oss.github.io/genesis-web/).

GENESIS began by asking whether one imposed spike could sustain activity in a small recurrent network. It now studies what additional mechanisms let a system perceive input, retain and retrieve experience, predict possible outcomes, generate offline experience and choose actions for a specified goal.

The research progressed from spiking and local plasticity in SPARK and ADAM through recurrent geometry in NEXUS and FRACTA, temporal and associative processing in EQUINOX, EQUINOX-S, RATE-S and CHRONOS, and integration in TRINITY-S and the AEON family. LOGOS, The Thought Experiment, SOPHIA, NOESIS, MNEMOSYNE and SYNTHESIS separate neural representations, memory, transition learning, external search and corrective observations in controlled tasks.

## Frozen preview

Original AEON, seed 46, supplies its native parallel sensory representation. MNEMOSYNE holds a cue in a bounded persistent buffer using a supervised frame-role gate. NOESIS fits a mode-conditional world model from observed transitions, scores plans against a supplied goal and searches a bounded action tree. Open-loop planning is the default. Receding execution consumes additional observations. A separate evidence-integration mode reports uncertainty and can abstain.

The original AEON buffer uses 512 value-array bytes. Its tied clean performance and smaller buffer make it the demonstration choice. TRINITY-S and AEON-S2-K1 remain equally accessible research candidates with their native serial paths. All five original and six independent checkpoint fingerprints are in [RELEASE_MANIFEST.json](RELEASE_MANIFEST.json). See [ARCHITECTURES.md](ARCHITECTURES.md) and the canonical [model card](experiments/COGNITION-0006/MODEL_CARD.md).

## What the evidence supports

GCB-1 evaluates memory, perception, imagination, thinking, dream-assisted learning, initiative, adaptation and efficiency. Each of nine independently initialized neural individuals, three per architecture, reached 18/18 unfamiliar goals, 48/48 held-out endpoints and 6/6 objective-switch pairs with persistent memory. Explicit history, reservoir-with-memory and learned relational controls tied the clean goal and endpoint ceiling. Task splits provide held-out queries for each individual.

The landmark memory result uses supervised frame information. A role-free recurrence rank improved 72/96 to 85/96 on recurrence-weighted queries and fell from 54/96 to 46/96 on uniform queries. Active sensing improved 117/192 to 163/192 under moderate corruption using additional observations. Generated experience failed to consistently beat matched real replay. The internal trigger tied an external schedule with the same selector. Context banks retained old knowledge with a supplied regime and adequate new experience. General relevance learning, hidden regime discovery and a distinctive native neural advantage remain unresolved. Consciousness, subjective experience and AGI were outside the tests.

[Benchmark card](experiments/COGNITION-0006/BENCHMARK_CARD.md) · [Scientific limitations](experiments/COGNITION-0006/SCIENTIFIC_LIMITATIONS.md) · [SYNTHESIS results](experiments/COGNITION-0006/report.md)

## Installation and reproducibility

Use Python 3.14.10. The frozen environment pins NumPy 2.5.5.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Verify the release assets with `sha256sum -c SHA256SUMS` where downloaded. Extract the checkpoint and evidence bundles into the repository root so the original runner paths resolve. Read [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the saved-run checks.

## Explore the evidence

- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) gives the frozen environment, test commands and recorded run paths.
- [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) locates executable protocols, historical outcomes and missing results.
- [Mathematical foundations](experiments/COGNITION-0006/MATHEMATICAL_FOUNDATIONS.md), [research audit](experiments/COGNITION-0006/RESEARCH_AUDIT.md) and [GENESIS_CONTEXT.md](GENESIS_CONTEXT.md) document the mechanisms and history.
- [RELEASE_NOTES.md](RELEASE_NOTES.md) records the freeze and [RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md) preserves open questions.
- The [live Cognitive Observatory](https://aftabrahamanapprentice1729-oss.github.io/genesis-web/) is published separately.

`src/` contains reusable model and cognition code. `experiments/` includes the allowlisted runners, configurations and reports. The evidence bundle holds the selected archived outputs. `benchmarks/gcb1/` holds the frozen definition and scoring suite. The checkpoint bundle restores the original references under `checkpoints/`. The independent cohorts are under SYNTHESIS. `tests/` covers established behavior.

**Sideways** covers survival, navigation, physiological control, developmental environments and architecture sandboxes. Its outcomes remain supplementary to cognition and outside GCB-1.

## Licenses

Original software source is [MIT licensed](LICENSE). Original research documentation, data, results, and all eleven RELEASE-0001 checkpoints are [CC BY 4.0](LICENSE-DATA.md).

## Project author

Created by Mir Aftab Rahaman (Jackwardveni).
