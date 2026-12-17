# GENESIS — Architecture consolidation v1

**Purpose:** preserve the historical numerical implementations, give them stable import paths and introduce explicit persistent checkpoints. This is a migration, not a new experiment or a cognitive improvement. Do not rename historical mode strings globally.

## Official architecture registry

| Official name | Public module | Origin / identifier |
|---|---|---|
| NEXUS | `src.architectures.nexus` | COMPLEXUS-0001, `NEXUS` (slow random LIF); GEN-FRACTAL-0003 `random_slow` comparator |
| FRACTA | `src.architectures.fracta` | COMPLEXUS-0001 `FRACTA` (symmetry-broken fractal LIF); GEN-FRACTAL-0003 multiscale comparator |
| EQUINOX | `src.architectures.equinox` | COMPLEXUS-0002 `PHASE_mean` |
| EQUINOX-S | `src.architectures.equinox_s` | MEMORIA-0002/0003, `EQUINOX-S32` / `EQUINOX-S63` |
| RATE-S | `src.architectures.rate_s` | MEMORIA-0002/0003, `RATE-S63`; PREDICTION-0001 separate rate encoder and Storkey memory |
| CHRONOS-128 | `src.architectures.chronos` | CHIMERA-0002 `ROT-M128` |
| TRINITY | `src.architectures.trinity` | PREDICTION-0001 parallel, PREDICTION-0002 serial/gated, PREDICTION-0003 CONTEXT, PREDICTION-0003B `CE_quadratic128` |
| ADAM v0.6 | `src.architectures.adam` | EDEN-0005C `ADAM_V06` |
| AEON | `src.architectures.aeon` | EDEN-0006B `ADAM_TRINITY` |

`registry.resolve(name)` returns canonical metadata, not an automatic constructor. `provenance.json` identifies each extracted source file, its SHA-256 and original definition line spans. The private modules (`_parallel`, `_perception`, `_context`, `_synapse`, `_backbone`, etc.) hold original definitions with static imports replacing dynamic experiment loaders. Older comparison variants and experimental protocols remain in the original experiments; this is not a migration of every historical measurement/plot routine.

### TRINITY is not the AEON backbone

The new `Trinity` facade implements the tested CONTEXT/SYNAPSE `CE_quadratic128` path: five repeated 64-component bipolar observations -> RATE encoder -> majority -> gated associative reconstruction -> CHRONOS and EQUINOX -> separate 128-to-12 PCAs -> 24+300 quadratic features -> 128-feature projection plus bias -> four symbol scores. The original parallel/gated classes and batch helpers are available separately. The training benchmark uses known symbol labels and the historical privileged clean-training control. `start_stream()` explicitly resets neural activity, as in the original separate training/test streams. The learned-history head is available through the original extracted `fit_probes` and `make_feature_sets` helpers; it is not silently substituted into the public quadratic model.

AEON uses parallel CHRONOS/EQUINOX/RATE dynamics, compact 8+8 PCA, 48 oscillator + 16 rate features, the original ADAM survival readout, action-conditioned world model and residual value readout. `aeon.create()` uses the exact historical calibration and mode string `ADAM_TRINITY`. The new public names do not change the original dynamics or feature dimensions. Neither architecture has demonstrated autonomous dreaming.

## Usage

From the project root, activate the existing virtual environment and limit BLAS threads as in previous experiments.

```bash
python tests/validate_architecture_migration.py --quick
python tools/create_genesis_checkpoints.py
```

The second command creates two locally reproduced reference checkpoints without overwriting existing files:

- `checkpoints/aeon/juvenile_seed46_world47000.gcp` (600-step trained juvenile, physical and neural state preserved)
- `checkpoints/trinity/synapse_seed172_train1200.gcp` (fitted historical quadratic predictor, fresh inference stream)

These are **newly reproduced reference individuals**, not recovered historical individuals. Previous result CSVs and the visualization numerical snapshots are not complete checkpoint records. The latter were listed in the inventory but not included in the source archive.

```python
from src.checkpointing import load, save
from src.architectures import aeon

# Only load locally created trusted checkpoints.
adam = load('checkpoints/aeon/juvenile_seed46_world47000.gcp', trusted=True)
metrics = adam.advance(30, True, aeon.p3.RuntimeBudget(30))
save(adam, 'checkpoints/aeon/adult_step30.gcp')

from src.architectures.trinity import Trinity
from src.architectures import trinity
import numpy as np
brain = load('checkpoints/trinity/synapse_seed172_train1200.gcp', trusted=True)
# Five samples of a real observation; this is a demonstration input.
result = brain.observe(np.tile(brain.patterns[0], (5, 1)))
print(result['prediction'])
# Once a later true symbol arrives and warmup is complete, call brain.learn(target).
# Set brain.learner.policy to 'rls' or another historically implemented policy
# only as an explicit experiment choice. Default is frozen.
```

`src.checkpointing` saves the complete Python object graph, including weights, neural states, RNGs, environment, calibration and predictor covariances. It uses a versioned ZIP containing pickle data and metadata with SHA-256 checksums and exact runtime/source version requirements. **Never load a checkpoint from an untrusted source. Pickle can execute code; checksums are not a security boundary.** A mismatch fails closed. Version 1 pins the named source dependencies, not every future file in the project. Retain the old code and environment when evolving the architecture, and implement explicit migrations before restoring under changed code. No object is overwritten. There is no portability guarantee across Python, NumPy or BLAS/platform changes; generate checkpoints locally.

## Validation performed on the uploaded source copy

- Exact component-level array/state comparisons: NEXUS and FRACTA slow LIF; CHRONOS and controlled rate variants; EQUINOX-S/RATE native dynamics; Storkey degree 32 and 63; original ADAM.
- AEON seeds 42–46, world 47000: exact calibration, newborn state, six 100-step juvenile blocks, and frozen/adaptive adult trajectories against the historical controller. The combined full run reached the tool timeout after seeds 42–45; seed 46 passed separately.
- TRINITY seed 172: historical fitted parameters match exactly for both 240-event and full 1,200-event training. 97 noisy contextual predictions and online RLS updates match (stream-vs-batch floating-point tolerance 1e-8 relative / 1e-9 absolute for scores/learned state).
- Both AEON and TRINITY: exact cross-process checkpoint restore and continuation in quick validation; overwrite and non-explicit-trust rejection tested.
- Source-only smoke test with experiments directory absent: local checkpoint creation and restoration, AEON continuation.
- Historical archive files verified byte-for-byte unchanged in the working copy.

These are targeted regression tests, not a claim that every experimental branch was exhaustively retested. The full regression test is available without `--quick`; run it locally before using the migrated architecture in a publication. The new streaming facade and checkpoint format are new engineering interfaces. There are no new performance or dreaming claims.

## Future experiments

Do not modify earlier experiments to make them use the new package. Future DREAM experiments should import from `src.architectures`, record which architecture/version and checkpoint they use, and fork copies for controls. Use matched initial histories and tasks where feasible. TRINITY has no tested standalone embodied controller; do not compare its survival against AEON until a fair interface exists.

## Research Preview v0.1

The original AEON exposes the parallel sensory path. Standalone TRINITY-S and AEON-S2-K1 have serial RATE/context processing upstream of CHRONOS and EQUINOX. AEON-S v0.1 and AEON-S2-K5 remain historical comparison variants. All three GCB candidate architectures have equivalent access to their individual outcomes, replication configurations and development procedures.

The preview adds a task-specific persistent cue buffer, a learned finite-state transition model and goal-conditioned external search on top of the native observations. The model card identifies the clean workbench configuration, the feedback mode and the experimental mechanisms. [Model card](experiments/COGNITION-0006/MODEL_CARD.md) · [Frozen manifest](RELEASE_MANIFEST.json)
