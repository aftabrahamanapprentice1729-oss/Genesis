# GENESIS LOGOS — integration guide

Authoritative source: genesis_code_only.tar.gz (131 entries). All neural
architecture modules remain unmodified. The local pilot used reconstructed,
version-compatible checkpoints, not the user's original checkpoint binaries.

## Installation

Extract the ZIP in the GENESIS project root with `unzip -n` (never overwrite
existing source). The existing COGNITION-0001/experiment.py is preserved.

Run in the same virtual environment that created the original checkpoints:

    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/COGNITION-0001/logos_validate.py --mode pilot

Optionally use `--model TRINITY`, `--model AEON`, or `--model AEON-S2-K1`.
The `release` mode increases the training and held-out episode counts; it is
not required for the first website integration. The full release mode has
not been executed locally.

Output: experiments/COGNITION-0001/logos-results/<timestamp>/
with queries.csv, summary.csv, decision.json and three session JSON files.

## Interface example

    from src.cognition.logos import Logos
    engine = Logos.restore("path/to/TRINITY.json")
    engine.reset()
    for symbol in [0, 1, 2, 3, 1]:
        engine.observe(symbol)
    print(engine.recall())
    print(engine.predict(action=0))
    print(engine.imagine([0] * 32))
    print(engine.evaluate([0]*8, [1]*8))
    print(engine.inspect())

The symbol domain is four IDs (0–3); actions are 0 or 1. An optional
64-component boolean mask corrupts sensory codes, not target labels.
The action is an input to the learned prediction head, not a physical
action in EDEN. No rewards or policy optimization are involved.

`fit(episodes)` expects a list of dictionaries containing `symbols`
and `actions` (one action per consecutive transition). `learn(episode)`
refits the readouts using prior training episodes plus the supplied episode.
The first three events provide temporal context. Training must cover
both action IDs and all four outcome IDs.

`save()` persists the training episodes, checkpoint identity, code
fingerprints and observation/mask history in JSON. `restore()` refits
readouts and replays the session deterministically; it does not serialize
a new neural checkpoint or directly store fitted weight arrays.
Original checkpoint loading retains the project's strict runtime and
source-identity checks. Only load trusted local checkpoint files.

## Scientific scope

Readouts use standardized ridge regression. Latent next-event prediction
uses quadratic features and separate action-conditioned heads; latent
transitions use symbol-conditioned affine regression, with numerical
clipping. Imagination is a modal rollout with no sensory feedback.
Counterfactual trajectories are model-generated, not causal discovery.
The four-symbol rule is used only by the validation environment, never by
the neural inference engine. The explicit-history baseline uses the same
training episodes. Its lag-2 recall is exact by construction.

Original recurrent weights and associative memory are frozen; this is
not autonomous synaptic learning, autonomous dreaming, language
understanding or a demonstration of general intelligence. Score vectors
are normalized nonnegative ridge outputs, not calibrated probabilities.
The local pilot uses one fixed reconstructed individual per architecture,
a single task-data split and clean held-out observations. The corruption
interface exists but is not evaluated in the release pilot. Extra
experience is batch refitting; held-out data are never used for training.
No website or backend server is included in this patch.
