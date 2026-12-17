"""Continuous native-state measurements, with matched and novel fillers."""

from copy import deepcopy
from unittest.mock import patch

import numpy as np

from noesis_world import CUE, INTERVENING, OBJECT, event
from src.architectures.trinity import quadratic_features
from src.cognition.composition import SymbolReadout


def capture(encoder, mode, fillers, delays, tick):
    """Replay once continuously, then fork only the separate object probe."""
    stream = encoder.fresh()
    points = {}
    events = (event(CUE, mode), *fillers)
    for delay, token in enumerate(events):
        tick()
        final = token[-1]
        association = []
        if stream.name == "AEON":
            original = stream.b.retrieve

            def monitored(*args, **kwargs):
                value = original(*args, **kwargs)
                association.append(value.copy())
                return value

            with patch.object(stream.b, "retrieve", monitored):
                encoder.send(stream, (token,), True)
        else:
            encoder.send(stream, (token,), True)
        if delay not in delays:
            continue
        native = stream.telemetry
        if stream.name == "TRINITY":
            raw = stream.b.patterns[stream.perm[final]]
        else:
            obs = np.zeros(9)
            obs[stream.perm[final]] = obs[8] = 1.
            raw = stream.b.code.encode(obs)
        values = {"sensory": np.asarray(raw).copy(), **{k: np.asarray(native[k]) for k in
                  ("rate", "chronos", "equinox", "native", "latent")}}
        forwarded = association[-1] if association else native.get("forwarded")
        if forwarded is not None:
            values["association_forwarded"] = np.asarray(forwarded)
        # A fork measures the original NOESIS head in its intended input position.
        fork = deepcopy(stream)
        encoder.send(fork, (event(OBJECT, 0),), True)
        values["noesis_prompt_native"] = fork.native.copy()
        points[delay] = values, stream.n
    return points


def fit(features, labels, kind):
    x = np.asarray(features)
    if kind == "linear":
        head = SymbolReadout(x, labels, 2)
        return lambda value: head.scores(value)
    mean = x.mean(0)
    sd = np.where(x.std(0) > 1e-6, x.std(0), 1.)
    scale = np.sqrt(x.shape[1])

    def mapped(v):
        return quadratic_features(np.clip((np.atleast_2d(v)-mean)/sd, -5, 5)) / scale

    z = mapped(x)
    center = z.mean(0)
    z = z-center
    y = np.asarray(labels, dtype=float)-.5
    coefficient = np.linalg.solve(z@z.T + .2*np.eye(len(z)), y)

    def score(v):
        p = float(np.clip(((mapped(v)-center)@z.T@coefficient)[0] + .5, 0, 1))
        return np.array([1-p, p])
    return score


def probe(name, encoder, original, config, tick):
    delays = config["diagnostic_delays"]
    count = config["diagnostic_pairs_per_partition"]
    dataset = {}
    for partition, seed in config["diagnostic_seeds"].items():
        rng = np.random.default_rng(seed)
        domains = ("matched", "heldout") if partition == "test" else ("matched",)
        for domain in domains:
            episodes = []
            low, high = (0, 4) if domain == "matched" else (8, 16)
            for i in range(count):
                fillers = tuple(event(INTERVENING, int(p)) for p in rng.integers(low, high, size=max(delays)))
                episodes.append([capture(encoder, mode, fillers, delays, tick) for mode in (0, 1)])
            dataset[partition, domain] = episodes
    rows = []
    training = dataset["train", "matched"]
    for delay in delays:
        reps = tuple(training[0][0][delay][0])
        for representation in reps:
            vectors = [pair[mode][delay][0][representation] for pair in training for mode in (0, 1)]
            labels = [mode for _ in training for mode in (0, 1)]
            for kind in ("linear", "quadratic"):
                estimator = fit(vectors, labels, kind)
                for (partition, domain), pairs in dataset.items():
                    if partition == "train":
                        continue
                    correct, distances = 0, []
                    for pair in pairs:
                        a, b = [pair[m][delay][0][representation] for m in (0, 1)]
                        distances.append(float(np.linalg.norm(a-b)/np.sqrt(a.size)))
                        correct += int(estimator(a).argmax() == 0) + int(estimator(b).argmax() == 1)
                    rows.append({"candidate": name, "type": "layer_probe", "partition": partition, "domain": domain,
                                 "delay": delay, "native_observations": pairs[0][0][delay][1],
                                 "representation": representation, "decoder": kind, "n": 2*len(pairs),
                                 "accuracy": correct/(2*len(pairs)), "paired_rms_difference": float(np.mean(distances)),
                                 "feature_width": vectors[0].size})
        for domain in ("matched", "heldout"):
            pairs = dataset["test", domain]
            correct = sum(int(original.temporal.scores(pair[mode][delay][0]["noesis_prompt_native"]).argmax() == mode)
                          for pair in pairs for mode in (0, 1))
            rows.append({"candidate": name, "type": "layer_probe", "partition": "test", "domain": domain,
                         "delay": delay, "native_observations": pairs[0][0][delay][1]+3,
                         "representation": "noesis_final_readout", "decoder": "archived_method_refit",
                         "n": 2*len(pairs), "accuracy": correct/(2*len(pairs))})
    return rows
