"""Extracted from experiments/PREDICTION-0003B/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import argparse
import sys
import copy
import json
import time
import numpy as np
from . import _context as p3

p2 = p3.p2

p1 = p3.p1

ch = p3.ch

def collect(
    W, seed, patterns,
    encoder, memory,
    ids, noise, rng,
    budget, cache,
    clean_reference=False
):

    truth = patterns[ids]

    observations = p3.repeated_observations(
        truth, noise, rng
    )

    result = p3.perception(
        W, seed, encoder, memory,
        observations, budget
    )

    forwarded = (
        truth if clean_reference
        else result["modes"]["contextual"]
    )

    forwarded = np.asarray(
        forwarded, dtype=np.int8
    )

    ce, cached = p3.neural_features(
        W, seed, forwarded,
        budget, cache
    )

    C = ce[2:-1, :128]
    E = ce[2:-1, 128:]

    R = np.column_stack((
        result["mean_rate"],
        forwarded
    ))[2:-1]

    exact = np.all(
        forwarded == truth, axis=1
    )

    # All labels below describe events
    # already observed by time t.

    labels = {
        "current": ids[2:-1],
        "lag2": ids[:-3],
        "xor": ids[2:-1] ^ ids[:-3]
    }

    assert len(C) == len(ids) - 3

    return {
        "C": C,
        "E": E,
        "R": R,
        "CE": np.column_stack((C, E)),
        "CER": np.column_stack((C, E, R)),
        "history": p3.history_features(ids),
        "labels": labels,
        "cached": cached,
        "perception_exact": float(exact.mean()),
        "perception_bits": float(
            np.mean(forwarded == truth)
        ),
        "both_relevant_events_exact": float(
            np.mean(exact[2:-1] & exact[:-3])
        ),
        "contextual_exact": float(
            np.mean(
                np.all(
                    result["modes"]["contextual"]
                    == truth,
                    axis=1
                )
            )
        )
    }

class Head:

    def __init__(self, X, y, seed):

        self.fusion = p1.Fusion(
            X, "full", seed
        )

        Z = self.fusion.transform(X)

        self.predictor = p1.Predictor(Z, y)

    def scores(self, X):

        Z = self.fusion.transform(X)

        return Z @ self.predictor.W

    def predict(self, X):

        return self.scores(X).argmax(axis=1)

def fit_probes(train, split, seed):

    heads = {}

    specifications = [
        ("C", "current"),
        ("C", "lag2"),
        ("E", "current"),
        ("E", "lag2"),
        ("E", "xor"),
        ("CE", "xor")
    ]

    for branch, label in specifications:

        heads[(branch, label)] = Head(
            train[branch][:split],
            train["labels"][label][:split],
            seed
        )

    return heads

class PCA:

    def __init__(self, X, components):

        self.mean = X.mean(axis=0)

        self.std = np.where(
            X.std(axis=0) > 1e-8,
            X.std(axis=0),
            1.0
        )

        Z = np.clip(
            (X - self.mean) / self.std,
            -8.0, 8.0
        )

        _, singular, Vt = np.linalg.svd(
            Z, full_matrices=False
        )

        self.V = Vt[:components].T

        self.scale = np.maximum(
            singular[:components]
            / np.sqrt(len(X)),
            1e-6
        )

    def transform(self, X):

        Z = np.clip(
            (X - self.mean) / self.std,
            -8.0, 8.0
        )

        return np.clip(
            (Z @ self.V) / self.scale,
            -6.0, 6.0
        )

def quadratic_features(X):

    i, j = np.triu_indices(X.shape[1])

    products = X[:, i] * X[:, j]

    return np.column_stack((X, products))

def factorized_features(data, heads):

    # Learned estimates of past events.
    # These are NOT the true test labels.

    past = heads[("C", "lag2")].scores(
        data["C"]
    )

    present = heads[("E", "current")].scores(
        data["E"]
    )

    past = np.clip(past, -2.0, 2.0)
    present = np.clip(present, -2.0, 2.0)

    products = (
        past[:, :, None]
        * present[:, None, :]
    ).reshape(len(past), 16)

    # No XOR formula is supplied
    # to the prediction learner.

    return np.column_stack((
        past, present, products
    ))

def make_feature_sets(
    data, pca_c, pca_e, heads
):

    compressed = np.column_stack((
        pca_c.transform(data["C"]),
        pca_e.transform(data["E"])
    ))

    return {
        "CER_linear128": data["CER"],
        "CER_linear_full": data["CER"],

        "CE_linear128": data["CE"],
        "CE_linear_full": data["CE"],

        "CE_PCA_linear": compressed,

        "CE_quadratic128":
            quadratic_features(compressed),

        "learned_history":
            factorized_features(data, heads),

        "explicit_history":
            data["history"]
    }

def feature_budget(model):

    if model.endswith("_full"):
        return "full"

    return "128"
