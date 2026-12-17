"""Extracted from experiments/MEMORIA-0003/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from collections import defaultdict
import sys
import csv
import json
import time
import numpy as np
from . import _memory_rules as m2

m1 = m2.m1

c2 = m2.c2

N = 64

DT = 1.0

NOVELTY_THRESHOLD = 0.20

STABLE_BITS = 4

STREAM_MEMORY_GAIN = 0.025

WEIGHT_LIMIT = 2.0

SYSTEMS = {
    "EQUINOX-S63": ("EQUINOX", 63),
    "EQUINOX-S32": ("EQUINOX", 32),
    "RATE-S63": ("RATE", 63)
}

def novelty_score(M, a):

    field = M @ a

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(field)
    )

    if denominator < 1e-12:

        return 1.0

    alignment = np.dot(
        a, field
    ) / denominator

    alignment = np.clip(
        alignment, -1.0, 1.0
    )

    return float(1.0 - alignment)

class InternalGate:

    def __init__(self):

        self.previous = None
        self.latched = False

    def observe(self, a):

        if self.previous is None:

            changes = N
            eligible = False

        else:

            changes = int(
                np.count_nonzero(
                    a != self.previous
                )
            )

            if changes > STABLE_BITS:

                self.latched = False

            eligible = (
                changes <= STABLE_BITS
                and not self.latched
            )

        if eligible:

            # Each detected stable episode
            # receives one gating opportunity.
            self.latched = True

        self.previous = a.copy()

        return eligible, changes

def update_memory(M, a, mask):

    m2.plasticity_update(
        M, a, mask, "storkey"
    )

    clipped = int(
        np.count_nonzero(
            np.abs(M) > WEIGHT_LIMIT
        )
    )

    # Prevent uncontrolled long-term
    # growth of individual weight values.
    np.clip(
        M,
        -WEIGHT_LIMIT,
        WEIGHT_LIMIT,
        out=M
    )

    assert not np.any(M[~mask])
    assert np.all(np.isfinite(M))

    return clipped

def run_stream(
    W,
    architecture,
    fseed,
    calibration,
    mask,
    currents,
    phase_ends,
    policy,
    schedule=None
):

    brain = m2.make_brain(
        W,
        architecture,
        fseed,
        batch=1,
        dt=DT
    )

    M = np.zeros((N, N))

    gate = InternalGate()

    previous_activity = np.zeros(N)

    logs = []
    codes = []
    snapshots = {}

    phase_index = {
        t: i for i, t in enumerate(
            phase_ends
        )
    }

    if schedule is None:
        schedule = set()

    # No reset anywhere inside this loop.
    #
    # The selective learner receives only
    # sensory currents and neural states.
    # Pattern IDs are not available here.

    for t, sensory in enumerate(currents):

        # Feedback from the preceding
        # neural state is strictly causal.

        feedback = (
            STREAM_MEMORY_GAIN
            * np.tanh(
                M @ previous_activity
            )
        )

        current = np.clip(
            sensory + feedback,
            0.0,
            0.50
        )[None, :]

        features = m1.window(
            brain, current
        )

        activity = m1.activity_code(
            features, calibration
        )[0]

        a = m1.bipolar(activity)

        eligible, changes = gate.observe(a)

        novelty = novelty_score(M, a)

        if policy == "selective":

            learn = (
                eligible
                and novelty > NOVELTY_THRESHOLD
            )

        elif policy == "stable":

            learn = eligible

        elif policy == "always":

            learn = True

        elif policy in ("oracle", "yoked"):

            learn = t in schedule

        elif policy == "frozen":

            learn = False

        else:

            raise ValueError(policy)

        clipped = 0

        if learn:

            clipped = update_memory(
                M, a, mask
            )

        previous_activity = activity.copy()

        codes.append(a.copy())

        logs.append({
            "tick": t,
            "eligible": int(eligible),
            "novelty": novelty,
            "changed_bits": changes,
            "update": int(learn),
            "clipped_weights": clipped,
            "max_abs_weight": float(
                np.abs(M).max()
            ),
            "weight_rms": float(
                np.sqrt(np.mean(M ** 2))
            ),
            "mean_abs_feedback": float(
                np.abs(feedback).mean()
            )
        })

        # Checkpoint recording only.
        # It does not affect the learner.
        if t in phase_index:

            snapshots[
                phase_index[t]
            ] = M.copy()

    if policy == "frozen":

        assert not np.any(M)

    assert len(snapshots) == 2

    return {
        "logs": logs,
        "codes": np.asarray(codes),
        "snapshots": snapshots
    }

# The original associative rules are kept separate from the oscillator state.
# run_stream is the historical MEMORIA-0003 learning implementation.
from ._memory_rules import memory_masks, plasticity_update, memory_checkpoints, recall_all


def EquinoxS(W, frequency_seed, degree=63, batch=1, dt=DT):
    """Return the oscillator and mask; memory is a separate learned matrix."""
    if degree not in (32, 63):
        raise ValueError("Historical EQUINOX-S degrees are 32 and 63")
    return (m2.make_brain(W, "EQUINOX", frequency_seed, batch, dt),
            memory_masks(W, frequency_seed)[degree])
