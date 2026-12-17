"""Extracted from experiments/MEMORIA-0002/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from collections import defaultdict
import sys
import csv
import json
import time
import numpy as np
from . import _memory_encoding as m1

c2 = m1.c2

N = 64

LOADS = [1, 4, 8, 16, 24, 32]

DEGREES = [8, 16, 32, 63]

ARCHITECTURES = {

    "EQUINOX": "PHASE_mean",

    "EQUINOX_uncoupled":
        "MEMORIA_EQ_UNCOUPLED",

    "LINEAR_coupled":
        "MEMORIA_LINEAR_COUPLED",

    "LINEAR_uncoupled":
        "MEMORIA_LINEAR_UNCOUPLED",

    "RATE": None
}

c2.SPECS["MEMORIA_EQ_UNCOUPLED"] = (
    c2.condition(
        mu=-0.0085,
        coupled=False
    )
)

c2.SPECS["MEMORIA_LINEAR_COUPLED"] = (
    c2.condition(
        mu=-0.0085,
        beta=0.0,
        coupled=True
    )
)

c2.SPECS["MEMORIA_LINEAR_UNCOUPLED"] = (
    c2.condition(
        mu=-0.0085,
        beta=0.0,
        coupled=False
    )
)

DT = 1.0

RATE_TAU_MS = 20.0

class RateBrain:

    def __init__(self, batch):

        self.batch = batch

        self.r = np.zeros(
            (batch, N)
        )

        self.decay = np.exp(
            -20.0 / RATE_TAU_MS
        )

    def interval(self, current):

        # Exact integration under constant
        # input over a 20 ms interval.
        #
        # dr/dt = (I - r) / tau

        self.r = (

            self.decay * self.r

            + (1.0 - self.decay)
            * current
        )

        return np.concatenate(

            [
                self.r,

                np.zeros_like(self.r)
            ],

            axis=1
        )

def make_brain(
    W,
    architecture,
    frequency_seed,
    batch,
    dt=DT
):

    if architecture == "RATE":

        return RateBrain(batch)

    return c2.Brain(

        W,

        ARCHITECTURES[architecture],

        frequency_seed,

        dt=dt,

        batch=batch
    )

def related_patterns(seed, count):

    rng = np.random.default_rng(seed)

    prototypes = m1.pattern_pool(
        seed + 10000, 4
    )

    patterns = []
    seen = set()

    for i in range(count):

        prototype = prototypes[i % 4]

        positive = np.flatnonzero(
            prototype == 1
        )

        negative = np.flatnonzero(
            prototype == -1
        )

        while True:

            p = prototype.copy()

            # Eight bit changes.
            # Maintain 32 positive and
            # 32 negative sensory bits.

            indices = np.concatenate([

                rng.choice(
                    positive,
                    4,
                    replace=False
                ),

                rng.choice(
                    negative,
                    4,
                    replace=False
                )
            ])

            p[indices] *= -1

            key = tuple(p)

            if (
                key not in seen
                and tuple(-p) not in seen
            ):

                seen.add(key)
                patterns.append(p)
                break

    return np.asarray(patterns)

def memory_masks(W, seed):

    rng = np.random.default_rng(seed)

    A = W != 0

    masks = {
        8: A.copy()
    }

    # Each extra perfect matching adds
    # one incoming and outgoing edge
    # to every neuron.

    for degree in range(9, 33):

        owner = np.full(
            N, -1, dtype=int
        )

        orders = [

            rng.permutation(

                np.flatnonzero(

                    ~A[i]

                    & (np.arange(N) != i)
                )
            )

            for i in range(N)
        ]

        def augment(i, seen):

            for j in orders[i]:

                if seen[j]:
                    continue

                seen[j] = True

                if (
                    owner[j] < 0

                    or augment(
                        owner[j], seen
                    )
                ):

                    owner[j] = i

                    return True

            return False

        for i in rng.permutation(N):

            assert augment(

                i,

                np.zeros(N, dtype=bool)
            )

        assert np.all(owner >= 0)

        A[
            owner,
            np.arange(N)
        ] = True

        if degree in (16, 32):

            masks[degree] = A.copy()

    masks[63] = ~np.eye(
        N, dtype=bool
    )

    previous = np.zeros(
        (N, N), dtype=bool
    )

    for degree in DEGREES:

        mask = masks[degree]

        assert mask.sum() == N * degree

        assert np.all(
            mask.sum(axis=0) == degree
        )

        assert np.all(
            mask.sum(axis=1) == degree
        )

        assert not np.diag(mask).any()

        assert np.all(
            mask[previous]
        )

        previous = mask

    return masks

def plasticity_update(
    M,
    activity,
    mask,
    rule
):

    a = m1.bipolar(activity)

    degree = mask.sum(axis=1)

    outer = np.outer(a, a)

    if rule == "hebb":

        change = outer

    elif rule == "storkey":

        # Current local fields.

        h = M @ a

        # H[i,j] excludes the contribution
        # of neuron j to neuron i.

        H = (

            h[:, None]

            - M * a[None, :]
        )

        change = (

            outer

            - a[:, None] * H.T

            - H * a[None, :]
        )

    else:

        raise ValueError(rule)

    M += (

        change

        * mask

        / degree[:, None]
    )

    np.fill_diagonal(M, 0.0)

    if not np.all(np.isfinite(M)):

        raise FloatingPointError(

            f"Unstable weights: {rule}"
        )

    assert not np.any(
        M[~mask]
    )

def memory_checkpoints(
    codes,
    mask,
    rule
):

    M = np.zeros(
        (N, N)
    )

    checkpoints = {}

    for p, activity in enumerate(
        codes, start=1
    ):

        plasticity_update(

            M,

            activity,

            mask,

            rule
        )

        if p in LOADS:

            checkpoints[p] = M.copy()

    return checkpoints

def encode(
    W,
    architecture,
    frequency_seed,
    patterns,
    continuous=False,
    dt=DT
):

    current = m1.sensory_current(
        patterns
    )

    if not continuous:

        brain = make_brain(

            W,

            architecture,

            frequency_seed,

            len(patterns),

            dt
        )

        m1.window(brain, current)

        return m1.window(
            brain, current
        )

    brain = make_brain(

        W,

        architecture,

        frequency_seed,

        1,

        dt
    )

    responses = []

    # Crucially: no reset inside this loop.

    for cue in current:

        cue = cue[None, :]

        m1.window(brain, cue)

        response = m1.window(
            brain, cue
        )

        responses.append(
            response[0]
        )

    return np.asarray(responses)

def calibrate(
    W,
    architecture,
    frequency_seed,
    patterns,
    dt=DT
):

    P = patterns["calibration"]

    X = encode(

        W,

        architecture,

        frequency_seed,

        P,

        dt=dt
    )

    scale = X.std(axis=0)

    scale = np.where(

        scale > 1e-6,

        scale,

        1.0
    )

    X = X / scale

    positive = np.empty((N, 2))
    negative = np.empty((N, 2))

    for i in range(N):

        positive[i] = X[
            P[:, i] == 1, i
        ].mean(axis=0)

        negative[i] = X[
            P[:, i] == -1, i
        ].mean(axis=0)

    difference = positive - negative

    return {

        "scale": scale,

        "center": (
            positive + negative
        ) / 2,

        "direction": (

            2 * difference

            / np.maximum(

                np.sum(

                    difference ** 2,

                    axis=1,

                    keepdims=True
                ),

                1e-8
            )
        )
    }

def recall_all(
    W,
    architecture,
    frequency_seed,
    calibration,
    matrices,
    P,
    visible,
    noise,
    noise_seed,
    dt=DT
):

    count = len(P)

    # All three controls run simultaneously.
    # Each retains its own neural state.

    brain = make_brain(

        W,

        architecture,

        frequency_seed,

        3 * count,

        dt
    )

    Ms = np.stack(matrices)

    before = Ms.copy()

    cue = np.where(

        visible,

        m1.sensory_current(P),

        m1.MID
    )

    cue = np.tile(
        cue, (3, 1)
    )

    visible_all = np.tile(
        visible, (3, 1)
    )

    rng = np.random.default_rng(
        noise_seed
    )

    def measure(current):

        features = m1.window(
            brain, current
        )

        activity = m1.activity_code(

            features,

            calibration
        )

        if noise > 0:

            # Matched noise is applied to
            # local measured activity.
            #
            # This is feedback/readout noise,
            # not intrinsic oscillator noise.

            perturbation = rng.normal(

                0,

                noise,

                size=(count, N)
            )

            activity = np.clip(

                activity

                + np.tile(
                    perturbation,
                    (3, 1)
                ),

                -1.0,

                1.0
            )

        return activity

    m1.window(brain, cue)

    initial = measure(cue)

    activity = initial.copy()

    def field(a):

        a = a.reshape(
            3, count, N
        )

        result = np.matmul(

            a,

            Ms.transpose(0, 2, 1)
        )

        return result.reshape(
            3 * count, N
        )

    a_visible = initial * visible_all

    familiarity = (

        np.sum(

            a_visible * field(a_visible),

            axis=1
        )

        / visible_all.sum(axis=1)
    )

    for _ in range(m1.RECALL_CYCLES):

        current = np.clip(

            m1.MID

            + m1.MEMORY_GAIN

            * np.tanh(field(activity)),

            0.0,

            0.50
        )

        current = np.where(

            visible_all,

            cue,

            current
        )

        activity = measure(current)

    completed = activity.copy()

    # Release all cue-specific information.

    for _ in range(m1.RELEASE_CYCLES):

        current = np.clip(

            m1.MID

            + m1.MEMORY_GAIN

            * np.tanh(field(activity)),

            0.0,

            0.50
        )

        activity = measure(current)

    np.testing.assert_array_equal(

        Ms,

        before
    )

    output = []

    for i in range(3):

        sl = slice(
            i * count,
            (i + 1) * count
        )

        output.append({

            "initial":
                m1.bipolar(initial[sl]),

            "completed":
                m1.bipolar(completed[sl]),

            "released":
                m1.bipolar(activity[sl]),

            "familiarity":
                familiarity[sl]
        })

    return output
