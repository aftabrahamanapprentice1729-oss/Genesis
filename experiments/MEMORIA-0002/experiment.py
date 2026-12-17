
from pathlib import Path
from collections import defaultdict
import sys
import csv
import json
import time
import importlib.util

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. EXISTING GENESIS COMPONENTS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "memoria1",
    ROOT / "experiments"
    / "MEMORIA-0001" / "experiment.py"
)

m1 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m1
spec.loader.exec_module(m1)

c2 = m1.c2

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N = 64

SEEDS = [102, 103, 104, 105, 106]

LOADS = [1, 4, 8, 16, 24, 32]

DEGREES = [8, 16, 32, 63]

RULES = ["hebb", "storkey"]

FAMILIES = ["random", "correlated"]

ERASURES = [0.50, 0.75]

CONTROLS = [
    "learned",
    "untrained",
    "wrong_memory"
]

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

# Add conditions in memory only.
# Previous experiment files are unchanged.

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

NOISE_STD = 0.10

ROWS = []
ENCODING = []

METRICS = [

    "completed_hidden_accuracy",

    "completed_full_accuracy",

    "released_full_accuracy",

    "completed_exact",

    "released_exact",

    "identity_correct",

    "identity_margin"
]


# ==========================================
# 2. SIMPLE RATE-NEURON CONTROL
# ==========================================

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


# ==========================================
# 3. CONTROLLED MEMORY PATTERNS
# ==========================================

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


def pattern_sets(seed, family):

    if family == "random":

        pool = m1.pattern_pool(
            seed + 30000, 120
        )

    else:

        pool = related_patterns(
            seed + 40000, 120
        )

    calibration = m1.pattern_pool(
        seed + 50000, 48
    )

    result = {

        "calibration": calibration[:32],

        "validation": calibration[32:],

        "memories": pool[:32],

        "distractors": pool[32:64],

        "novel": pool[64:72]
    }

    # Ensure disjoint experiment groups.

    patterns = np.concatenate(
        list(result.values()),
        axis=0
    )

    keys = {
        tuple(p) for p in patterns
    }

    assert len(keys) == len(patterns)

    assert all(
        tuple(-p) not in keys
        for p in patterns
    )

    assert np.all(
        patterns.sum(axis=1) == 0
    )

    return result


# ==========================================
# 4. NESTED REGULAR CONNECTIVITY
# ==========================================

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


# ==========================================
# 5. LOCAL LEARNING RULES
# ==========================================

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


# ==========================================
# 6. SENSORY ENCODING AND CALIBRATION
# ==========================================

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


# ==========================================
# 7. MATCHED MEMORY TRIALS
# ==========================================

def make_trials(seed, patterns, load):

    P = []
    masks = []
    metadata = []

    ids = (

        list(range(load))

        + list(range(100, 108))
    )

    for pattern_id in ids:

        known = pattern_id < 100

        pattern = (

            patterns["memories"][
                pattern_id
            ]

            if known

            else patterns["novel"][
                pattern_id - 100
            ]
        )

        for erasure in ERASURES:

            rng = np.random.default_rng(

                seed * 100000

                + pattern_id * 100

                + round(erasure * 100)
            )

            visible = np.ones(
                N, dtype=bool
            )

            visible[

                rng.choice(

                    N,

                    round(N * erasure),

                    replace=False
                )

            ] = False

            P.append(pattern)
            masks.append(visible)

            metadata.append({

                "pattern_id": pattern_id,

                "known": int(known),

                "erasure": erasure,

                "repeat": 0
            })

    return (

        np.asarray(P),

        np.asarray(masks),

        metadata
    )


# ==========================================
# 8. BATCHED ASSOCIATIVE RECOLLECTION
# ==========================================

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


# ==========================================
# 9. SCORING AND MEMORY IDENTITY
# ==========================================

def evaluate(
    W,
    architecture,
    frequency_seed,
    calibration,
    patterns,
    trained,
    wrong,
    seed,
    family,
    degree,
    rule,
    load,
    protocol,
    noise=0.0,
    dt=DT
):

    P, visible, metadata = make_trials(

        seed,

        patterns,

        load
    )

    matrices = [

        trained[load],

        np.zeros((N, N)),

        wrong[load]
    ]

    results = recall_all(

        W,

        architecture,

        frequency_seed,

        calibration,

        matrices,

        P,

        visible,

        noise,

        seed + 60000 + load,

        dt
    )

    rows = []

    for control, result, M in zip(

        CONTROLS,

        results,

        matrices
    ):

        records = m1.score(

            result,

            P,

            visible,

            metadata,

            seed,

            architecture,

            degree,

            control,

            load,

            dt
        )

        for i, row in enumerate(records):

            row.update({

                "family": family,

                "degree": degree,

                "rule": rule,

                "protocol": protocol,

                "noise_std": noise,

                "max_abs_weight":
                    float(np.abs(M).max()),

                "weight_rms":
                    float(
                        np.sqrt(
                            np.mean(M ** 2)
                        )
                    )
            })

            # Offline evaluation only.
            #
            # Did recall recover the actual
            # target rather than a similar
            # stored experience?

            if row["known"]:

                target = row["pattern_id"]

                hidden = ~visible[i]

                recovered = result[
                    "completed"
                ][i, hidden]

                similarities = np.mean(

                    patterns["memories"][
                        :load, hidden
                    ]

                    == recovered[None, :],

                    axis=1
                )

                if load == 1:

                    row["identity_correct"] = 1

                    row["identity_margin"] = (
                        float("nan")
                    )

                else:

                    best_rival = np.max(

                        np.delete(

                            similarities,

                            target
                        )
                    )

                    margin = (

                        similarities[target]

                        - best_rival
                    )

                    row["identity_correct"] = (

                        int(margin > 0)
                    )

                    row["identity_margin"] = (

                        float(margin)
                    )

            else:

                row["identity_correct"] = (
                    float("nan")
                )

                row["identity_margin"] = (
                    float("nan")
                )

            rows.append(row)

    return rows


# ==========================================
# 10. PREPARE LEARNED MEMORIES
# ==========================================

def prepare(
    W,
    architecture,
    frequency_seed,
    patterns,
    continuous,
    seed,
    family,
    dt=DT
):

    calibration = calibrate(

        W,

        architecture,

        frequency_seed,

        patterns,

        dt
    )

    def codes(key, sequential):

        X = encode(

            W,

            architecture,

            frequency_seed,

            patterns[key],

            continuous=sequential,

            dt=dt
        )

        assert np.all(np.isfinite(X))

        return m1.activity_code(

            X,

            calibration
        )

    validation = codes(
        "validation", False
    )

    memory_codes = codes(
        "memories", continuous
    )

    wrong_codes = codes(
        "distractors", continuous
    )

    validation_accuracy = np.mean(

        m1.bipolar(validation)

        == patterns["validation"]
    )

    memory_accuracy = np.mean(

        m1.bipolar(memory_codes)

        == patterns["memories"]
    )

    ENCODING.append({

        "seed": seed,

        "architecture": architecture,

        "family": family,

        "continuous": int(continuous),

        "dt_ms": dt,

        "validation_accuracy":
            float(validation_accuracy),

        "memory_encoding_accuracy":
            float(memory_accuracy)
    })

    print(

        f"{architecture:21s} | "

        f"{family:10s} | "

        f"Continuous={continuous} | "

        f"Encoding {memory_accuracy:.2%}",

        flush=True
    )

    return (

        calibration,

        memory_codes,

        wrong_codes
    )


# ==========================================
# 11. VALIDATION
# ==========================================

def self_test():

    W, _ = c2.build_reference(42)

    masks = memory_masks(
        W, 42
    )

    patterns = m1.pattern_pool(
        123, 8
    )

    # Hebbian regression against MEMORIA-1.

    for degree in DEGREES:

        mask = masks[degree]

        actual = memory_checkpoints(

            patterns,

            mask,

            "hebb"
        )[8]

        expected = m1.learn_weights(

            patterns,

            mask
        )

        np.testing.assert_allclose(

            actual,

            expected,

            atol=1e-12
        )

    # Scalar verification of the
    # vectorized Storkey update.

    rng = np.random.default_rng(123)

    for degree in DEGREES:

        mask = masks[degree]

        M = (

            rng.normal(
                0, 0.05, (N, N)
            )

            * mask
        )

        a = patterns[0]

        expected = M.copy()

        for i, j in zip(
            *np.where(mask)
        ):

            hi = sum(

                M[i, k] * a[k]

                for k in range(N)

                if k not in (i, j)
            )

            hj = sum(

                M[j, k] * a[k]

                for k in range(N)

                if k not in (i, j)
            )

            expected[i, j] += (

                a[i] * a[j]

                - a[i] * hj

                - hi * a[j]

            ) / degree

        plasticity_update(

            M,

            a,

            mask,

            "storkey"
        )

        np.testing.assert_allclose(

            M,

            expected,

            atol=1e-12
        )

    # Dense symmetric Storkey weights
    # must remain symmetric.

    M = np.zeros((N, N))

    for p in patterns:

        plasticity_update(

            M,

            p,

            masks[63],

            "storkey"
        )

        np.testing.assert_allclose(
            M, M.T, atol=1e-12
        )

    # Regression against the actual
    # MEMORIA-0001 seed-92 result.

    W, _ = c2.build_reference(92)

    old_patterns = m1.make_patterns(92)

    fseed = 92 + 20000

    cal = m1.calibrate(

        W,

        "EQUINOX",

        fseed,

        old_patterns
    )

    codes = m1.activity_code(

        m1.expose(

            W,

            "EQUINOX",

            fseed,

            old_patterns["memories"][:4]
        ),

        cal
    )

    mask = ~np.eye(N, dtype=bool)

    M = m1.learn_weights(
        codes, mask
    )

    P, visible, meta = m1.make_trials(

        92,

        old_patterns,

        4
    )

    old_result = m1.recall(

        W,

        "EQUINOX",

        fseed,

        cal,

        M,

        P,

        visible
    )

    new_results = recall_all(

        W,

        "EQUINOX",

        fseed,

        cal,

        [M, M, M],

        P,

        visible,

        0.0,

        123
    )

    for result in new_results:

        for key in (

            "initial",

            "completed",

            "released"
        ):

            np.testing.assert_array_equal(

                result[key],

                old_result[key]
            )

        np.testing.assert_allclose(

            result["familiarity"],

            old_result["familiarity"],

            atol=1e-10
        )

    # Confirm the reported four-memory
    # positive-control recall and release.

    records = m1.score(

        old_result,

        P,

        visible,

        meta,

        92,

        "EQUINOX",

        "dense",

        "learned",

        4
    )

    primary = [

        r for r in records

        if r["known"]

        and r["erasure"] == 0.5
    ]

    assert all(

        r["completed_hidden_accuracy"] == 1

        and r["released_full_accuracy"] == 1

        for r in primary
    )

    print(

        "Connectivity, plasticity, "

        "batching and MEMORIA-1 "

        "regressions passed."
    )


# ==========================================
# 12. EXECUTE A CONDITION GRID
# ==========================================

def run_grid(
    W,
    masks,
    architecture,
    frequency_seed,
    patterns,
    prepared,
    seed,
    family,
    degrees,
    loads,
    protocol,
    noise=0.0,
    dt=DT
):

    calibration, codes, wrong_codes = (
        prepared
    )

    for degree in degrees:

        mask = masks[degree]

        for rule in RULES:

            trained = memory_checkpoints(

                codes,

                mask,

                rule
            )

            wrong = memory_checkpoints(

                wrong_codes,

                mask,

                rule
            )

            for load in loads:

                records = evaluate(

                    W,

                    architecture,

                    frequency_seed,

                    calibration,

                    patterns,

                    trained,

                    wrong,

                    seed,

                    family,

                    degree,

                    rule,

                    load,

                    protocol,

                    noise,

                    dt
                )

                ROWS.extend(records)

                if load in (8, 24):

                    primary = [

                        r for r in records

                        if r["known"]

                        and r["control"]
                        == "learned"

                        and r["erasure"] == 0.5
                    ]

                    recall = np.mean([

                        r[
                            "completed_hidden_accuracy"
                        ]

                        for r in primary
                    ])

                    print(

                        f"  {protocol:10s} | "

                        f"d={degree:2d} | "

                        f"{rule:7s} | "

                        f"P={load:2d} | "

                        f"Recall {recall:.2%} | "

                        f"Max weight "

                        f"{np.abs(trained[load]).max():.3f}",

                        flush=True
                    )

            # Representative learned matrices.

            if (

                seed == SEEDS[0]

                and architecture == "EQUINOX"

                and protocol == "continuous"

                and family == "random"
            ):

                np.savez_compressed(

                    RESULTS /

                    f"memory_d{degree}_{rule}.npz",

                    mask=mask,

                    fast_weights=W,

                    M8=trained[8],

                    M16=trained[16],

                    M24=trained[24],

                    M32=trained[32]
                )


# ==========================================
# 13. COMPLETE EXPERIMENT
# ==========================================

def experiment():

    for seed in SEEDS:

        print(

            f"\n=== SEED {seed} ===",

            flush=True
        )

        W, _ = c2.build_reference(seed)

        fseed = seed + 20000

        masks = memory_masks(

            W,

            seed + 10000
        )

        start_row = len(ROWS)

        for family in FAMILIES:

            patterns = pattern_sets(
                seed, family
            )

            # A. Full EQUINOX grid.

            prepared = prepare(

                W,

                "EQUINOX",

                fseed,

                patterns,

                True,

                seed,

                family
            )

            run_grid(

                W, masks,

                "EQUINOX",

                fseed,

                patterns,

                prepared,

                seed,

                family,

                DEGREES,

                LOADS,

                "continuous"
            )

            # B. Feedback noise probe.

            run_grid(

                W, masks,

                "EQUINOX",

                fseed,

                patterns,

                prepared,

                seed,

                family,

                [16, 63],

                [8, 24],

                "noisy",

                noise=NOISE_STD
            )

            # C. Independent encoding control.

            isolated = prepare(

                W,

                "EQUINOX",

                fseed,

                patterns,

                False,

                seed,

                family
            )

            run_grid(

                W, masks,

                "EQUINOX",

                fseed,

                patterns,

                isolated,

                seed,

                family,

                [16, 63],

                [8, 24],

                "isolated"
            )

            # D. Mechanistic controls.

            for architecture in ARCHITECTURES:

                if architecture == "EQUINOX":
                    continue

                prepared_control = prepare(

                    W,

                    architecture,

                    fseed,

                    patterns,

                    True,

                    seed,

                    family
                )

                run_grid(

                    W, masks,

                    architecture,

                    fseed,

                    patterns,

                    prepared_control,

                    seed,

                    family,

                    [16, 63],

                    [8, 24],

                    "continuous"
                )

        # Save completed seeds immediately.

        write_csv(

            f"seed_{seed}.csv",

            ROWS[start_row:]
        )

        print(

            f"Seed {seed} completed. "

            f"Total records: {len(ROWS)}",

            flush=True
        )


# ==========================================
# 14. SUMMARIZE INDEPENDENT SEEDS
# ==========================================

GROUP_KEYS = [

    "architecture",

    "family",

    "degree",

    "rule",

    "load",

    "protocol",

    "erasure",

    "control"
]


def finite_mean(values):

    values = np.asarray(
        values, dtype=float
    )

    good = np.isfinite(values)

    if not good.any():

        return float("nan")

    return float(
        values[good].mean()
    )


def summarize():

    groups = defaultdict(list)

    for r in ROWS:

        key = tuple(
            r[k] for k in GROUP_KEYS
        )

        groups[
            (key, r["seed"])
        ].append(r)

    seed_rows = []

    for (key, seed), records in groups.items():

        known = [

            r for r in records

            if r["known"]
        ]

        novel = [

            r for r in records

            if not r["known"]
        ]

        first = [

            r for r in known

            if r["pattern_id"] == 0
        ]

        item = dict(
            zip(GROUP_KEYS, key)
        )

        item["seed"] = seed

        for metric in METRICS:

            item[metric] = finite_mean([

                r[metric] for r in known
            ])

        item["first_memory_accuracy"] = (

            finite_mean([

                r[
                    "completed_hidden_accuracy"
                ]

                for r in first
            ])
        )

        item["familiarity_auc"] = m1.auc(

            [r["familiarity"] for r in known],

            [r["familiarity"] for r in novel]
        )

        item["max_abs_weight"] = max(

            r["max_abs_weight"]

            for r in records
        )

        seed_rows.append(item)

    aggregate_groups = defaultdict(list)

    for r in seed_rows:

        key = tuple(
            r[k] for k in GROUP_KEYS
        )

        aggregate_groups[key].append(r)

    summary = []

    for key, records in aggregate_groups.items():

        assert len(records) == len(SEEDS)

        item = dict(
            zip(GROUP_KEYS, key)
        )

        for metric in (

            *METRICS,

            "first_memory_accuracy",

            "familiarity_auc",

            "max_abs_weight"
        ):

            item[metric] = finite_mean([

                r[metric] for r in records
            ])

        accuracies = [

            r["completed_hidden_accuracy"]

            for r in records
        ]

        item["seed_std"] = float(

            np.std(
                accuracies,
                ddof=1
            )
        )

        item["worst_seed"] = min(
            accuracies
        )

        summary.append(item)

    write_csv(

        "seed_summary.csv",

        seed_rows
    )

    write_csv(

        "summary.csv",

        summary
    )

    return seed_rows, summary


# ==========================================
# 15. PAIRED MECHANISTIC COMPARISONS
# ==========================================

def paired_analysis(seed_rows):

    lookup = {

        tuple(

            r[k]

            for k in GROUP_KEYS + ["seed"]

        ): r

        for r in seed_rows
    }

    comparisons = []

    for r in seed_rows:

        if r["control"] != "learned":
            continue

        alternatives = [

            (
                "learning",
                {"control": "untrained"}
            ),

            (
                "specificity",
                {"control": "wrong_memory"}
            )
        ]

        if r["rule"] == "storkey":

            alternatives.append((

                "plasticity",

                {"rule": "hebb"}
            ))

        if r["degree"] != 63:

            alternatives.append((

                "connectivity",

                {"degree": 63}
            ))

        if r["architecture"] != "EQUINOX":

            alternatives.append((

                "backbone",

                {"architecture": "EQUINOX"}
            ))

        if r["protocol"] in (
            "noisy", "isolated"
        ):

            alternatives.append((

                "protocol",

                {"protocol": "continuous"}
            ))

        for label, change in alternatives:

            target = {
                **r, **change
            }

            key = tuple(

                target[k]

                for k in GROUP_KEYS + ["seed"]
            )

            if key not in lookup:
                continue

            other = lookup[key]

            item = {

                k: r[k]

                for k in GROUP_KEYS + ["seed"]
            }

            item["comparison"] = label

            item["reference"] = json.dumps(

                change,

                sort_keys=True
            )

            for metric in (

                "completed_hidden_accuracy",

                "released_full_accuracy",

                "identity_correct",

                "familiarity_auc"
            ):

                item[f"delta_{metric}"] = (

                    r[metric]

                    - other[metric]
                )

            comparisons.append(item)

    write_csv(

        "paired.csv",

        comparisons
    )


# ==========================================
# 16. PREDEFINED ENGINEERING SCREEN
# ==========================================

def assess(seed_rows):

    lookup = {

        tuple(

            r[k]

            for k in GROUP_KEYS + ["seed"]

        ): r

        for r in seed_rows
    }

    decisions = []

    for family in FAMILIES:

        for degree in (8, 16, 32):

            for rule in RULES:

                for load in (8, 16, 24, 32):

                    def get(

                        seed,

                        d=degree,

                        learning=rule,

                        control="learned"
                    ):

                        key = (

                            "EQUINOX",

                            family,

                            d,

                            learning,

                            load,

                            "continuous",

                            0.50,

                            control,

                            seed
                        )

                        return lookup[key]

                    a = [
                        get(s) for s in SEEDS
                    ]

                    zero = [

                        get(
                            s,
                            control="untrained"
                        )

                        for s in SEEDS
                    ]

                    wrong = [

                        get(
                            s,
                            control="wrong_memory"
                        )

                        for s in SEEDS
                    ]

                    dense = [

                        get(
                            s,
                            d=63,
                            learning="hebb"
                        )

                        for s in SEEDS
                    ]

                    def values(rows, metric):

                        return np.array([

                            r[metric]

                            for r in rows
                        ])

                    key = (
                        "completed_hidden_accuracy"
                    )

                    accuracy = values(a, key)

                    gain_zero = (

                        accuracy

                        - values(zero, key)
                    )

                    gain_wrong = (

                        accuracy

                        - values(wrong, key)
                    )

                    gap_dense = (

                        accuracy

                        - values(dense, key)
                    )

                    release = values(

                        a,

                        "released_full_accuracy"
                    )

                    identity = values(

                        a,

                        "identity_correct"
                    )

                    criteria = {

                        "recall": bool(

                            accuracy.mean() >= 0.80
                        ),

                        "learning": bool(

                            gain_zero.mean() >= 0.15

                            and np.sum(
                                gain_zero > 0
                            ) >= 4
                        ),

                        "specificity": bool(

                            gain_wrong.mean() >= 0.15

                            and np.sum(
                                gain_wrong > 0
                            ) >= 4
                        ),

                        "near_dense_reference": bool(

                            gap_dense.mean() >= -0.05

                            and np.sum(

                                gap_dense >= -0.05

                            ) >= 4
                        ),

                        "cue_free_retention": bool(

                            release.mean() >= 0.75
                        ),

                        "memory_identity": bool(

                            identity.mean() >= 0.75
                        )
                    }

                    result = {

                        "family": family,

                        "degree": degree,

                        "rule": rule,

                        "load": load,

                        "recall":
                            float(accuracy.mean()),

                        "release":
                            float(release.mean()),

                        "identity":
                            float(identity.mean()),

                        "gain_over_untrained":
                            float(gain_zero.mean()),

                        "gain_over_wrong":
                            float(gain_wrong.mean()),

                        "difference_from_dense_hebb":
                            float(gap_dense.mean()),

                        "criteria": criteria,

                        "passed":
                            all(criteria.values())
                    }

                    decisions.append(result)

                    if load == 8 or result["passed"]:

                        print(

                            json.dumps(result),

                            flush=True
                        )

    with open(

        RESULTS / "decision.json",

        "w"
    ) as f:

        json.dump(

            decisions,

            f,

            indent=4
        )


# ==========================================
# 17. SCIENTIFIC VISUALIZATIONS
# ==========================================

def plots(summary):

    def get(**conditions):

        rows = [

            r for r in summary

            if all(

                r[k] == v

                for k, v in conditions.items()
            )
        ]

        assert len(rows) == 1

        return rows[0]

    # A. Memory capacity for all degrees.

    fig, axes = plt.subplots(

        2, 2,

        figsize=(14, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, rule in enumerate(RULES):

            ax = axes[i, j]

            for degree in DEGREES:

                records = [

                    get(

                        architecture="EQUINOX",

                        family=family,

                        degree=degree,

                        rule=rule,

                        load=load,

                        protocol="continuous",

                        erasure=0.5,

                        control="learned"
                    )

                    for load in LOADS
                ]

                ax.plot(

                    LOADS,

                    [

                        100 * r[
                            "completed_hidden_accuracy"
                        ]

                        for r in records
                    ],

                    marker="o",

                    label=f"degree {degree}"
                )

            ax.axhline(
                50, color="gray", linestyle="--"
            )

            ax.axhline(
                80, color="gray", linestyle=":"
            )

            ax.set_title(
                f"{family} — {rule}"
            )

            ax.set_ylim(0, 105)
            ax.set_xticks(LOADS)

            ax.set_xlabel(
                "Stored experiences"
            )

            ax.set_ylabel(
                "Missing-bit recall (%)"
            )

            ax.legend()

    fig.tight_layout()

    fig.savefig(

        RESULTS / "memory_capacity.png",

        dpi=200
    )

    plt.close(fig)

    # B. First-memory retention.

    fig, axes = plt.subplots(

        1, 2,

        figsize=(14, 6)
    )

    for ax, family in zip(
        axes, FAMILIES
    ):

        for degree in DEGREES:

            for rule in RULES:

                values = [

                    100 * get(

                        architecture="EQUINOX",

                        family=family,

                        degree=degree,

                        rule=rule,

                        load=p,

                        protocol="continuous",

                        erasure=0.5,

                        control="learned"

                    )["first_memory_accuracy"]

                    for p in LOADS
                ]

                ax.plot(

                    LOADS,

                    values,

                    marker="o",

                    linestyle=(

                        "-"

                        if rule == "hebb"

                        else "--"
                    ),

                    label=f"d={degree} {rule}"
                )

        ax.set_ylim(0, 105)
        ax.set_title(family)
        ax.set_xlabel("Stored experiences")
        ax.set_ylabel("First-memory recall (%)")
        ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(

        RESULTS / "forgetting.png",

        dpi=200
    )

    plt.close(fig)

    # C. Backbone comparison.
    # Separate both learning rules.

    fig, axes = plt.subplots(

        2, 2,

        figsize=(16, 10)
    )

    names = list(ARCHITECTURES)

    for i, family in enumerate(FAMILIES):

        for j, rule in enumerate(RULES):

            ax = axes[i, j]

            x = np.arange(len(names))

            for k, load in enumerate((8, 24)):

                values = [

                    100 * get(

                        architecture=name,

                        family=family,

                        degree=63,

                        rule=rule,

                        load=load,

                        protocol="continuous",

                        erasure=0.5,

                        control="learned"

                    )["completed_hidden_accuracy"]

                    for name in names
                ]

                ax.bar(

                    x + (k - 0.5) * 0.35,

                    values,

                    width=0.35,

                    label=f"{load} memories"
                )

            ax.set_xticks(

                x,

                names,

                rotation=25,

                ha="right"
            )

            ax.set_title(
                f"{family} — {rule}"
            )

            ax.set_ylim(0, 105)
            ax.legend()

    fig.tight_layout()

    fig.savefig(

        RESULTS / "backbone_comparison.png",

        dpi=200
    )

    plt.close(fig)

    # D. Related-memory identity.

    fig, axes = plt.subplots(

        1, 2,

        figsize=(14, 6)
    )

    for ax, rule in zip(
        axes, RULES
    ):

        for degree in DEGREES:

            values = [

                100 * get(

                    architecture="EQUINOX",

                    family="correlated",

                    degree=degree,

                    rule=rule,

                    load=p,

                    protocol="continuous",

                    erasure=0.5,

                    control="learned"

                )["identity_correct"]

                for p in LOADS
            ]

            ax.plot(

                LOADS,

                values,

                marker="o",

                label=f"degree {degree}"
            )

        ax.set_title(rule)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Stored experiences")
        ax.set_ylabel("Correct memory identity (%)")
        ax.legend()

    fig.tight_layout()

    fig.savefig(

        RESULTS / "memory_identity.png",

        dpi=200
    )

    plt.close(fig)

    # E. Noise and continuous encoding.

    fig, axes = plt.subplots(

        2, 2,

        figsize=(13, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, rule in enumerate(RULES):

            ax = axes[i, j]

            labels = [

                "continuous",

                "isolated",

                "noisy"
            ]

            x = np.arange(len(labels))

            for k, degree in enumerate(
                (16, 63)
            ):

                values = [

                    100 * get(

                        architecture="EQUINOX",

                        family=family,

                        degree=degree,

                        rule=rule,

                        load=24,

                        protocol=protocol,

                        erasure=0.5,

                        control="learned"

                    )["completed_hidden_accuracy"]

                    for protocol in labels
                ]

                ax.bar(

                    x + (k - 0.5) * 0.35,

                    values,

                    width=0.35,

                    label=f"degree {degree}"
                )

            ax.set_xticks(x, labels)
            ax.set_ylim(0, 105)
            ax.set_title(f"{family} — {rule}")
            ax.legend()

    fig.tight_layout()

    fig.savefig(

        RESULTS / "robustness.png",

        dpi=200
    )

    plt.close(fig)

    # F. Actual associative matrices.

    fig, axes = plt.subplots(

        2, 4,

        figsize=(15, 8)
    )

    for i, rule in enumerate(RULES):

        for j, degree in enumerate(DEGREES):

            with np.load(

                RESULTS /

                f"memory_d{degree}_{rule}.npz"

            ) as data:

                M = data["M24"]

            limit = max(
                np.abs(M).max(), 1e-8
            )

            image = axes[i, j].imshow(

                M,

                cmap="RdBu_r",

                vmin=-limit,

                vmax=limit
            )

            axes[i, j].set_title(

                f"{rule}, d={degree}\n"

                f"max={limit:.3f}"
            )

            fig.colorbar(

                image,

                ax=axes[i, j],

                fraction=0.046
            )

    fig.tight_layout()

    fig.savefig(

        RESULTS / "learned_connections.png",

        dpi=200
    )

    plt.close(fig)

    # G. Familiarity discrimination.

    fig, axes = plt.subplots(

        1, 2,

        figsize=(14, 6)
    )

    for ax, family in zip(
        axes, FAMILIES
    ):

        for degree in DEGREES:

            for rule in RULES:

                values = [

                    get(

                        architecture="EQUINOX",

                        family=family,

                        degree=degree,

                        rule=rule,

                        load=p,

                        protocol="continuous",

                        erasure=0.5,

                        control="learned"

                    )["familiarity_auc"]

                    for p in LOADS
                ]

                ax.plot(

                    LOADS,

                    values,

                    marker="o",

                    label=f"d={degree} {rule}"
                )

        ax.axhline(

            0.5,

            color="gray",

            linestyle="--"
        )

        ax.set_ylim(0, 1.05)
        ax.set_title(family)
        ax.set_xlabel("Stored experiences")
        ax.set_ylabel("Familiarity AUROC")
        ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(

        RESULTS / "familiarity.png",

        dpi=200
    )

    plt.close(fig)


# ==========================================
# 18. SAVE AND EXECUTE
# ==========================================

def write_csv(filename, rows):

    assert rows

    with open(

        RESULTS / filename,

        "w",

        newline=""
    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(rows)


def save_config():

    config = {

        "experiment": "MEMORIA-0002",

        "neurons": N,

        "seeds": SEEDS,

        "loads": LOADS,

        "degrees": DEGREES,

        "rules": RULES,

        "families": FAMILIES,

        "erasures": ERASURES,

        "architectures": ARCHITECTURES,

        "controls": CONTROLS,

        "dt_ms": DT,

        "rate_tau_ms": RATE_TAU_MS,

        "feedback_noise_std": NOISE_STD,

        "memory_gain": m1.MEMORY_GAIN,

        "continuous_encoding": True,

        "fast_backbone_plasticity": False,

        "learning_windows_explicit": True,

        "associative_weight_clipping": False,

        "main_condition_batches": 960,

        "cues_per_pattern_per_erasure": 1
    }

    with open(

        Path(__file__).parent

        / "config.json",

        "w"
    ) as f:

        json.dump(
            config, f, indent=4
        )


def main():

    start = time.perf_counter()

    print(
        "\n=== MEMORIA-0002 VALIDATION ==="
    )

    self_test()

    save_config()

    experiment()

    # Every trial must have a unique key.

    keys = [

        "seed",

        "architecture",

        "family",

        "degree",

        "rule",

        "load",

        "protocol",

        "control",

        "pattern_id",

        "erasure",

        "repeat"
    ]

    unique = {

        tuple(
            r[k] for k in keys
        )

        for r in ROWS
    }

    assert len(unique) == len(ROWS)

    write_csv(
        "evaluations.csv", ROWS
    )

    write_csv(
        "encoding.csv", ENCODING
    )

    seed_rows, summary = summarize()

    paired_analysis(seed_rows)

    print(
        "\n=== DECISION CRITERIA ==="
    )

    assess(seed_rows)

    plots(summary)

    print(

        "\nRecall trial records:",

        len(ROWS)
    )

    print(

        "Aggregate groups:",

        len(summary)
    )

    print(

        "Elapsed seconds:",

        time.perf_counter() - start
    )

    print(
        "MEMORIA-0002 completed."
    )


if __name__ == "__main__":

    main()
