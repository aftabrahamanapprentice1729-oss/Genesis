
from pathlib import Path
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
# 1. IMPORT EXISTING GENESIS COMPONENTS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "complexus2",
    ROOT / "experiments"
    / "COMPLEXUS-0002"
    / "experiment.py"
)

c2 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = c2
spec.loader.exec_module(c2)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N = 64

SEEDS = [92, 93, 94, 95, 96]

ARCHITECTURES = {
    "NEXUS": "NEXUS",
    "EQUINOX": "PHASE_mean",
    "PHASE_active": "PHASE_active_uncoupled"
}

LOADS = [1, 4, 8]
ERASURES = [0.50, 0.75]

BUDGETS = ["sparse", "dense"]

CONTROLS = [
    "learned",
    "untrained",
    "wrong_memory"
]

REPEATS = 2

DT = 1.0

WINDOW_MS = 100
INTERVALS = 5

RECALL_CYCLES = 5
RELEASE_CYCLES = 3

LOW = 0.08
HIGH = 0.36

MID = (LOW + HIGH) / 2
HALF_RANGE = (HIGH - LOW) / 2

MEMORY_GAIN = 0.28

ROWS = []
CALIBRATION = []
CONVERGENCE = []


# ==========================================
# 2. INDEPENDENT SENSORY EXPERIENCES
# ==========================================

def pattern_pool(seed, count):

    rng = np.random.default_rng(seed)

    patterns = []
    used = set()

    while len(patterns) < count:

        p = np.ones(N)

        p[rng.choice(
            N, N // 2, replace=False
        )] = -1

        key = tuple(p)

        inverse = tuple(-p)

        # Avoid duplicates and exact complements.

        if key in used or inverse in used:
            continue

        used.add(key)
        patterns.append(p)

    return np.asarray(patterns)


def make_patterns(seed):

    pool = pattern_pool(
        seed + 10000,
        80
    )

    return {
        "calibration": pool[:32],
        "validation": pool[32:48],
        "memories": pool[48:56],
        "distractors": pool[56:64],
        "novel": pool[64:72]
    }


def sensory_current(patterns):

    return MID + HALF_RANGE * patterns


# ==========================================
# 3. MEASURE LOCAL NEURAL ACTIVITY
# ==========================================

def make_brain(
    W, architecture, frequency_seed,
    batch, dt=DT
):

    return c2.Brain(
        W,
        ARCHITECTURES[architecture],
        frequency_seed,
        dt=dt,
        batch=batch
    )


def window(brain, current):

    """
    Average local neural responses over
    a fixed 100 ms observation window.

    LIF:
        spike count and membrane potential

    Oscillator:
        real and imaginary state
    """

    result = np.zeros(
        (brain.batch, 2 * N)
    )

    for _ in range(INTERVALS):

        result += brain.interval(
            current
        )

    result /= INTERVALS

    features = np.stack(
        [
            result[:, :N],
            result[:, N:]
        ],
        axis=-1
    )

    assert features.shape == (
        brain.batch, N, 2
    )

    return features


def expose(
    W, architecture, frequency_seed,
    patterns, dt=DT
):

    brain = make_brain(
        W,
        architecture,
        frequency_seed,
        len(patterns),
        dt
    )

    current = sensory_current(patterns)

    # Each batch element is an independent,
    # initially reset neural system.

    window(brain, current)

    return window(brain, current)


# ==========================================
# 4. LOCAL ACTIVITY NORMALIZATION
# ==========================================

def calibrate(
    W, architecture, frequency_seed,
    patterns, dt=DT
):

    X = expose(
        W,
        architecture,
        frequency_seed,
        patterns["calibration"],
        dt
    )

    P = patterns["calibration"]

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

    center = (
        positive + negative
    ) / 2

    difference = positive - negative

    direction = (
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

    return {
        "scale": scale,
        "center": center,
        "direction": direction
    }


def activity_code(features, calibration):

    X = (
        features / calibration["scale"]
        - calibration["center"]
    )

    response = np.sum(
        X * calibration["direction"],
        axis=-1
    )

    return np.clip(
        response, -1.0, 1.0
    )


def bipolar(x):

    return np.where(
        x >= 0, 1.0, -1.0
    )


# ==========================================
# 5. EXPERIENCE-DEPENDENT PLASTICITY
# ==========================================

def connection_mask(W, budget):

    if budget == "sparse":

        mask = W != 0

        assert mask.sum() == 512

    elif budget == "dense":

        mask = np.ones(
            (N, N),
            dtype=bool
        )

        np.fill_diagonal(mask, False)

        assert mask.sum() == N * (N - 1)

    else:
        raise ValueError(budget)

    assert not np.any(
        np.diag(mask)
    )

    return mask


class AssociativeMemory:

    def __init__(self, mask):

        self.mask = mask.copy()

        self.M = np.zeros(
            (N, N),
            dtype=float
        )

        self.degree = np.maximum(
            mask.sum(axis=1),
            1
        )

        self.experiences = 0

    def learn(self, activity):

        a = bipolar(activity)

        update = (
            np.outer(a, a)
            / self.degree[:, None]
        )

        self.M += (
            update * self.mask
        )

        np.fill_diagonal(
            self.M, 0
        )

        self.experiences += 1

        assert np.all(
            np.isfinite(self.M)
        )

        assert not np.any(
            self.M[~self.mask]
        )

    def feedback(self, activity):

        field = activity @ self.M.T

        return (
            MEMORY_GAIN
            * np.tanh(field)
        )


def learn_weights(codes, mask):

    memory = AssociativeMemory(mask)

    for activity in codes:

        memory.learn(activity)

    return memory.M.copy()


def snapshots(codes, mask):

    memory = AssociativeMemory(mask)

    saved = {}

    for i, activity in enumerate(
        codes, start=1
    ):

        memory.learn(activity)

        if i in LOADS:

            saved[i] = memory.M.copy()

    return saved


# ==========================================
# 6. MATCHED PARTIAL CUES
# ==========================================

def make_trials(seed, patterns, load):

    full_patterns = []
    visible_masks = []
    metadata = []

    ids = (
        list(range(load))
        + list(range(8, 16))
    )

    for pattern_id in ids:

        known = pattern_id < 8

        p = (
            patterns["memories"][pattern_id]
            if known
            else patterns["novel"][pattern_id - 8]
        )

        for erasure in ERASURES:

            for repeat in range(REPEATS):

                trial_seed = (
                    seed * 100000
                    + pattern_id * 100
                    + round(erasure * 100)
                    + repeat
                )

                rng = np.random.default_rng(
                    trial_seed
                )

                hidden = rng.choice(
                    N,
                    round(erasure * N),
                    replace=False
                )

                visible = np.ones(
                    N, dtype=bool
                )

                visible[hidden] = False

                full_patterns.append(p)

                visible_masks.append(
                    visible
                )

                metadata.append({
                    "pattern_id": pattern_id,
                    "known": int(known),
                    "erasure": erasure,
                    "repeat": repeat
                })

    return (
        np.asarray(full_patterns),
        np.asarray(visible_masks),
        metadata
    )


# ==========================================
# 7. RECOLLECTION FROM A RESET BRAIN
# ==========================================

def familiarity_score(activity, visible, M):

    a = activity * visible

    return (
        np.sum(
            a * (a @ M.T),
            axis=1
        )
        / visible.sum(axis=1)
    )


def recall(
    W,
    architecture,
    frequency_seed,
    calibration,
    M,
    P,
    visible,
    dt=DT
):

    # No neural activity from learning survives.
    # Construct a completely fresh brain.

    brain = make_brain(
        W,
        architecture,
        frequency_seed,
        len(P),
        dt
    )

    for state in brain.snapshot():

        assert np.all(
            np.isfinite(state)
        )

    assert np.all(brain.z == 0)
    assert np.all(brain.J == 0)
    assert np.all(brain.V == -70)
    assert np.all(brain.remaining == 0)

    # The full pattern is used only to construct
    # the visible stimulus and calculate scores.

    cue = np.where(
        visible,
        sensory_current(P),
        MID
    )

    window(brain, cue)

    initial = activity_code(
        window(brain, cue),
        calibration
    )

    familiarity = familiarity_score(
        initial,
        visible,
        M
    )

    activity = initial.copy()

    trajectory = [
        bipolar(activity)
    ]

    original_M = M.copy()

    for _ in range(RECALL_CYCLES):

        field = activity @ M.T

        current = np.clip(
            MID
            + MEMORY_GAIN
            * np.tanh(field),
            0.0,
            0.50
        )

        # Keep the visible part of the cue
        # clamped. Hidden values are never supplied.

        current = np.where(
            visible, cue, current
        )

        activity = activity_code(
            window(brain, current),
            calibration
        )

        trajectory.append(
            bipolar(activity)
        )

    completed = activity.copy()

    # Now remove ALL cue-specific information.
    # A common tonic current MID remains.

    for _ in range(RELEASE_CYCLES):

        field = activity @ M.T

        current = np.clip(
            MID
            + MEMORY_GAIN
            * np.tanh(field),
            0.0,
            0.50
        )

        activity = activity_code(
            window(brain, current),
            calibration
        )

        trajectory.append(
            bipolar(activity)
        )

    # Retrieval must not modify memory weights.

    np.testing.assert_array_equal(
        M, original_M
    )

    return {
        "initial": bipolar(initial),
        "completed": bipolar(completed),
        "released": bipolar(activity),
        "familiarity": familiarity,
        "trajectory": np.asarray(
            trajectory
        )
    }


# ==========================================
# 8. IDEAL HOPFIELD POSITIVE REFERENCE
# ==========================================

def ideal_recall(
    learned_patterns,
    P,
    visible,
    seed
):

    mask = np.ones(
        (N, N),
        dtype=bool
    )

    np.fill_diagonal(mask, False)

    M = learn_weights(
        learned_patterns,
        mask
    )

    # Directly expose ideal bipolar states.
    # Unlike our neural models, there is
    # no sensory encoding error here.

    initial = np.where(
        visible, P, 0.0
    )

    activity = initial.copy()

    familiarity = familiarity_score(
        activity, visible, M
    )

    rng = np.random.default_rng(seed)

    trajectory = [
        activity.copy()
    ]

    for _ in range(RECALL_CYCLES):

        for i in rng.permutation(N):

            candidate = bipolar(
                activity @ M[i]
            )

            activity[:, i] = np.where(
                visible[:, i],
                activity[:, i],
                candidate
            )

        trajectory.append(
            activity.copy()
        )

    completed = activity.copy()

    for _ in range(RELEASE_CYCLES):

        for i in rng.permutation(N):

            activity[:, i] = bipolar(
                activity @ M[i]
            )

        trajectory.append(
            activity.copy()
        )

    return {
        "initial": initial,
        "completed": completed,
        "released": activity,
        "familiarity": familiarity,
        "trajectory": np.asarray(
            trajectory
        )
    }


# ==========================================
# 9. MEASUREMENT
# ==========================================

def score(
    result,
    P,
    visible,
    metadata,
    seed,
    architecture,
    budget,
    control,
    load,
    dt=DT
):

    rows = []

    for i, meta in enumerate(metadata):

        hidden = ~visible[i]

        initial = result["initial"][i]
        completed = result["completed"][i]
        released = result["released"][i]

        row = {
            "seed": seed,
            "architecture": architecture,
            "budget": budget,
            "control": control,
            "load": load,
            "dt_ms": dt,
            **meta,

            "initial_hidden_accuracy":
                float(
                    np.mean(
                        initial[hidden]
                        == P[i, hidden]
                    )
                ),

            "completed_hidden_accuracy":
                float(
                    np.mean(
                        completed[hidden]
                        == P[i, hidden]
                    )
                ),

            "completed_full_accuracy":
                float(
                    np.mean(
                        completed == P[i]
                    )
                ),

            "released_full_accuracy":
                float(
                    np.mean(
                        released == P[i]
                    )
                ),

            "completed_exact":
                int(
                    np.array_equal(
                        completed, P[i]
                    )
                ),

            "released_exact":
                int(
                    np.array_equal(
                        released, P[i]
                    )
                ),

            "familiarity":
                float(
                    result["familiarity"][i]
                )
        }

        rows.append(row)

    return rows


def mean(rows, key):

    return float(
        np.mean([
            r[key] for r in rows
        ])
    )


def auc(known, novel):

    a = np.asarray(known)
    b = np.asarray(novel)

    difference = (
        a[:, None] - b[None, :]
    )

    return float(
        np.mean(
            (difference > 0)
            + 0.5 * (difference == 0)
        )
    )


# ==========================================
# 10. VALIDATION
# ==========================================

def self_test():

    assert c2.N == N

    assert c2.STIMULUS_MS * INTERVALS == (
        WINDOW_MS
    )

    assert np.isclose(
        c2.SPECS["PHASE_mean"]["mu"],
        -0.0085
    )

    mask = np.ones(
        (N, N),
        dtype=bool
    )

    np.fill_diagonal(mask, False)

    p = pattern_pool(123, 1)

    memory = AssociativeMemory(mask)

    memory.learn(p[0])

    np.testing.assert_allclose(
        memory.M,
        memory.M.T
    )

    np.testing.assert_allclose(
        np.diag(memory.M),
        0
    )

    visible = np.zeros(
        (1, N),
        dtype=bool
    )

    visible[:, :16] = True

    result = ideal_recall(
        p, p, visible, 123
    )

    assert np.array_equal(
        result["completed"], p
    )

    assert np.array_equal(
        result["released"], p
    )

    assert auc([1, 1], [0, 0]) == 1.0

    assert auc([0, 0], [0, 0]) == 0.5

    # Confirm that changing hidden labels
    # cannot change the supplied sensory cue.

    altered = p.copy()

    altered[~visible] *= -1

    a = np.where(
        visible,
        sensory_current(p),
        MID
    )

    b = np.where(
        visible,
        sensory_current(altered),
        MID
    )

    np.testing.assert_array_equal(a, b)

    # Regression checks from COMPLEXUS-0002.

    c2.self_test()

    print(
        "Memory, Hopfield, cue isolation "
        "and previous dynamics checks passed."
    )


# ==========================================
# 11. MAIN NEURAL EXPERIMENT
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        W, _ = c2.build_reference(seed)

        frequency_seed = seed + 20000

        patterns = make_patterns(seed)

        # Independent mathematical reference.

        for load in LOADS:

            P, visible, meta = make_trials(
                seed, patterns, load
            )

            result = ideal_recall(
                patterns["memories"][:load],
                P,
                visible,
                seed
            )

            ROWS.extend(score(
                result,
                P,
                visible,
                meta,
                seed,
                "HOPFIELD",
                "dense",
                "learned",
                load
            ))

        for architecture in ARCHITECTURES:

            calibration = calibrate(
                W,
                architecture,
                frequency_seed,
                patterns
            )

            validation = activity_code(
                expose(
                    W,
                    architecture,
                    frequency_seed,
                    patterns["validation"]
                ),
                calibration
            )

            memory_codes = activity_code(
                expose(
                    W,
                    architecture,
                    frequency_seed,
                    patterns["memories"]
                ),
                calibration
            )

            distractor_codes = activity_code(
                expose(
                    W,
                    architecture,
                    frequency_seed,
                    patterns["distractors"]
                ),
                calibration
            )

            validation_accuracy = float(
                np.mean(
                    bipolar(validation)
                    == patterns["validation"]
                )
            )

            encoding_accuracy = float(
                np.mean(
                    bipolar(memory_codes)
                    == patterns["memories"]
                )
            )

            CALIBRATION.append({
                "seed": seed,
                "architecture": architecture,
                "validation_accuracy":
                    validation_accuracy,
                "memory_encoding_accuracy":
                    encoding_accuracy
            })

            print(
                f"{architecture} | "
                f"Encoding: {encoding_accuracy:.2%} | "
                f"Calibration validation: "
                f"{validation_accuracy:.2%}",
                flush=True
            )

            for budget in BUDGETS:

                mask = connection_mask(
                    W, budget
                )

                trained = snapshots(
                    memory_codes, mask
                )

                wrong = snapshots(
                    distractor_codes, mask
                )

                for load in LOADS:

                    P, visible, meta = make_trials(
                        seed, patterns, load
                    )

                    weights = {
                        "learned": trained[load],
                        "untrained":
                            np.zeros_like(W),
                        "wrong_memory":
                            wrong[load]
                    }

                    for control in CONTROLS:

                        M = weights[control]

                        result = recall(
                            W,
                            architecture,
                            frequency_seed,
                            calibration,
                            M,
                            P,
                            visible
                        )

                        rows = score(
                            result,
                            P,
                            visible,
                            meta,
                            seed,
                            architecture,
                            budget,
                            control,
                            load
                        )

                        ROWS.extend(rows)

                        primary = [
                            r for r in rows
                            if r["known"]
                            and r["erasure"] == 0.5
                        ]

                        print(
                            f"  {budget:6s} | "
                            f"P={load} | "
                            f"{control:12s} | "
                            f"Recall "
                            f"{mean(primary, 'completed_hidden_accuracy'):.2%} | "
                            f"Release "
                            f"{mean(primary, 'released_full_accuracy'):.2%}",
                            flush=True
                        )

                        if (
                            seed == SEEDS[0]
                            and control == "learned"
                            and load == 8
                        ):

                            np.savez_compressed(
                                RESULTS /
                                f"{architecture}_{budget}.npz",

                                fast_weights=W,
                                memory_weights=M,
                                mask=mask,
                                frequency_seed=frequency_seed,

                                scale=calibration["scale"],
                                center=calibration["center"],
                                direction=calibration["direction"],

                                original=P,
                                visible=visible,
                                recalled=result["completed"],
                                released=result["released"],
                                trajectory=result["trajectory"]
                            )


# ==========================================
# 12. NUMERICAL SCREEN FOR EQUINOX
# ==========================================

def convergence_test():

    seed = SEEDS[0]

    W, _ = c2.build_reference(seed)

    patterns = make_patterns(seed)

    frequency_seed = seed + 20000

    P, visible, meta = make_trials(
        seed, patterns, 4
    )

    mask = connection_mask(
        W, "dense"
    )

    print(
        "\n=== EQUINOX INTEGRATION SCREEN ==="
    )

    for dt in (1.0, 0.5, 0.25):

        calibration = calibrate(
            W,
            "EQUINOX",
            frequency_seed,
            patterns,
            dt
        )

        codes = activity_code(
            expose(
                W,
                "EQUINOX",
                frequency_seed,
                patterns["memories"][:4],
                dt
            ),
            calibration
        )

        M = learn_weights(
            codes, mask
        )

        for control, weights in (
            ("learned", M),
            ("untrained", np.zeros_like(M))
        ):

            result = recall(
                W,
                "EQUINOX",
                frequency_seed,
                calibration,
                weights,
                P,
                visible,
                dt
            )

            rows = score(
                result,
                P,
                visible,
                meta,
                seed,
                "EQUINOX",
                "dense",
                control,
                4,
                dt
            )

            primary = [
                r for r in rows
                if r["known"]
                and r["erasure"] == 0.5
            ]

            item = {
                "dt_ms": dt,
                "control": control,
                "recall_accuracy":
                    mean(
                        primary,
                        "completed_hidden_accuracy"
                    ),
                "released_accuracy":
                    mean(
                        primary,
                        "released_full_accuracy"
                    )
            }

            CONVERGENCE.append(item)

            print(item)


# ==========================================
# 13. SAVE RESULTS
# ==========================================

def write_csv(filename, rows):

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


def select(**criteria):

    return [
        r for r in ROWS
        if all(
            r[k] == v
            for k, v in criteria.items()
        )
    ]


def summarize():

    summary = []

    for architecture in (
        *ARCHITECTURES.keys(),
        "HOPFIELD"
    ):

        budgets = (
            ["dense"]
            if architecture == "HOPFIELD"
            else BUDGETS
        )

        controls = (
            ["learned"]
            if architecture == "HOPFIELD"
            else CONTROLS
        )

        for budget in budgets:

            for control in controls:

                for load in LOADS:

                    for erasure in ERASURES:

                        rows = select(
                            architecture=architecture,
                            budget=budget,
                            control=control,
                            load=load,
                            erasure=erasure
                        )

                        known = [
                            r for r in rows
                            if r["known"]
                        ]

                        novel = [
                            r for r in rows
                            if not r["known"]
                        ]

                        first = [
                            r for r in known
                            if r["pattern_id"] == 0
                        ]

                        seed_aucs = []

                        for seed in SEEDS:

                            a = [
                                r["familiarity"]
                                for r in known
                                if r["seed"] == seed
                            ]

                            b = [
                                r["familiarity"]
                                for r in novel
                                if r["seed"] == seed
                            ]

                            seed_aucs.append(
                                auc(a, b)
                            )

                        item = {
                            "architecture": architecture,
                            "budget": budget,
                            "control": control,
                            "load": load,
                            "erasure": erasure,
                            "known_trials": len(known),

                            "initial_hidden_accuracy":
                                mean(
                                    known,
                                    "initial_hidden_accuracy"
                                ),

                            "completed_hidden_accuracy":
                                mean(
                                    known,
                                    "completed_hidden_accuracy"
                                ),

                            "released_full_accuracy":
                                mean(
                                    known,
                                    "released_full_accuracy"
                                ),

                            "completed_exact":
                                mean(
                                    known,
                                    "completed_exact"
                                ),

                            "released_exact":
                                mean(
                                    known,
                                    "released_exact"
                                ),

                            "first_memory_accuracy":
                                mean(
                                    first,
                                    "completed_hidden_accuracy"
                                ),

                            "familiarity_auc":
                                float(
                                    np.mean(seed_aucs)
                                )
                        }

                        summary.append(item)

    return summary


# ==========================================
# 14. PREDETERMINED ACCEPTANCE CRITERIA
# ==========================================

def assess():

    decisions = []
    pairs = []

    for architecture in ARCHITECTURES:

        for budget in BUDGETS:

            for load in LOADS:

                criteria = {
                    "architecture": architecture,
                    "budget": budget,
                    "load": load,
                    "erasure": 0.5,
                    "known": 1
                }

                gains_zero = []
                gains_wrong = []
                scores = []
                release_scores = []

                for seed in SEEDS:

                    learned = select(
                        **criteria,
                        seed=seed,
                        control="learned"
                    )

                    untrained = select(
                        **criteria,
                        seed=seed,
                        control="untrained"
                    )

                    wrong = select(
                        **criteria,
                        seed=seed,
                        control="wrong_memory"
                    )

                    key = (
                        "completed_hidden_accuracy"
                    )

                    a = mean(learned, key)
                    b = mean(untrained, key)
                    c = mean(wrong, key)

                    released = mean(
                        learned,
                        "released_full_accuracy"
                    )

                    gains_zero.append(a - b)
                    gains_wrong.append(a - c)

                    scores.append(a)
                    release_scores.append(released)

                    pairs.append({
                        **criteria,
                        "seed": seed,
                        "learned_accuracy": a,
                        "gain_over_untrained": a - b,
                        "gain_over_wrong_memory": a - c,
                        "released_accuracy": released
                    })

                g0 = np.asarray(gains_zero)
                gw = np.asarray(gains_wrong)

                result = {
                    "architecture": architecture,
                    "budget": budget,
                    "load": load,

                    "mean_recall":
                        float(np.mean(scores)),

                    "gain_over_untrained":
                        float(g0.mean()),

                    "gain_over_wrong_memory":
                        float(gw.mean()),

                    "accuracy_pass":
                        bool(np.mean(scores) >= 0.8),

                    "learning_pass":
                        bool(
                            g0.mean() >= 0.15
                            and np.sum(g0 > 0) >= 4
                        ),

                    "specificity_pass":
                        bool(
                            gw.mean() >= 0.15
                            and np.sum(gw > 0) >= 4
                        ),

                    "released_accuracy":
                        float(
                            np.mean(release_scores)
                        ),

                    "release_pass":
                        bool(
                            np.mean(release_scores)
                            >= 0.75
                        )
                }

                result["associative_recall_pass"] = (
                    result["accuracy_pass"]
                    and result["learning_pass"]
                    and result["specificity_pass"]
                )

                decisions.append(result)

                print(
                    json.dumps(result),
                    flush=True
                )

    write_csv("paired.csv", pairs)

    with open(
        RESULTS / "decision.json", "w"
    ) as f:

        json.dump(
            decisions, f, indent=4
        )


# ==========================================
# 15. SCIENTIFIC VISUALIZATIONS
# ==========================================

def plots(summary):

    # A. Capacity and forgetting.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    for architecture in (
        *ARCHITECTURES.keys(),
        "HOPFIELD"
    ):

        for budget in BUDGETS:

            rows = [
                r for r in summary
                if r["architecture"] == architecture
                and r["budget"] == budget
                and r["control"] == "learned"
                and r["erasure"] == 0.5
            ]

            if not rows:
                continue

            rows.sort(
                key=lambda r: r["load"]
            )

            label = (
                f"{architecture}_{budget}"
            )

            for ax, key in zip(
                axes,
                [
                    "completed_hidden_accuracy",
                    "first_memory_accuracy"
                ]
            ):

                ax.plot(
                    [r["load"] for r in rows],
                    [
                        100 * r[key]
                        for r in rows
                    ],
                    marker="o",
                    label=label
                )

    for ax in axes:

        ax.axhline(
            50,
            linestyle="--",
            color="gray"
        )

        ax.set_xticks(LOADS)
        ax.set_xlabel("Stored experiences")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8)

    axes[0].set_title(
        "Associative memory capacity"
    )

    axes[1].set_title(
        "Retention of the first memory"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "memory_capacity.png",
        dpi=200
    )

    plt.close(fig)

    # B. Actual learned connections.

    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 8)
    )

    for i, budget in enumerate(BUDGETS):

        for j, architecture in enumerate(
            ARCHITECTURES
        ):

            with np.load(
                RESULTS /
                f"{architecture}_{budget}.npz"
            ) as data:

                M = data["memory_weights"]

            limit = max(
                np.abs(M).max(),
                1e-8
            )

            axes[i, j].imshow(
                M,
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit
            )

            axes[i, j].set_title(
                f"{architecture} — {budget}"
            )

            axes[i, j].set_xlabel("Source")
            axes[i, j].set_ylabel("Target")

    fig.tight_layout()

    fig.savefig(
        RESULTS / "learned_connections.png",
        dpi=200
    )

    plt.close(fig)

    # C. Actual neural recollection.

    fig, axes = plt.subplots(
        6, 4,
        figsize=(10, 14)
    )

    row = 0

    for architecture in ARCHITECTURES:

        for budget in BUDGETS:

            with np.load(
                RESULTS /
                f"{architecture}_{budget}.npz"
            ) as data:

                p = data["original"][0]

                cue = np.where(
                    data["visible"][0],
                    p,
                    0
                )

                images = [
                    p,
                    cue,
                    data["recalled"][0],
                    data["released"][0]
                ]

            for col, image in enumerate(images):

                ax = axes[row, col]

                ax.imshow(
                    image.reshape(8, 8),
                    cmap="RdBu_r",
                    vmin=-1,
                    vmax=1,
                    interpolation="nearest"
                )

                ax.set_xticks([])
                ax.set_yticks([])

                if row == 0:

                    ax.set_title([
                        "Original",
                        "Partial cue",
                        "Reconstruction",
                        "Cue removed"
                    ][col])

                if col == 0:

                    ax.set_ylabel(
                        f"{architecture}\n{budget}"
                    )

            row += 1

    fig.tight_layout()

    fig.savefig(
        RESULTS / "actual_recollection.png",
        dpi=220
    )

    plt.close(fig)

    # D. Recovery relative to controls.

    names = list(ARCHITECTURES)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    for ax, budget in zip(
        axes, BUDGETS
    ):

        x = np.arange(len(names))

        for i, control in enumerate(
            CONTROLS
        ):

            values = []

            for architecture in names:

                result = next(
                    r for r in summary
                    if r["architecture"] == architecture
                    and r["budget"] == budget
                    and r["control"] == control
                    and r["load"] == 4
                    and r["erasure"] == 0.5
                )

                values.append(
                    100 * result[
                        "completed_hidden_accuracy"
                    ]
                )

            ax.bar(
                x + (i - 1) * 0.24,
                values,
                width=0.24,
                label=control
            )

        ax.set_xticks(x, names)
        ax.set_ylim(0, 105)
        ax.set_title(budget)
        ax.set_ylabel("Missing-bit recall (%)")
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "control_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # E. Familiarity discrimination.

    plt.figure(figsize=(11, 6))

    for architecture in ARCHITECTURES:

        for budget in BUDGETS:

            rows = [
                r for r in summary
                if r["architecture"] == architecture
                and r["budget"] == budget
                and r["control"] == "learned"
                and r["erasure"] == 0.5
            ]

            rows.sort(
                key=lambda r: r["load"]
            )

            plt.plot(
                [r["load"] for r in rows],
                [
                    r["familiarity_auc"]
                    for r in rows
                ],
                marker="o",
                label=f"{architecture}_{budget}"
            )

    plt.axhline(
        0.5,
        color="gray",
        linestyle="--"
    )

    plt.xticks(LOADS)
    plt.ylim(0, 1.05)
    plt.xlabel("Stored experiences")
    plt.ylabel("Familiarity AUROC")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "familiarity.png",
        dpi=200
    )

    plt.close()


# ==========================================
# 16. REPRODUCIBILITY
# ==========================================

def save_config():

    config = {
        "experiment": "MEMORIA-0001",
        "architectures": ARCHITECTURES,
        "seeds": SEEDS,
        "neurons": N,
        "loads": LOADS,
        "erasures": ERASURES,
        "budgets": BUDGETS,
        "controls": CONTROLS,
        "cue_repeats": REPEATS,
        "dt_ms": DT,
        "window_ms": WINDOW_MS,
        "recall_cycles": RECALL_CYCLES,
        "release_cycles": RELEASE_CYCLES,
        "memory_gain": MEMORY_GAIN,
        "low_current": LOW,
        "high_current": HIGH,
        "release_tonic_current": MID,
        "calibration_patterns": 32,
        "validation_patterns": 16,
        "fast_backbone_plasticity": False,
        "associative_plasticity": True
    }

    with open(
        Path(__file__).parent / "config.json",
        "w"
    ) as f:

        json.dump(
            config, f, indent=4
        )


# ==========================================
# 17. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print(
        "\n=== MEMORIA VALIDATION ==="
    )

    self_test()

    save_config()

    experiment()

    convergence_test()

    summary = summarize()

    write_csv(
        "evaluations.csv", ROWS
    )

    write_csv(
        "summary.csv", summary
    )

    write_csv(
        "calibration.csv", CALIBRATION
    )

    write_csv(
        "convergence.csv", CONVERGENCE
    )

    print(
        "\n=== DECISION CRITERIA ==="
    )

    assess()

    plots(summary)

    print(
        "\nTotal recall trial records:",
        len(ROWS)
    )

    print(
        "Elapsed seconds:",
        time.perf_counter() - start
    )

    print(
        "MEMORIA-0001 completed."
    )


if __name__ == "__main__":
    main()
