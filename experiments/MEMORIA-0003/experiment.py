
from pathlib import Path
from collections import defaultdict
import importlib.util
import sys
import csv
import json
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. IMPORT VALIDATED COMPONENTS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "memoria2",
    ROOT / "experiments"
    / "MEMORIA-0002" / "experiment.py"
)

m2 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m2
spec.loader.exec_module(m2)

m1 = m2.m1
c2 = m2.c2

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N = 64
SEEDS = [112, 113, 114, 115, 116]

DT = 1.0

NOVELTY_THRESHOLD = 0.20
STABLE_BITS = 4

# Weak associative feedback during learning.
STREAM_MEMORY_GAIN = 0.025

# Local weight bound, identical for all
# learning policies.
WEIGHT_LIMIT = 2.0

FAMILIES = ["random", "correlated"]
REGIMES = ["persistent", "overlap"]

SYSTEMS = {
    "EQUINOX-S63": ("EQUINOX", 63),
    "EQUINOX-S32": ("EQUINOX", 32),
    "RATE-S63": ("RATE", 63)
}

POLICIES = [
    "selective",
    "stable",
    "always",
    "yoked",
    "oracle",
    "frozen"
]

ERASURES = [0.50, 0.75]
CUE_REPEATS = 2

TRIALS = []
TICKS = []
STREAM_SUMMARY = []


# ==========================================
# 2. MEMORY DATASET
# ==========================================

def make_patterns(seed, family):

    if family == "random":

        pool = m1.pattern_pool(
            seed + 30000, 80
        )

        prototypes = None

    else:

        pool = m2.related_patterns(
            seed + 40000, 80
        )

        # Exact prototypes used by the
        # related-pattern generator.
        prototypes = m1.pattern_pool(
            seed + 50000, 4
        )

    calibration = m1.pattern_pool(
        seed + 90000, 48
    )

    all_patterns = np.concatenate(
        [pool, calibration], axis=0
    )

    keys = {
        tuple(p) for p in all_patterns
    }

    assert len(keys) == len(all_patterns)

    assert all(
        tuple(-p) not in keys
        for p in all_patterns
    )

    assert np.all(
        all_patterns.sum(axis=1) == 0
    )

    return {
        "pool": pool,
        "prototypes": prototypes,
        "calibration": calibration[:32],
        "validation": calibration[32:]
    }


# ==========================================
# 3. CONTINUOUS EXPERIENCE STREAM
# ==========================================

def make_stream(seed, regime):

    rng = np.random.default_rng(
        seed + 60000
    )

    events = []
    oracle_schedule = set()
    phase_ends = []

    previously_seen = set()
    transient_id = 16

    def append_episode(
        pattern_id,
        recurring,
        duration,
        phase
    ):

        start = len(events)

        for _ in range(duration):

            events.append({
                "phase": phase,
                "pattern_id": pattern_id,
                "recurring": int(recurring)
            })

        # Privileged oracle learns only the
        # first encounter of each recurring
        # pattern, on its final observation.
        if recurring:

            if pattern_id not in previously_seen:

                oracle_schedule.add(
                    start + duration - 1
                )

                previously_seen.add(pattern_id)

    for phase in range(2):

        identities = np.arange(
            phase * 8,
            (phase + 1) * 8
        )

        # Each recurring experience appears
        # three times during its phase.
        for _ in range(3):

            for pattern_id in rng.permutation(
                identities
            ):

                if regime == "persistent":

                    recurring_duration = int(
                        rng.choice([2, 3, 4])
                    )

                    transient_duration = 1

                else:

                    # Equal duration distributions.
                    # Duration does not reveal identity.
                    recurring_duration = int(
                        rng.choice([1, 2, 3])
                    )

                    transient_duration = int(
                        rng.choice([1, 2, 3])
                    )

                episodes = [
                    (
                        int(pattern_id),
                        True,
                        recurring_duration
                    ),
                    (
                        transient_id,
                        False,
                        transient_duration
                    )
                ]

                # Avoid a fixed recurring-transient
                # presentation order.
                if rng.random() < 0.5:
                    episodes.reverse()

                for pid, recurring, duration in episodes:

                    append_episode(
                        pid,
                        recurring,
                        duration,
                        phase
                    )

                transient_id += 1

        phase_ends.append(len(events) - 1)

    assert transient_id == 64
    assert len(oracle_schedule) == 16

    assert all(
        events[t]["recurring"]
        for t in oracle_schedule
    )

    return events, phase_ends, oracle_schedule


# ==========================================
# 4. INTERNAL NOVELTY
# ==========================================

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


# ==========================================
# 5. TEMPORAL STABILITY AND LATCH
# ==========================================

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


# ==========================================
# 6. BOUNDED STORKEY PLASTICITY
# ==========================================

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


# ==========================================
# 7. CONTINUOUS NEURAL EXPERIENCE
# ==========================================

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


# ==========================================
# 8. BUDGET-MATCHED RANDOM CONTROL
# ==========================================

def yoked_schedule(
    selective_logs,
    phase_ends,
    seed
):

    rng = np.random.default_rng(seed)

    schedule = set()
    start = 0

    for end in phase_ends:

        records = selective_logs[
            start:end + 1
        ]

        eligible = [
            r["tick"]
            for r in records
            if r["eligible"]
        ]

        count = sum(
            r["update"] for r in records
        )

        assert count <= len(eligible)

        if count:

            chosen = rng.choice(
                eligible,
                size=count,
                replace=False
            )

            schedule.update(
                int(t) for t in chosen
            )

        start = end + 1

    assert len(schedule) == sum(
        r["update"] for r in selective_logs
    )

    return schedule


# ==========================================
# 9. RECORD THE LEARNING PROCESS
# ==========================================

def record_stream(
    result,
    events,
    patterns,
    seed,
    system,
    family,
    regime,
    policy
):

    rows = []

    for event, log, code in zip(
        events,
        result["logs"],
        result["codes"]
    ):

        actual = patterns["pool"][
            event["pattern_id"]
        ]

        row = {
            "seed": seed,
            "system": system,
            "family": family,
            "regime": regime,
            "policy": policy,
            **event,
            **log,
            "encoding_accuracy": float(
                np.mean(code == actual)
            )
        }

        rows.append(row)
        TICKS.append(row)

    for phase in range(2):

        subset = [
            r for r in rows
            if r["phase"] == phase
        ]

        updates = [
            r for r in subset
            if r["update"]
        ]

        recurring_updates = [
            r for r in updates
            if r["recurring"]
        ]

        identities = {
            r["pattern_id"]
            for r in recurring_updates
        }

        STREAM_SUMMARY.append({
            "seed": seed,
            "system": system,
            "family": family,
            "regime": regime,
            "policy": policy,
            "phase": phase,
            "ticks": len(subset),
            "updates": len(updates),
            "recurring_updates":
                len(recurring_updates),
            "transient_updates":
                len(updates)
                - len(recurring_updates),
            "recurring_coverage":
                len(identities) / 8,
            "encoding_accuracy": float(
                np.mean([
                    r["encoding_accuracy"]
                    for r in subset
                ])
            ),
            "clipped_weights": sum(
                r["clipped_weights"]
                for r in subset
            ),
            "max_abs_weight": max(
                r["max_abs_weight"]
                for r in subset
            )
        })


# ==========================================
# 10. INDEPENDENT MEMORY PROBES
# ==========================================

def make_probes(
    seed,
    patterns,
    events,
    checkpoint
):

    known_ids = list(
        range(8 * (checkpoint + 1))
    )

    # Previously encountered, but
    # nonrecurring sensory experiences.
    transient_ids = sorted({
        e["pattern_id"]
        for e in events
        if not e["recurring"]
        and e["phase"] <= checkpoint
    })

    rng = np.random.default_rng(
        seed + 80000
    )

    transient_ids = sorted(
        rng.choice(
            transient_ids,
            size=8,
            replace=False
        ).tolist()
    )

    novel_ids = list(range(64, 80))

    P = []
    visible = []
    metadata = []

    groups = [
        ("recurring", known_ids),
        ("transient", transient_ids),
        ("unseen", novel_ids)
    ]

    for kind, identities in groups:

        for pid in identities:

            for erasure in ERASURES:

                for repeat in range(CUE_REPEATS):

                    r = np.random.default_rng(
                        seed * 100000
                        + pid * 100
                        + int(erasure * 100)
                        + repeat * 10000
                    )

                    mask = np.ones(
                        N, dtype=bool
                    )

                    mask[
                        r.choice(
                            N,
                            round(N * erasure),
                            replace=False
                        )
                    ] = False

                    P.append(
                        patterns["pool"][pid]
                    )

                    visible.append(mask)

                    metadata.append({
                        "kind": kind,
                        "pattern_id": pid,
                        "erasure": erasure,
                        "repeat": repeat
                    })

    return (
        np.asarray(P),
        np.asarray(visible),
        metadata
    )


# ==========================================
# 11. RECALL SCORING
# ==========================================

def score_probes(
    result,
    P,
    visible,
    metadata,
    patterns,
    checkpoint,
    seed,
    system,
    family,
    regime,
    policy
):

    known = patterns["pool"][
        :8 * (checkpoint + 1)
    ]

    for i, meta in enumerate(metadata):

        target = P[i]

        shown = visible[i]
        hidden = ~shown

        completed = result["completed"][i]
        released = result["released"][i]

        identity_correct = float("nan")
        visible_candidates = float("nan")
        ideal_visible_identity = float("nan")
        prototype_accuracy = float("nan")

        if meta["kind"] == "recurring":

            pid = meta["pattern_id"]

            similarities = np.mean(
                known[:, hidden]
                == completed[None, hidden],
                axis=1
            )

            rivals = np.delete(
                similarities, pid
            )

            identity_correct = int(
                similarities[pid]
                > np.max(rivals)
            )

            # Ideal visible-cue baseline:
            # how many recurring memories
            # agree exactly with the cue?
            consistent = np.all(
                known[:, shown]
                == target[None, shown],
                axis=1
            )

            visible_candidates = int(
                consistent.sum()
            )

            assert visible_candidates >= 1

            ideal_visible_identity = (
                1.0 / visible_candidates
            )

            if patterns["prototypes"] is not None:

                prototypes = patterns[
                    "prototypes"
                ]

                similarity = np.mean(
                    prototypes[:, shown]
                    == target[None, shown],
                    axis=1
                )

                # Privileged diagnostic only.
                # Prototypes are never passed
                # to the learner.
                best = prototypes[
                    np.argmax(similarity)
                ]

                prototype_accuracy = float(
                    np.mean(
                        best[hidden]
                        == target[hidden]
                    )
                )

        TRIALS.append({
            "seed": seed,
            "system": system,
            "family": family,
            "regime": regime,
            "policy": policy,
            "checkpoint": checkpoint,
            **meta,
            "hidden_accuracy": float(
                np.mean(
                    completed[hidden]
                    == target[hidden]
                )
            ),
            "full_accuracy": float(
                np.mean(completed == target)
            ),
            "released_accuracy": float(
                np.mean(released == target)
            ),
            "exact_recall": int(
                np.all(completed == target)
            ),
            "exact_release": int(
                np.all(released == target)
            ),
            "identity_correct":
                identity_correct,
            "visible_candidates":
                visible_candidates,
            "ideal_visible_identity":
                ideal_visible_identity,
            "prototype_accuracy":
                prototype_accuracy,
            "familiarity": float(
                result["familiarity"][i]
            )
        })


# ==========================================
# 12. EXPERIMENT EXECUTION
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        W, _ = c2.build_reference(seed)

        fseed = seed + 20000

        masks = m2.memory_masks(
            W, seed + 10000
        )

        trial_start = len(TRIALS)
        tick_start = len(TICKS)

        for family in FAMILIES:

            patterns = make_patterns(
                seed, family
            )

            for system, (
                architecture, degree
            ) in SYSTEMS.items():

                calibration = m2.calibrate(
                    W,
                    architecture,
                    fseed,
                    patterns
                )

                validation = m2.encode(
                    W,
                    architecture,
                    fseed,
                    patterns["validation"]
                )

                validation_code = m1.bipolar(
                    m1.activity_code(
                        validation,
                        calibration
                    )
                )

                validation_accuracy = np.mean(
                    validation_code
                    == patterns["validation"]
                )

                print(
                    f"{system:15s} | "
                    f"{family:10s} | "
                    f"Calibration "
                    f"{validation_accuracy:.2%}",
                    flush=True
                )

                for regime in REGIMES:

                    (
                        events,
                        phase_ends,
                        oracle_schedule
                    ) = make_stream(
                        seed, regime
                    )

                    ids = [
                        e["pattern_id"]
                        for e in events
                    ]

                    currents = m1.sensory_current(
                        patterns["pool"][ids]
                    )

                    runs = {}

                    for policy in POLICIES:

                        if policy == "oracle":

                            schedule = oracle_schedule

                        elif policy == "yoked":

                            schedule = yoked_schedule(
                                runs["selective"]["logs"],
                                phase_ends,
                                seed + 70000
                            )

                        else:

                            schedule = None

                        result = run_stream(
                            W,
                            architecture,
                            fseed,
                            calibration,
                            masks[degree],
                            currents,
                            phase_ends,
                            policy,
                            schedule
                        )

                        runs[policy] = result

                        record_stream(
                            result,
                            events,
                            patterns,
                            seed,
                            system,
                            family,
                            regime,
                            policy
                        )

                        updates = sum(
                            r["update"]
                            for r in result["logs"]
                        )

                        print(
                            f"  {regime:10s} | "
                            f"{policy:10s} | "
                            f"{updates:3d} updates",
                            flush=True
                        )

                    assert sum(
                        r["update"]
                        for r in runs[
                            "selective"
                        ]["logs"]
                    ) == sum(
                        r["update"]
                        for r in runs[
                            "yoked"
                        ]["logs"]
                    )

                    # Evaluate both checkpoints.
                    # Retrieval uses fresh neural
                    # states and frozen weights.

                    for checkpoint in (0, 1):

                        P, visible, meta = make_probes(
                            seed,
                            patterns,
                            events,
                            checkpoint
                        )

                        # Existing batched recall
                        # implementation accepts
                        # three matrices at once.
                        for start in (0, 3):

                            group = POLICIES[
                                start:start + 3
                            ]

                            matrices = [
                                runs[p]["snapshots"][
                                    checkpoint
                                ]
                                for p in group
                            ]

                            results = m2.recall_all(
                                W,
                                architecture,
                                fseed,
                                calibration,
                                matrices,
                                P,
                                visible,
                                noise=0.0,
                                noise_seed=seed,
                                dt=DT
                            )

                            for policy, result in zip(
                                group, results
                            ):

                                score_probes(
                                    result,
                                    P,
                                    visible,
                                    meta,
                                    patterns,
                                    checkpoint,
                                    seed,
                                    system,
                                    family,
                                    regime,
                                    policy
                                )

                    if seed == SEEDS[0]:

                        np.savez_compressed(
                            RESULTS /
                            f"{system}_{family}_{regime}.npz",

                            fast_weights=W,
                            mask=masks[degree],

                            **{
                                f"{p}_phase{k}":
                                    runs[p]["snapshots"][k]

                                for p in POLICIES
                                for k in (0, 1)
                            }
                        )

        write_csv(
            f"trials_seed_{seed}.csv",
            TRIALS[trial_start:]
        )

        write_csv(
            f"stream_seed_{seed}.csv",
            TICKS[tick_start:]
        )


# ==========================================
# 13. AGGREGATE RESULTS
# ==========================================

GROUP = [
    "system",
    "family",
    "regime",
    "policy",
    "checkpoint",
    "erasure"
]

METRICS = [
    "hidden_accuracy",
    "full_accuracy",
    "released_accuracy",
    "exact_recall",
    "exact_release",
    "identity_correct",
    "ideal_visible_identity",
    "prototype_accuracy",
    "early_memory_accuracy",
    "late_memory_accuracy",
    "familiarity_auc",
    "recurring_vs_transient_auc"
]


def mean(values):

    a = np.asarray(
        values, dtype=float
    )

    valid = np.isfinite(a)

    if not valid.any():
        return float("nan")

    return float(a[valid].mean())


def summarize():

    groups = defaultdict(list)

    for r in TRIALS:

        key = tuple(
            r[k] for k in GROUP
        )

        groups[
            (key, r["seed"])
        ].append(r)

    seed_rows = []

    for (key, seed), records in groups.items():

        recurring = [
            r for r in records
            if r["kind"] == "recurring"
        ]

        unseen = [
            r for r in records
            if r["kind"] == "unseen"
        ]

        transient = [
            r for r in records
            if r["kind"] == "transient"
        ]

        item = dict(zip(GROUP, key))
        item["seed"] = seed

        for metric in METRICS[:8]:

            item[metric] = mean([
                r[metric] for r in recurring
            ])

        item["early_memory_accuracy"] = mean([
            r["hidden_accuracy"]
            for r in recurring
            if r["pattern_id"] < 8
        ])

        item["late_memory_accuracy"] = mean([
            r["hidden_accuracy"]
            for r in recurring
            if r["pattern_id"] >= 8
        ])

        item["familiarity_auc"] = m1.auc(
            [r["familiarity"] for r in recurring],
            [r["familiarity"] for r in unseen]
        )

        item["recurring_vs_transient_auc"] = m1.auc(
            [r["familiarity"] for r in recurring],
            [r["familiarity"] for r in transient]
        )

        seed_rows.append(item)

    aggregate_groups = defaultdict(list)

    for r in seed_rows:

        key = tuple(
            r[k] for k in GROUP
        )

        aggregate_groups[key].append(r)

    summary = []

    for key, records in aggregate_groups.items():

        assert len(records) == len(SEEDS)

        row = dict(zip(GROUP, key))

        for metric in METRICS:

            row[metric] = mean([
                r[metric] for r in records
            ])

        row["recall_seed_std"] = float(
            np.std(
                [
                    r["hidden_accuracy"]
                    for r in records
                ],
                ddof=1
            )
        )

        summary.append(row)

    write_csv(
        "seed_summary.csv", seed_rows
    )

    write_csv(
        "summary.csv", summary
    )

    return seed_rows, summary


# ==========================================
# 14. PREDEFINED ACCEPTANCE CRITERIA
# ==========================================

def assess(seed_rows):

    lookup = {
        tuple(
            r[k] for k in GROUP + ["seed"]
        ): r

        for r in seed_rows
    }

    decisions = []
    paired = []

    for system in SYSTEMS:

        for family in FAMILIES:

            for regime in REGIMES:

                def get(policy, seed):

                    return lookup[(
                        system,
                        family,
                        regime,
                        policy,
                        1,
                        0.50,
                        seed
                    )]

                def metric(policy, name):

                    return np.array([
                        get(policy, s)[name]
                        for s in SEEDS
                    ])

                def updates(policy, seed):

                    return sum(
                        r["updates"]
                        for r in STREAM_SUMMARY

                        if r["system"] == system
                        and r["family"] == family
                        and r["regime"] == regime
                        and r["policy"] == policy
                        and r["seed"] == seed
                    )

                recall = metric(
                    "selective", "hidden_accuracy"
                )

                identity = metric(
                    "selective", "identity_correct"
                )

                release = metric(
                    "selective", "released_accuracy"
                )

                gain_frozen = recall - metric(
                    "frozen", "hidden_accuracy"
                )

                gap_stable = recall - metric(
                    "stable", "hidden_accuracy"
                )

                gain_yoked = identity - metric(
                    "yoked", "identity_correct"
                )

                selective_writes = np.array([
                    updates("selective", s)
                    for s in SEEDS
                ])

                stable_writes = np.array([
                    updates("stable", s)
                    for s in SEEDS
                ])

                write_ratio = (
                    selective_writes.sum()
                    / max(stable_writes.sum(), 1)
                )

                criteria = {
                    "recall": bool(
                        recall.mean() >= 0.80
                    ),

                    "identity": bool(
                        identity.mean() >= 0.75
                    ),

                    "release": bool(
                        release.mean() >= 0.75
                    ),

                    "learning": bool(
                        gain_frozen.mean() >= 0.15
                        and np.sum(
                            gain_frozen > 0
                        ) >= 4
                    ),

                    "selectivity": bool(
                        write_ratio <= 0.65
                    ),

                    "retain_stable_performance": bool(
                        gap_stable.mean() >= -0.05
                        and np.sum(
                            gap_stable >= -0.05
                        ) >= 4
                    ),

                    "beat_yoked_identity": bool(
                        gain_yoked.mean() >= 0.05
                        and np.sum(
                            gain_yoked > 0
                        ) >= 4
                    )
                }

                decision = {
                    "system": system,
                    "family": family,
                    "regime": regime,

                    "recall":
                        float(recall.mean()),

                    "identity":
                        float(identity.mean()),

                    "release":
                        float(release.mean()),

                    "write_ratio":
                        float(write_ratio),

                    "gain_over_frozen":
                        float(gain_frozen.mean()),

                    "gap_from_stability_only":
                        float(gap_stable.mean()),

                    "identity_gain_over_yoked":
                        float(gain_yoked.mean()),

                    "criteria": criteria,

                    "passed": all(
                        criteria.values()
                    )
                }

                decisions.append(decision)

                for control in POLICIES:

                    if control == "selective":
                        continue

                    for seed in SEEDS:

                        a = get("selective", seed)
                        b = get(control, seed)

                        paired.append({
                            "system": system,
                            "family": family,
                            "regime": regime,
                            "seed": seed,
                            "control": control,

                            **{
                                f"delta_{metric}":
                                    a[metric] - b[metric]

                                for metric in (
                                    "hidden_accuracy",
                                    "identity_correct",
                                    "released_accuracy",
                                    "early_memory_accuracy",
                                    "familiarity_auc"
                                )
                            }
                        })

                print(
                    json.dumps(decision),
                    flush=True
                )

    write_csv("paired.csv", paired)

    with open(
        RESULTS / "decision.json", "w"
    ) as f:

        json.dump(
            decisions, f, indent=4
        )


# ==========================================
# 15. VISUALIZATION
# ==========================================

def plots(summary):

    def get(
        system,
        family,
        regime,
        policy,
        checkpoint=1
    ):

        rows = [
            r for r in summary

            if r["system"] == system
            and r["family"] == family
            and r["regime"] == regime
            and r["policy"] == policy
            and r["checkpoint"] == checkpoint
            and r["erasure"] == 0.5
        ]

        assert len(rows) == 1

        return rows[0]

    # A. Compare learning policies.

    for metric in (
        "hidden_accuracy",
        "identity_correct",
        "released_accuracy"
    ):

        fig, axes = plt.subplots(
            2, 2,
            figsize=(15, 10)
        )

        for i, family in enumerate(FAMILIES):

            for j, regime in enumerate(REGIMES):

                ax = axes[i, j]
                x = np.arange(len(POLICIES))

                for k, system in enumerate(SYSTEMS):

                    values = [
                        100 * get(
                            system,
                            family,
                            regime,
                            p
                        )[metric]

                        for p in POLICIES
                    ]

                    ax.bar(
                        x + (k - 1) * 0.25,
                        values,
                        width=0.24,
                        label=system
                    )

                ax.set_xticks(
                    x, POLICIES,
                    rotation=25,
                    ha="right"
                )

                ax.set_title(
                    f"{family} — {regime}"
                )

                ax.set_ylim(0, 105)
                ax.set_ylabel("Accuracy (%)")
                ax.legend(fontsize=8)

        fig.tight_layout()

        fig.savefig(
            RESULTS / f"{metric}.png",
            dpi=180
        )

        plt.close(fig)

    # B. Actual neural novelty and learning
    # gate trace, representative seed.

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 9)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]

            rows = [
                r for r in TICKS

                if r["seed"] == SEEDS[0]
                and r["system"] == "EQUINOX-S63"
                and r["family"] == family
                and r["regime"] == regime
                and r["policy"] == "selective"
            ]

            ticks = np.array([
                r["tick"] for r in rows
            ])

            novelty = np.array([
                r["novelty"] for r in rows
            ])

            updates = np.array([
                r["update"] for r in rows
            ], dtype=bool)

            ax.plot(
                ticks, novelty,
                label="Internal novelty",
                linewidth=1
            )

            ax.scatter(
                ticks[updates],
                novelty[updates],
                s=25,
                marker="o",
                label="Memory update"
            )

            ax.axhline(
                NOVELTY_THRESHOLD,
                color="gray",
                linestyle="--"
            )

            switch = next(
                r["tick"] for r in rows
                if r["phase"] == 1
            )

            ax.axvline(
                switch,
                color="black",
                linestyle=":"
            )

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.set_xlabel("Observation interval")
            ax.set_ylabel("Novelty")
            ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "novelty_stream.png",
        dpi=180
    )

    plt.close(fig)

    # C. Memory writes: recurring versus transient.

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]
            x = np.arange(len(POLICIES))

            recurring = []
            transient = []

            for policy in POLICIES:

                records = [
                    r for r in STREAM_SUMMARY

                    if r["system"] == "EQUINOX-S63"
                    and r["family"] == family
                    and r["regime"] == regime
                    and r["policy"] == policy
                ]

                recurring.append(
                    sum(
                        r["recurring_updates"]
                        for r in records
                    ) / len(SEEDS)
                )

                transient.append(
                    sum(
                        r["transient_updates"]
                        for r in records
                    ) / len(SEEDS)
                )

            ax.bar(
                x, recurring,
                label="Recurring"
            )

            ax.bar(
                x, transient,
                bottom=recurring,
                label="Transient"
            )

            ax.set_xticks(
                x, POLICIES,
                rotation=25,
                ha="right"
            )

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.set_ylabel("Mean lifetime updates")
            ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "memory_writes.png",
        dpi=180
    )

    plt.close(fig)

    # D. Retention of the first eight experiences.

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]

            for policy in POLICIES:

                values = [
                    100 * get(
                        "EQUINOX-S63",
                        family,
                        regime,
                        policy,
                        checkpoint=k
                    )["early_memory_accuracy"]

                    for k in (0, 1)
                ]

                ax.plot(
                    [0, 1],
                    values,
                    marker="o",
                    label=policy
                )

            ax.set_xticks(
                [0, 1],
                ["After phase 1", "After phase 2"]
            )

            ax.set_ylim(0, 105)

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.set_ylabel(
                "Early-memory recall (%)"
            )

            ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "retention.png",
        dpi=180
    )

    plt.close(fig)

    # E. Familiarity discrimination.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    for ax, family in zip(
        axes, FAMILIES
    ):

        x = np.arange(len(POLICIES))

        for k, regime in enumerate(REGIMES):

            values = [
                get(
                    "EQUINOX-S63",
                    family,
                    regime,
                    p
                )["familiarity_auc"]

                for p in POLICIES
            ]

            ax.bar(
                x + (k - 0.5) * 0.35,
                values,
                width=0.35,
                label=regime
            )

        ax.axhline(
            0.5,
            color="gray",
            linestyle="--"
        )

        ax.set_xticks(
            x, POLICIES,
            rotation=25,
            ha="right"
        )

        ax.set_ylim(0, 1.05)
        ax.set_title(family)
        ax.set_ylabel("Familiarity AUROC")
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "familiarity.png",
        dpi=180
    )

    plt.close(fig)

    # F. Actual memory matrices.

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 9)
    )

    with np.load(
        RESULTS /
        "EQUINOX-S63_correlated_persistent.npz"
    ) as data:

        matrices = [
            data[f"{p}_phase1"]
            for p in POLICIES
        ]

    limit = max(
        max(np.abs(M).max() for M in matrices),
        1e-8
    )

    for ax, policy, M in zip(
        axes.flat, POLICIES, matrices
    ):

        image = ax.imshow(
            M,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit
        )

        ax.set_title(policy)
        fig.colorbar(
            image, ax=ax, fraction=0.046
        )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "learned_matrices.png",
        dpi=180
    )

    plt.close(fig)


# ==========================================
# 16. SELF-TESTS
# ==========================================

def self_test():

    # Existing mathematical and neural
    # regressions must still pass.
    m2.self_test()

    a = m1.pattern_pool(
        123, 1
    )[0]

    M = np.zeros((N, N))

    mask = ~np.eye(
        N, dtype=bool
    )

    assert novelty_score(M, a) == 1.0

    update_memory(M, a, mask)

    assert novelty_score(M, a) < 1e-10

    # Temporal stability detection.
    gate = InternalGate()

    assert not gate.observe(a)[0]
    assert gate.observe(a)[0]
    assert not gate.observe(a)[0]

    b = -a

    assert not gate.observe(b)[0]
    assert gate.observe(b)[0]

    # Frozen control and schedule checks.
    for seed in SEEDS:

        for family in FAMILIES:

            make_patterns(seed, family)

        for regime in REGIMES:

            events, ends, oracle = make_stream(
                seed, regime
            )

            assert ends[-1] == len(events) - 1

            assert len(oracle) == 16

            assert len({
                e["pattern_id"]
                for e in events
                if e["recurring"]
            }) == 16

    # Synthetic yoked-budget validation.
    logs = [
        {
            "tick": i,
            "eligible": int(i % 2 == 0),
            "update": int(i % 4 == 0)
        }
        for i in range(16)
    ]

    schedule = yoked_schedule(
        logs, [7, 15], 42
    )

    assert len(schedule) == 4
    assert sum(t < 8 for t in schedule) == 2

    print(
        "Novelty, stability, stream isolation, "
        "bounded plasticity and yoked "
        "budget validation passed."
    )


# ==========================================
# 17. UTILITIES AND ENTRY POINT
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
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def save_config():

    config = {
        "experiment": "MEMORIA-0003",
        "neurons": N,
        "seeds": SEEDS,
        "dt_ms": DT,
        "systems": SYSTEMS,
        "families": FAMILIES,
        "regimes": REGIMES,
        "policies": POLICIES,
        "novelty_threshold":
            NOVELTY_THRESHOLD,
        "stable_changed_bits":
            STABLE_BITS,
        "stream_memory_gain":
            STREAM_MEMORY_GAIN,
        "weight_limit": WEIGHT_LIMIT,
        "erasures": ERASURES,
        "cue_repeats": CUE_REPEATS,
        "recurring_patterns": 16,
        "transient_patterns": 48,
        "unseen_patterns": 16,
        "environmental_phases": 2,
        "continuous_neural_state": True,
        "feedback_during_encoding": True,
        "total_lifetime_runs": 360,
        "fast_backbone_plasticity": False
    }

    with open(
        Path(__file__).parent / "config.json",
        "w"
    ) as f:

        json.dump(
            config, f, indent=4
        )


def main():

    start = time.perf_counter()

    print(
        "\n=== MEMORIA-0003 VALIDATION ==="
    )

    self_test()
    save_config()

    experiment()

    key_fields = GROUP + [
        "seed",
        "kind",
        "pattern_id",
        "repeat"
    ]

    assert len({
        tuple(r[k] for k in key_fields)
        for r in TRIALS
    }) == len(TRIALS)

    write_csv(
        "evaluations.csv", TRIALS
    )

    write_csv(
        "stream.csv", TICKS
    )

    write_csv(
        "stream_summary.csv",
        STREAM_SUMMARY
    )

    seed_rows, summary = summarize()

    print(
        "\n=== DECISION CRITERIA ==="
    )

    assess(seed_rows)
    plots(summary)

    print(
        "\nRecall records:",
        len(TRIALS)
    )

    print(
        "Stream observations:",
        len(TICKS)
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
        "MEMORIA-0003 completed."
    )


if __name__ == "__main__":

    main()
