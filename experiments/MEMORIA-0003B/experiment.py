
from pathlib import Path
from collections import defaultdict
import importlib.util
import sys
import json
import time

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
    "memoria3",
    ROOT / "experiments"
    / "MEMORIA-0003" / "experiment.py"
)

m3 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m3
spec.loader.exec_module(m3)

m2 = m3.m2
m1 = m3.m1
c2 = m3.c2

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N = 64
DT = 1.0

SEEDS = [122, 123, 124, 125, 126]

FAMILIES = ["random", "correlated"]
REGIMES = ["persistent", "overlap"]

SYSTEMS = m3.SYSTEMS.copy()

MATCH_BITS = 4
BOUNDARY_BITS = 4

TRACE_TAU = 128.0
CONSOLIDATION_THRESHOLD = 1.25

POLICIES = [
    "selective",
    "recurrence16",
    "recurrence32",
    "recurrence64",
    "recurrence32_nodecay",
    "onset_novelty",
    "yoked32",
    "oracle",
    "frozen"
]

CAPACITIES = {
    "recurrence16": 16,
    "recurrence32": 32,
    "recurrence64": 64,
    "recurrence32_nodecay": 32
}

TRIALS = m3.TRIALS
STREAMS = []
LIFETIMES = []
CACHE_TRIALS = []

# Redirect inherited summary outputs.
# Previous experiment files remain unchanged.

m3.RESULTS = RESULTS
m3.SEEDS = SEEDS


# ==========================================
# 2. BOUNDED TEMPORARY MEMORY
# ==========================================

class RecurrenceCache:

    def __init__(self, capacity, tau):

        self.capacity = capacity
        self.tau = tau

        self.codes = np.zeros(
            (capacity, N), dtype=np.int8
        )

        self.q = np.zeros(
            capacity, dtype=np.float64
        )

        self.last = np.full(
            capacity, -1, dtype=np.int64
        )

        self.used = np.zeros(
            capacity, dtype=bool
        )

        self.consolidated = np.zeros(
            capacity, dtype=bool
        )

    @property
    def storage_bytes(self):

        return sum(
            a.nbytes for a in (
                self.codes,
                self.q,
                self.last,
                self.used,
                self.consolidated
            )
        )

    def snapshot(self):

        return {
            "codes": self.codes[
                self.used
            ].copy(),

            "consolidated": self.consolidated[
                self.used
            ].copy()
        }

    def strengths(self, indices, tick):

        elapsed = tick - self.last[indices]

        assert np.all(elapsed >= 0)

        if self.tau is None:

            return self.q[indices].copy()

        return (
            self.q[indices]
            * np.exp(-elapsed / self.tau)
        )

    def observe(self, a, tick):

        a = np.asarray(a, dtype=np.int8)

        assert a.shape == (N,)
        assert np.all(np.isin(a, [-1, 1]))

        active = np.flatnonzero(self.used)

        result = {
            "match": 0,
            "ambiguous_match": 0,
            "evicted": 0,
            "evicted_consolidated": 0,
            "strength": 1.0,
            "consolidate": False
        }

        candidates = np.array([], dtype=int)

        if len(active):

            distances = np.count_nonzero(
                self.codes[active] != a,
                axis=1
            )

            minimum = distances.min()

            if minimum <= MATCH_BITS:

                candidates = active[
                    distances == minimum
                ]

        # Never arbitrarily merge two equally
        # plausible existing memory traces.

        if len(candidates) > 1:

            result["ambiguous_match"] = 1
            result["strength"] = 0.0

            return result

        if len(candidates) == 1:

            k = int(candidates[0])

            decayed = self.strengths(
                np.array([k]), tick
            )[0]

            self.q[k] = decayed + 1.0
            self.last[k] = tick

            result["match"] = 1
            result["strength"] = float(
                self.q[k]
            )

            if (
                self.q[k]
                >= CONSOLIDATION_THRESHOLD

                and not self.consolidated[k]
            ):

                self.consolidated[k] = True
                result["consolidate"] = True

            return result

        # Unfamiliar representation:
        # allocate a new temporary trace.

        free = np.flatnonzero(~self.used)

        if len(free):

            k = int(free[0])

        else:

            strengths = self.strengths(
                active, tick
            )

            # Evict lowest current evidence.
            # Break ties using oldest encounter.

            order = np.lexsort((
                self.last[active],
                strengths
            ))

            k = int(active[order[0]])

            result["evicted"] = 1

            result["evicted_consolidated"] = (
                int(self.consolidated[k])
            )

        self.codes[k] = a
        self.q[k] = 1.0
        self.last[k] = tick

        self.used[k] = True
        self.consolidated[k] = False

        return result


# ==========================================
# 3. CAUSAL EPISODE DETECTION
# ==========================================

class EpisodeDetector:

    def __init__(self):

        self.anchor = None
        self.latest = None

    def observe(self, a):

        a = np.asarray(
            a, dtype=np.int8
        )

        if self.anchor is None:

            self.anchor = a.copy()
            self.latest = a.copy()

            return None

        changed = np.count_nonzero(
            a != self.anchor
        )

        if changed > BOUNDARY_BITS:

            # Return the preceding episode's
            # final available representation.

            completed = self.latest.copy()

            self.anchor = a.copy()
            self.latest = a.copy()

            return completed

        self.latest = a.copy()

        return None


# ==========================================
# 4. CONTINUOUS RECURRENCE LEARNER
# ==========================================

def run_recurrence(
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

    detector = EpisodeDetector()

    cache = None

    if policy in CAPACITIES:

        tau = (
            None
            if policy == "recurrence32_nodecay"
            else TRACE_TAU
        )

        cache = RecurrenceCache(
            CAPACITIES[policy], tau
        )

    if schedule is None:

        schedule = set()

    previous_activity = np.zeros(N)
    previous_code = None

    logs = []
    codes = []
    snapshots = {}
    cache_snapshots = {}

    phase_index = {
        t: i for i, t in enumerate(
            phase_ends
        )
    }

    # No pattern identities, recurrence labels
    # or future sensory information enter
    # this learning function.

    for t, sensory in enumerate(currents):

        feedback = (
            m3.STREAM_MEMORY_GAIN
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

        completed = detector.observe(a)

        boundary = completed is not None

        learn = False
        learned_code = None

        trace_result = {
            "match": 0,
            "ambiguous_match": 0,
            "evicted": 0,
            "evicted_consolidated": 0,
            "strength": 0.0,
            "consolidate": False
        }

        if cache is not None:

            if boundary:

                trace_result = cache.observe(
                    completed, t - 1
                )

                if trace_result["consolidate"]:

                    learn = True
                    learned_code = completed

        elif policy == "onset_novelty":

            if boundary:

                learn = (
                    m3.novelty_score(
                        M, completed
                    )
                    > m3.NOVELTY_THRESHOLD
                )

                if learn:
                    learned_code = completed

        elif policy == "yoked32":

            # Donor recurrence boundary times.
            # The control must spend exactly
            # the same number of writes.

            if t in schedule:

                assert previous_code is not None

                learn = True
                learned_code = previous_code

        else:

            raise ValueError(policy)

        clipped = 0

        if learn:

            clipped = m3.update_memory(
                M,
                learned_code,
                mask
            )

        logs.append({
            "tick": t,
            "eligible": int(boundary),
            "boundary": int(boundary),
            "update": int(learn),

            # A new recurrence-based update
            # refers to the preceding interval.
            "source_tick": (
                t - 1 if learn else -1
            ),

            "novelty": m3.novelty_score(
                M, a
            ),

            "clipped_weights": clipped,

            "max_abs_weight": float(
                np.abs(M).max()
            ),

            "weight_rms": float(
                np.sqrt(np.mean(M ** 2))
            ),

            "trace_match":
                trace_result["match"],

            "ambiguous_match":
                trace_result["ambiguous_match"],

            "evicted":
                trace_result["evicted"],

            "evicted_consolidated":
                trace_result[
                    "evicted_consolidated"
                ],

            "trace_strength":
                trace_result["strength"],

            "cache_occupancy": (
                int(cache.used.sum())
                if cache is not None
                else 0
            ),

            "cache_bytes": (
                cache.storage_bytes
                if cache is not None
                else 0
            )
        })

        previous_activity = activity.copy()
        previous_code = a.copy()

        codes.append(a.copy())

        if t in phase_index:

            checkpoint = phase_index[t]

            snapshots[checkpoint] = M.copy()

            if cache is not None:

                cache_snapshots[checkpoint] = (
                    cache.snapshot()
                )

    # Do not flush the final pending episode.
    # Stream termination must not become
    # an extra learning signal.

    return {
        "logs": logs,
        "codes": np.asarray(codes),
        "snapshots": snapshots,
        "cache_snapshots": cache_snapshots
    }


# ==========================================
# 5. MATCHED RANDOM WRITE BUDGET
# ==========================================

def make_yoked_schedule(
    donor,
    phase_ends,
    seed
):

    rng = np.random.default_rng(seed)

    start = 0
    schedule = set()

    for end in phase_ends:

        records = donor["logs"][
            start:end + 1
        ]

        eligible = [
            r["tick"]
            for r in records
            if r["boundary"]
        ]

        writes = sum(
            r["update"] for r in records
        )

        assert writes <= len(eligible)

        if writes:

            chosen = rng.choice(
                eligible,
                size=writes,
                replace=False
            )

            schedule.update(
                int(t) for t in chosen
            )

        start = end + 1

    return schedule


# ==========================================
# 6. RECORD ACTUAL LEARNING BEHAVIOUR
# ==========================================

def record_lifetime(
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

    for t, (log, code) in enumerate(
        zip(result["logs"], result["codes"])
    ):

        event = events[t]

        source_tick = log.get(
            "source_tick",
            t if log["update"] else -1
        )

        source = (
            events[source_tick]
            if source_tick >= 0
            else None
        )

        actual = patterns["pool"][
            event["pattern_id"]
        ]

        row = {
            "seed": seed,
            "system": system,
            "family": family,
            "regime": regime,
            "policy": policy,

            "tick": t,
            "phase": event["phase"],
            "pattern_id": event["pattern_id"],
            "recurring": event["recurring"],

            "update": log["update"],
            "source_tick": source_tick,

            "written_pattern": (
                source["pattern_id"]
                if source is not None
                else -1
            ),

            "written_recurring": (
                source["recurring"]
                if source is not None
                else 0
            ),

            "encoding_accuracy": float(
                np.mean(code == actual)
            ),

            "eligible": log["eligible"],
            "boundary": log.get("boundary", 0),
            "novelty": log["novelty"],

            "clipped_weights":
                log["clipped_weights"],

            "max_abs_weight":
                log["max_abs_weight"],

            "weight_rms":
                log["weight_rms"],

            "trace_match":
                log.get("trace_match", 0),

            "ambiguous_match":
                log.get("ambiguous_match", 0),

            "evicted":
                log.get("evicted", 0),

            "evicted_consolidated":
                log.get(
                    "evicted_consolidated", 0
                ),

            "trace_strength":
                log.get("trace_strength", 0.0),

            "cache_occupancy":
                log.get("cache_occupancy", 0),

            "cache_bytes":
                log.get("cache_bytes", 0)
        }

        rows.append(row)
        STREAMS.append(row)

    writes = [
        r for r in rows if r["update"]
    ]

    recurring_writes = [
        r for r in writes
        if r["written_recurring"]
    ]

    distinct_recurring = {
        r["written_pattern"]
        for r in recurring_writes
    }

    LIFETIMES.append({
        "seed": seed,
        "system": system,
        "family": family,
        "regime": regime,
        "policy": policy,

        "ticks": len(rows),

        "updates": len(writes),

        "recurring_updates":
            len(recurring_writes),

        "transient_updates": (
            len(writes)
            - len(recurring_writes)
        ),

        "recurring_coverage":
            len(distinct_recurring) / 16,

        "repeat_recurring_writes": (
            len(recurring_writes)
            - len(distinct_recurring)
        ),

        "encoding_accuracy": float(
            np.mean([
                r["encoding_accuracy"]
                for r in rows
            ])
        ),

        "evictions": sum(
            r["evicted"] for r in rows
        ),

        "consolidated_evictions": sum(
            r["evicted_consolidated"]
            for r in rows
        ),

        "ambiguous_matches": sum(
            r["ambiguous_match"]
            for r in rows
        ),

        "clipped_weights": sum(
            r["clipped_weights"]
            for r in rows
        ),

        "max_abs_weight": max(
            r["max_abs_weight"]
            for r in rows
        ),

        "cache_bytes": max(
            r["cache_bytes"] for r in rows
        ),

        "peak_occupancy": max(
            r["cache_occupancy"]
            for r in rows
        )
    })


# ==========================================
# 7. CACHE-ONLY RETRIEVAL CONTROL
# ==========================================

def cache_only_probe(
    snapshot,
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

    templates = snapshot["codes"]

    known = patterns["pool"][
        :8 * (checkpoint + 1)
    ]

    for i, meta in enumerate(metadata):

        shown = visible[i]
        hidden = ~shown

        # This diagnostic comparator receives
        # exact visible sensory bits only.
        # Hidden bits and pattern IDs are not
        # used to select a template.

        cue = P[i, shown]

        rng = np.random.default_rng(
            seed * 100000 + checkpoint * 1000 + i
        )

        if len(templates):

            distances = np.count_nonzero(
                templates[:, shown] != cue,
                axis=1
            )

            candidates = np.flatnonzero(
                distances == distances.min()
            )

            selected = int(
                rng.choice(candidates)
            )

            reconstructed = (
                templates[selected].copy()
            )

            ties = len(candidates)

        else:

            reconstructed = rng.choice(
                [-1, 1], size=N
            )

            ties = 0

        reconstructed[shown] = cue

        target = P[i]

        identity = float("nan")

        if meta["kind"] == "recurring":

            pid = meta["pattern_id"]

            similarity = np.mean(
                known[:, hidden]
                == reconstructed[None, hidden],
                axis=1
            )

            identity = int(
                similarity[pid]
                > np.max(
                    np.delete(similarity, pid)
                )
            )

        CACHE_TRIALS.append({
            "seed": seed,
            "system": system,
            "family": family,
            "regime": regime,
            "policy": policy,
            "checkpoint": checkpoint,
            **meta,

            "hidden_accuracy": float(
                np.mean(
                    reconstructed[hidden]
                    == target[hidden]
                )
            ),

            "identity_correct": identity,

            "exact_recall": int(
                np.all(
                    reconstructed == target
                )
            ),

            "templates_available":
                len(templates),

            "nearest_template_ties": ties
        })


# ==========================================
# 8. MAIN EXPERIMENTAL GRID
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
        stream_start = len(STREAMS)

        for family in FAMILIES:

            patterns = m3.make_patterns(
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

                calibration_accuracy = np.mean(
                    validation_code
                    == patterns["validation"]
                )

                print(
                    f"{system} | {family} | "
                    f"Calibration "
                    f"{calibration_accuracy:.2%}",
                    flush=True
                )

                for regime in REGIMES:

                    (
                        events,
                        phase_ends,
                        oracle_schedule
                    ) = m3.make_stream(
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

                        if policy in (
                            "selective",
                            "oracle",
                            "frozen"
                        ):

                            schedule = (
                                oracle_schedule
                                if policy == "oracle"
                                else None
                            )

                            result = m3.run_stream(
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

                        else:

                            schedule = None

                            if policy == "yoked32":

                                schedule = (
                                    make_yoked_schedule(
                                        runs[
                                            "recurrence32"
                                        ],
                                        phase_ends,
                                        seed + 70000
                                    )
                                )

                            result = run_recurrence(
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

                        record_lifetime(
                            result,
                            events,
                            patterns,
                            seed,
                            system,
                            family,
                            regime,
                            policy
                        )

                        info = LIFETIMES[-1]

                        print(
                            f"  {regime:10s} | "
                            f"{policy:24s} | "
                            f"Writes "
                            f"{info['updates']:3d} | "
                            f"Recurring "
                            f"{info['recurring_updates']:3d} | "
                            f"Transient "
                            f"{info['transient_updates']:3d} | "
                            f"Coverage "
                            f"{info['recurring_coverage']:.2%}",
                            flush=True
                        )

                    # Verify exact write-budget
                    # equality within each phase.

                    start = 0

                    for end in phase_ends:

                        def writes(policy):

                            return sum(
                                r["update"]
                                for r in runs[policy][
                                    "logs"
                                ][start:end + 1]
                            )

                        assert writes(
                            "recurrence32"
                        ) == writes("yoked32")

                        start = end + 1

                    for checkpoint in (0, 1):

                        P, visible, meta = (
                            m3.make_probes(
                                seed,
                                patterns,
                                events,
                                checkpoint
                            )
                        )

                        # Reuse the validated
                        # three-condition recall
                        # implementation.

                        for start in (0, 3, 6):

                            group = POLICIES[
                                start:start + 3
                            ]

                            matrices = [
                                runs[p]["snapshots"][
                                    checkpoint
                                ]
                                for p in group
                            ]

                            outputs = m2.recall_all(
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

                            for policy, output in zip(
                                group, outputs
                            ):

                                m3.score_probes(
                                    output,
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

                                if policy in CAPACITIES:

                                    snapshot = runs[
                                        policy
                                    ]["cache_snapshots"][
                                        checkpoint
                                    ]

                                    cache_only_probe(
                                        snapshot,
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
                            (
                                f"{system}_{family}_"
                                f"{regime}.npz"
                            ),

                            fast_weights=W,
                            mask=masks[degree],

                            **{
                                f"{p}_phase{k}":
                                    runs[p]["snapshots"][k]

                                for p in POLICIES
                                for k in (0, 1)
                            },

                            **{
                                f"{p}_cache_phase{k}":
                                    runs[p][
                                        "cache_snapshots"
                                    ][k]["codes"]

                                for p in CAPACITIES
                                for k in (0, 1)
                            }
                        )

        m3.write_csv(
            f"trials_seed_{seed}.csv",
            TRIALS[trial_start:]
        )

        m3.write_csv(
            f"stream_seed_{seed}.csv",
            STREAMS[stream_start:]
        )


# ==========================================
# 9. CACHE-ONLY AGGREGATE RESULTS
# ==========================================

def summarize_cache():

    groups = defaultdict(list)

    for r in CACHE_TRIALS:

        if r["kind"] != "recurring":
            continue

        key = tuple(
            r[k]
            for k in m3.GROUP + ["seed"]
        )

        groups[key].append(r)

    seed_rows = []

    for key, records in groups.items():

        item = dict(zip(
            m3.GROUP + ["seed"], key
        ))

        for metric in (
            "hidden_accuracy",
            "identity_correct",
            "exact_recall",
            "templates_available",
            "nearest_template_ties"
        ):

            item[metric] = m3.mean([
                r[metric] for r in records
            ])

        seed_rows.append(item)

    m3.write_csv(
        "cache_seed_summary.csv",
        seed_rows
    )

    groups = defaultdict(list)

    for r in seed_rows:

        key = tuple(
            r[k] for k in m3.GROUP
        )

        groups[key].append(r)

    summary = []

    for key, records in groups.items():

        assert len(records) == len(SEEDS)

        item = dict(zip(m3.GROUP, key))

        for metric in (
            "hidden_accuracy",
            "identity_correct",
            "exact_recall",
            "templates_available",
            "nearest_template_ties"
        ):

            item[metric] = m3.mean([
                r[metric] for r in records
            ])

        summary.append(item)

    m3.write_csv(
        "cache_summary.csv", summary
    )

    return summary


# ==========================================
# 10. PREDEFINED DECISION CRITERIA
# ==========================================

def assess(seed_rows):

    lookup = {
        tuple(
            r[k]
            for k in m3.GROUP + ["seed"]
        ): r
        for r in seed_rows
    }

    life_lookup = {
        (
            r["system"],
            r["family"],
            r["regime"],
            r["policy"],
            r["seed"]
        ): r
        for r in LIFETIMES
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

                def life(policy, name):

                    return np.array([
                        life_lookup[(
                            system,
                            family,
                            regime,
                            policy,
                            s
                        )][name]
                        for s in SEEDS
                    ])

                # Primary hypothesis uses the
                # predetermined 32-slot cache.

                policy = "recurrence32"

                recall = metric(
                    policy, "hidden_accuracy"
                )

                identity = metric(
                    policy, "identity_correct"
                )

                release = metric(
                    policy, "released_accuracy"
                )

                frozen_gain = recall - metric(
                    "frozen",
                    "hidden_accuracy"
                )

                old_gap = recall - metric(
                    "selective",
                    "hidden_accuracy"
                )

                old_identity_gap = (
                    identity - metric(
                        "selective",
                        "identity_correct"
                    )
                )

                yoked_gain = identity - metric(
                    "yoked32",
                    "identity_correct"
                )

                writes = life(
                    policy, "updates"
                )

                old_writes = life(
                    "selective", "updates"
                )

                transient = life(
                    policy, "transient_updates"
                )

                coverage = life(
                    policy, "recurring_coverage"
                )

                transient_fraction = (
                    transient.sum()
                    / max(writes.sum(), 1)
                )

                write_ratio = (
                    writes.sum()
                    / max(old_writes.sum(), 1)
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
                        frozen_gain.mean() >= 0.15
                        and np.sum(
                            frozen_gain > 0
                        ) >= 4
                    ),

                    "coverage": bool(
                        coverage.mean() >= 0.875
                    ),

                    "transient_suppression": bool(
                        transient_fraction <= 0.10
                    )
                }

                if regime == "overlap":

                    criteria.update({

                        "recall_gain_over_old": bool(
                            old_gap.mean() >= 0.05
                            and np.sum(
                                old_gap > 0
                            ) >= 4
                        ),

                        "write_reduction": bool(
                            write_ratio <= 0.65
                        ),

                        "identity_gain_over_yoked": bool(
                            yoked_gain.mean() >= 0.05
                            and np.sum(
                                yoked_gain > 0
                            ) >= 4
                        )
                    })

                else:

                    # Preserve previously
                    # successful performance.

                    criteria.update({

                        "persistent_recall_preserved":
                            bool(
                                old_gap.mean() >= -0.05
                                and np.sum(
                                    old_gap >= -0.05
                                ) >= 4
                            ),

                        "persistent_identity_preserved":
                            bool(
                                old_identity_gap.mean()
                                >= -0.05
                            )
                    })

                decision = {

                    "system": system,
                    "family": family,
                    "regime": regime,
                    "primary_policy": policy,

                    "recall": float(recall.mean()),

                    "identity": float(
                        identity.mean()
                    ),

                    "release": float(
                        release.mean()
                    ),

                    "coverage": float(
                        coverage.mean()
                    ),

                    "mean_writes": float(
                        writes.mean()
                    ),

                    "transient_write_fraction":
                        float(transient_fraction),

                    "write_ratio_vs_selective":
                        float(write_ratio),

                    "recall_gain_vs_selective":
                        float(old_gap.mean()),

                    "identity_gain_vs_yoked":
                        float(yoked_gain.mean()),

                    "criteria": criteria,

                    "passed": all(
                        criteria.values()
                    )
                }

                decisions.append(decision)

                print(
                    json.dumps(decision),
                    flush=True
                )

                for control in POLICIES:

                    if control == policy:
                        continue

                    for seed in SEEDS:

                        a = get(policy, seed)
                        b = get(control, seed)

                        paired.append({
                            "system": system,
                            "family": family,
                            "regime": regime,
                            "seed": seed,
                            "control": control,

                            **{
                                f"delta_{name}":
                                    a[name] - b[name]

                                for name in (
                                    "hidden_accuracy",
                                    "identity_correct",
                                    "released_accuracy",
                                    "early_memory_accuracy",
                                    "familiarity_auc"
                                )
                            }
                        })

    m3.write_csv("paired.csv", paired)

    with open(
        RESULTS / "decision.json", "w"
    ) as f:

        json.dump(
            decisions, f, indent=4
        )


# ==========================================
# 11. SCIENTIFIC VISUALIZATIONS
# ==========================================

def plots(summary, cache_summary):

    def get(
        source,
        system,
        family,
        regime,
        policy,
        checkpoint=1
    ):

        rows = [
            r for r in source

            if r["system"] == system
            and r["family"] == family
            and r["regime"] == regime
            and r["policy"] == policy
            and r["checkpoint"] == checkpoint
            and r["erasure"] == 0.50
        ]

        assert len(rows) == 1

        return rows[0]

    def life_mean(
        system,
        family,
        regime,
        policy,
        metric
    ):

        rows = [
            r for r in LIFETIMES

            if r["system"] == system
            and r["family"] == family
            and r["regime"] == regime
            and r["policy"] == policy
        ]

        assert len(rows) == len(SEEDS)

        return np.mean([
            r[metric] for r in rows
        ])

    short = [
        "Selective", "R16", "R32", "R64",
        "R32 no decay", "Onset",
        "Yoked", "Oracle", "Frozen"
    ]

    # A. Recall, identity and retention.

    for metric in (
        "hidden_accuracy",
        "identity_correct",
        "released_accuracy"
    ):

        fig, axes = plt.subplots(
            2, 2, figsize=(17, 10)
        )

        for i, family in enumerate(FAMILIES):

            for j, regime in enumerate(REGIMES):

                ax = axes[i, j]
                x = np.arange(len(POLICIES))

                for k, system in enumerate(SYSTEMS):

                    values = [
                        100 * get(
                            summary,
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
                    x, short,
                    rotation=30,
                    ha="right"
                )

                ax.set_ylim(0, 105)

                ax.set_title(
                    f"{family} — {regime}"
                )

                ax.set_ylabel("Accuracy (%)")
                ax.legend(fontsize=8)

        fig.tight_layout()

        fig.savefig(
            RESULTS / f"{metric}.png",
            dpi=180
        )

        plt.close(fig)

    # B. Learning update composition.

    fig, axes = plt.subplots(
        2, 2, figsize=(16, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]

            recurring = [
                life_mean(
                    "EQUINOX-S63",
                    family, regime, p,
                    "recurring_updates"
                )
                for p in POLICIES
            ]

            transient = [
                life_mean(
                    "EQUINOX-S63",
                    family, regime, p,
                    "transient_updates"
                )
                for p in POLICIES
            ]

            x = np.arange(len(POLICIES))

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
                x, short,
                rotation=30,
                ha="right"
            )

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.set_ylabel("Mean memory writes")
            ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "memory_writes.png",
        dpi=180
    )

    plt.close(fig)

    # C. Capacity against memory performance.

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]

            for system in SYSTEMS:

                values = [
                    100 * get(
                        summary,
                        system,
                        family,
                        regime,
                        f"recurrence{capacity}"
                    )["hidden_accuracy"]

                    for capacity in (16, 32, 64)
                ]

                ax.plot(
                    [16, 32, 64],
                    values,
                    marker="o",
                    label=system
                )

            ax.set_ylim(0, 105)
            ax.set_xticks([16, 32, 64])
            ax.set_xlabel("Temporary trace slots")
            ax.set_ylabel("Recall (%)")

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "trace_capacity.png",
        dpi=180
    )

    plt.close(fig)

    # D. Actual temporary trace dynamics.

    fig, axes = plt.subplots(
        2, 2, figsize=(16, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]

            rows = [
                r for r in STREAMS

                if r["seed"] == SEEDS[0]
                and r["system"] == "EQUINOX-S63"
                and r["family"] == family
                and r["regime"] == regime
                and r["policy"] == "recurrence32"
            ]

            boundaries = [
                r for r in rows
                if r["boundary"]
            ]

            updates = [
                r for r in rows
                if r["update"]
            ]

            ax.scatter(
                [r["tick"] for r in boundaries],
                [
                    r["trace_strength"]
                    for r in boundaries
                ],
                s=13,
                label="Episode trace"
            )

            ax.scatter(
                [r["tick"] for r in updates],
                [
                    r["trace_strength"]
                    for r in updates
                ],
                s=45,
                marker="x",
                label="Consolidation"
            )

            ax.axhline(
                CONSOLIDATION_THRESHOLD,
                color="gray",
                linestyle="--"
            )

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.set_xlabel("Observation interval")
            ax.set_ylabel("Recurrence evidence")
            ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "recurrence_dynamics.png",
        dpi=180
    )

    plt.close(fig)

    # E. Associative memory versus
    # direct temporary-cache retrieval.

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]

            x = np.arange(3)

            for k, (source, label) in enumerate((
                (summary, "Associative recall"),
                (cache_summary, "Cache-only recall")
            )):

                values = [
                    100 * get(
                        source,
                        "EQUINOX-S63",
                        family,
                        regime,
                        f"recurrence{capacity}"
                    )["hidden_accuracy"]

                    for capacity in (16, 32, 64)
                ]

                ax.bar(
                    x + (k - 0.5) * 0.35,
                    values,
                    width=0.35,
                    label=label
                )

            ax.set_xticks(
                x, ["16 slots", "32 slots", "64 slots"]
            )

            ax.set_ylim(0, 105)

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.set_ylabel("Missing-bit recall (%)")
            ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "cache_vs_associative.png",
        dpi=180
    )

    plt.close(fig)

    # F. Retention across environmental phases.

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10)
    )

    for i, family in enumerate(FAMILIES):

        for j, regime in enumerate(REGIMES):

            ax = axes[i, j]

            for policy in (
                "selective",
                "recurrence16",
                "recurrence32",
                "recurrence64",
                "oracle"
            ):

                values = [
                    100 * get(
                        summary,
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
                ["Phase 1", "Phase 2"]
            )

            ax.set_ylim(0, 105)
            ax.set_ylabel("Early-memory recall (%)")

            ax.set_title(
                f"{family} — {regime}"
            )

            ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "retention.png",
        dpi=180
    )

    plt.close(fig)

    # G. Actual associative connectivity.

    fig, axes = plt.subplots(
        3, 3, figsize=(13, 12)
    )

    with np.load(
        RESULTS /
        "EQUINOX-S63_correlated_overlap.npz"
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
# 12. MATHEMATICAL AND CAUSAL VALIDATION
# ==========================================

def self_test():

    m3.self_test()

    patterns = m1.pattern_pool(
        42, 8
    )

    a, b = patterns[:2]

    assert np.count_nonzero(a != b) > 4

    # First encounter must not consolidate.
    # Second nearby encounter must.

    cache = RecurrenceCache(
        capacity=2,
        tau=TRACE_TAU
    )

    assert not cache.observe(
        a, 0
    )["consolidate"]

    result = cache.observe(a, 20)

    expected = 1 + np.exp(
        -20 / TRACE_TAU
    )

    np.testing.assert_allclose(
        result["strength"],
        expected,
        atol=1e-12
    )

    assert result["consolidate"]

    # No repeated consolidation while retained.

    assert not cache.observe(
        a, 40
    )["consolidate"]

    # A sufficiently long interval prevents
    # immediate recurrence consolidation.

    cache = RecurrenceCache(
        capacity=2,
        tau=TRACE_TAU
    )

    cache.observe(a, 0)

    assert not cache.observe(
        a, 400
    )["consolidate"]

    # Fixed storage and deterministic eviction.

    cache = RecurrenceCache(
        capacity=2,
        tau=TRACE_TAU
    )

    cache.observe(a, 0)
    cache.observe(b, 1)

    c = next(
        p for p in patterns[2:]

        if np.count_nonzero(p != a) > 4
        and np.count_nonzero(p != b) > 4
    )

    result = cache.observe(c, 2)

    assert result["evicted"] == 1
    assert cache.used.sum() == 2

    assert not np.any(
        np.all(
            cache.codes == a,
            axis=1
        )
    )

    assert cache.storage_bytes == 164

    # Episode detection must recognize
    # one-interval encounters.

    detector = EpisodeDetector()

    assert detector.observe(a) is None

    np.testing.assert_array_equal(
        detector.observe(b), a
    )

    assert detector.observe(b) is None

    np.testing.assert_array_equal(
        detector.observe(a), b
    )

    # Synthetic end-to-end trace mechanism.
    # Repeating A within one episode must
    # not be mistaken for separate encounters.

    detector = EpisodeDetector()

    cache = RecurrenceCache(
        capacity=8,
        tau=TRACE_TAU
    )

    sequence = [a, a, a, b, a, c]
    consolidations = []

    for t, code in enumerate(sequence):

        completed = detector.observe(code)

        if completed is not None:

            result = cache.observe(
                completed, t - 1
            )

            if result["consolidate"]:

                consolidations.append(t)

    assert consolidations == [5]

    # Yoked schedule must preserve exact
    # write counts in each phase.

    donor = {
        "logs": [
            {
                "tick": t,
                "boundary": int(t % 2 == 0),
                "update": int(t % 4 == 0)
            }
            for t in range(16)
        ]
    }

    schedule = make_yoked_schedule(
        donor, [7, 15], 42
    )

    assert len(schedule) == 4

    assert sum(
        t < 8 for t in schedule
    ) == 2

    print(
        "Recurrence decay, consolidation, "
        "bounded storage, episode isolation "
        "and yoked-budget tests passed."
    )


# ==========================================
# 13. CONFIGURATION AND EXECUTION
# ==========================================

def save_config():

    config = {
        "experiment": "MEMORIA-0003B",
        "neurons": N,
        "seeds": SEEDS,
        "dt_ms": DT,
        "systems": SYSTEMS,
        "families": FAMILIES,
        "regimes": REGIMES,
        "policies": POLICIES,
        "capacities": CAPACITIES,

        "match_bits": MATCH_BITS,
        "boundary_bits": BOUNDARY_BITS,

        "trace_tau_observation_intervals":
            TRACE_TAU,

        "consolidation_threshold":
            CONSOLIDATION_THRESHOLD,

        "primary_policy": "recurrence32",

        "stream_memory_gain":
            m3.STREAM_MEMORY_GAIN,

        "weight_limit":
            m3.WEIGHT_LIMIT,

        "continuous_neural_state": True,

        "final_episode_flush": False,

        "trace_array_bytes_per_slot": 82,

        "total_lifetime_runs": 540,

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
        "\n=== MEMORIA-0003B VALIDATION ==="
    )

    self_test()
    save_config()

    experiment()

    keys = m3.GROUP + [
        "seed",
        "kind",
        "pattern_id",
        "repeat"
    ]

    assert len(TRIALS) == 155520

    assert len({
        tuple(r[k] for k in keys)
        for r in TRIALS
    }) == len(TRIALS)

    assert len(LIFETIMES) == 540

    m3.write_csv(
        "evaluations.csv", TRIALS
    )

    m3.write_csv(
        "stream.csv", STREAMS
    )

    m3.write_csv(
        "lifetimes.csv", LIFETIMES
    )

    m3.write_csv(
        "cache_evaluations.csv",
        CACHE_TRIALS
    )

    seed_rows, summary = m3.summarize()

    cache_summary = summarize_cache()

    print(
        "\n=== DECISION CRITERIA ==="
    )

    assess(seed_rows)

    plots(summary, cache_summary)

    print(
        "\nLifetime runs:", len(LIFETIMES)
    )

    print(
        "Recall records:", len(TRIALS)
    )

    print(
        "Stream observations:", len(STREAMS)
    )

    print(
        "Cache-only recall records:",
        len(CACHE_TRIALS)
    )

    print(
        "Aggregate groups:", len(summary)
    )

    print(
        "Elapsed seconds:",
        time.perf_counter() - start
    )

    print(
        "MEMORIA-0003B completed."
    )


if __name__ == "__main__":

    main()
