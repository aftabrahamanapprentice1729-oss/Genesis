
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
# 1. PREVIOUS GENESIS COMPONENTS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "complexus1",
    ROOT / "experiments"
    / "COMPLEXUS-0001" / "experiment.py"
)

old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)

ref = old.ref

N = old.N
IDS = np.arange(N)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEEDS = [82, 83, 84, 85, 86]

EXPERIENCES = [
    (131, 141),
    (132, 142)
]

FREQUENCY_SEEDS = [151, 152]

DT = 1.0
STIMULUS_MS = 20

WASHOUT = 32
RIDGE = 0.05

LAGS = [0, 1, 2, 4, 8, 16, 32]
PRIMARY_LAGS = [1, 2, 4, 8]

QUIET_DELAYS = [
    0, 40, 80, 160, 320, 640, 1000
]

TRAIN_CONTEXTS = 24
TEST_CONTEXTS = 12

MU_ACTIVE = 0.008
MU_DAMPED = -0.025

BETA = 0.04
COUPLING = 0.025

OSC_TO_LIF = 0.10
LIF_TO_OSC = 0.025
SPIKE_TRACE_TAU = 20.0

DENOMINATOR = (
    6 * abs(ref.E_WEIGHT)
    + 2 * abs(ref.I_WEIGHT)
)

# Preserve the integrated current of the
# original reference synapse at dt = 1 ms.

REFERENCE_CHARGE = (
    1.0 / -np.expm1(-1.0 / 10.0)
)

ROWS = []
QUIET_ROWS = []
PAIRS = []
CONVERGENCE = []


# ==========================================
# 2. EXPERIMENTAL CONDITIONS
# ==========================================

def condition(
    kind="oscillator",
    mu=MU_DAMPED,
    ratio=None,
    beta=BETA,
    coupled=True,
    rotate=True,
    cross=False
):

    return dict(
        kind=kind,
        mu=mu,
        ratio=ratio,
        beta=beta,
        coupled=coupled,
        rotate=rotate,
        cross=cross
    )


SPECS = {

    "NEXUS":
        condition(kind="lif"),

    "PHASE_damped":
        condition(mu=-0.025),

    "PHASE_weak_damped":
        condition(mu=-0.0125),

    "PHASE_near_zero":
        condition(mu=-0.004),

    "PHASE_zero":
        condition(mu=0.0),

    "PHASE_weak_active":
        condition(mu=0.004),

    "PHASE_active":
        condition(mu=0.008),

    "CHIMERA_25":
        condition(ratio=0.25),

    "CHIMERA_50":
        condition(ratio=0.50),

    "CHIMERA_75":
        condition(ratio=0.75),

    "PHASE_mean":
        condition(
            mu=(MU_ACTIVE + MU_DAMPED) / 2
        ),

    "PHASE_damped_uncoupled":
        condition(coupled=False),

    "PHASE_active_uncoupled":
        condition(
            mu=MU_ACTIVE,
            coupled=False
        ),

    "CHIMERA_uncoupled":
        condition(
            ratio=0.50,
            coupled=False
        ),

    "LINEAR_coupled":
        condition(beta=0.0),

    "LINEAR_uncoupled":
        condition(
            beta=0.0,
            coupled=False
        ),

    "PHASE_nonrotating":
        condition(rotate=False),

    "CHIMERA_X_parallel":
        condition(
            kind="hybrid",
            ratio=0.50,
            cross=False
        ),

    "CHIMERA_X_linked":
        condition(
            kind="hybrid",
            ratio=0.50,
            cross=True
        )
}

assert len(SPECS) == 19

QUIET_CONDITIONS = [

    "NEXUS",

    "PHASE_damped",

    "PHASE_active",

    "PHASE_active_uncoupled",

    "LINEAR_uncoupled",

    "PHASE_mean",

    "CHIMERA_50",

    "CHIMERA_X_parallel",

    "CHIMERA_X_linked"
]

CONVERGENCE_CONDITIONS = [

    "NEXUS",

    "PHASE_damped",

    "PHASE_active",

    "LINEAR_uncoupled",

    "CHIMERA_50",

    "CHIMERA_X_linked"
]


# ==========================================
# 3. MATCHED POPULATION ASSIGNMENTS
# ==========================================

def balanced_subset(ids, fraction, seed):

    rng = np.random.default_rng(seed)

    selected = []

    for mask in (
        old.EXCITATORY,
        old.INHIBITORY
    ):

        group = ids[mask[ids]]

        count = round(
            fraction * len(group)
        )

        selected.extend(
            rng.permutation(group)[:count]
        )

    return np.sort(
        np.asarray(selected, dtype=int)
    )


def population(name, frequency_seed):

    cfg = SPECS[name]

    if cfg["kind"] == "lif":

        lif_ids = IDS.copy()
        osc_ids = np.empty(0, dtype=int)

    elif cfg["kind"] == "hybrid":

        osc_ids = balanced_subset(
            IDS,
            0.50,
            frequency_seed + 80000
        )

        lif_ids = np.setdiff1d(
            IDS, osc_ids
        )

    else:

        osc_ids = IDS.copy()
        lif_ids = np.empty(0, dtype=int)

    mu = np.full(
        len(osc_ids),
        cfg["mu"],
        dtype=float
    )

    if cfg["ratio"] is not None:

        active_ids = balanced_subset(
            osc_ids,
            cfg["ratio"],
            frequency_seed + 90000
        )

        mu[:] = MU_DAMPED

        mu[
            np.isin(osc_ids, active_ids)
        ] = MU_ACTIVE

    assert len(lif_ids) + len(osc_ids) == N

    return lif_ids, osc_ids, mu


def build_reference(seed):

    W, xy, _ = old.build(

        seed,

        "random",

        ref.E_WEIGHT,

        ref.I_WEIGHT
    )

    old.validate(W != 0)

    return W, xy


# ==========================================
# 4. UNIFIED BATCHED DYNAMICAL SYSTEM
# ==========================================

class Brain:

    def __init__(
        self,
        W,
        name,
        frequency_seed,
        dt=DT,
        batch=1
    ):

        self.name = name
        self.cfg = SPECS[name]
        self.dt = float(dt)

        self.steps = round(
            STIMULUS_MS / self.dt
        )

        assert np.isclose(
            self.steps * self.dt,
            STIMULUS_MS
        )

        self.l, self.o, self.mu = (
            population(
                name, frequency_seed
            )
        )

        nl = len(self.l)
        no = len(self.o)

        self.V = np.full(
            (batch, nl), -70.0
        )

        self.J = np.zeros(
            (batch, nl)
        )

        self.remaining = np.zeros(
            (batch, nl)
        )

        self.z = np.zeros(
            (batch, no),
            dtype=complex
        )

        self.q = np.zeros(
            (batch, nl)
        )

        omega, orientation, _ = (
            old.phase_parameters(
                frequency_seed
            )
        )

        if not self.cfg["rotate"]:
            omega[:] = 0

        self.rotation = np.exp(
            1j * omega[self.o] * self.dt
        )

        self.orientation = orientation[
            self.o
        ]

        self.syn_decay = np.exp(
            -self.dt / 20.0
        )

        # Charge normalization across dt.

        scale = (
            REFERENCE_CHARGE
            * -np.expm1(-self.dt / 20.0)
            / self.dt
        )

        self.Wll = (

            W[np.ix_(self.l, self.l)]

            * scale
        )

        K = W / DENOMINATOR

        self.Koo = (
            K[np.ix_(self.o, self.o)]
            .astype(complex)
        )

        if not self.cfg["coupled"]:
            self.Koo[:] = 0

        # L = LIF population
        # O = oscillator population
        #
        # Rows are target neurons.
        # Columns are source neurons.

        self.Klo = K[
            np.ix_(self.l, self.o)
        ]

        self.Kol = K[
            np.ix_(self.o, self.l)
        ]

        self.trace_decay = np.exp(
            -self.dt / SPIKE_TRACE_TAU
        )

        self.batch = batch

    def step(self, current):

        cfg = self.cfg
        dt = self.dt

        # Use previous states for both
        # cross-population pathways.

        if len(self.l):

            lif_current = current[
                :, self.l
            ].copy()

            if cfg["cross"]:

                lif_current += (

                    OSC_TO_LIF

                    * (
                        self.z.real
                        @ self.Klo.T
                    )
                )

        if len(self.o):

            drive = (

                0.035
                * current[:, self.o]
                / 0.28
                * self.orientation
            )

            if cfg["cross"]:

                drive += (

                    LIF_TO_OSC

                    * (self.q @ self.Kol.T)

                    * self.orientation
                )

            change = (

                (
                    self.mu
                    - cfg["beta"]
                    * np.abs(self.z) ** 2
                )

                * self.z

                + COUPLING
                * (self.z @ self.Koo.T)

                + drive
            )

            self.z = (

                self.z + dt * change

            ) * self.rotation

        spikes = np.zeros(
            self.V.shape,
            dtype=bool
        )

        if len(self.l):

            active = (
                self.remaining <= 1e-10
            )

            dv = (

                dt / 20.0

                * (
                    -(self.V + 70.0)

                    + 100.0
                    * (
                        lif_current
                        + self.J
                    )
                )
            )

            self.V[active] += dv[active]

            self.V[~active] = -70.0

            spikes = (

                active

                & (self.V >= -55.0)
            )

            self.remaining = np.maximum(

                self.remaining - dt,

                0.0
            )

            self.V[spikes] = -70.0

            self.remaining[spikes] = 5.0

            self.J = (

                self.syn_decay * self.J

                + spikes @ self.Wll.T
            )

            if cfg["cross"]:

                self.q = (

                    self.trace_decay * self.q

                    + (
                        1 - self.trace_decay
                    )

                    * (20.0 / dt)

                    * spikes
                )

        return spikes

    def interval(self, current):

        counts = np.zeros(
            self.V.shape
        )

        for _ in range(self.steps):

            counts += self.step(current)

        # Equal 128 accessible features
        # across all architectures.

        features = np.zeros(
            (self.batch, 2 * N)
        )

        features[:, self.l] = counts

        features[:, N + self.l] = (
            (self.V + 70.0) / 15.0
        )

        features[:, self.o] = self.z.real

        features[:, N + self.o] = self.z.imag

        if not np.all(
            np.isfinite(features)
        ):

            raise FloatingPointError(
                f"Non-finite features: {self.name}"
            )

        return features

    def snapshot(self):

        return tuple(

            a.copy()

            for a in (
                self.V,
                self.J,
                self.remaining,
                self.z,
                self.q
            )
        )

    def restore_branches(
        self,
        snapshots
    ):

        arrays = []

        for k in range(5):

            combined = np.concatenate(
                [
                    state[k]
                    for state in snapshots
                ],
                axis=0
            )

            arrays.append(

                np.repeat(
                    combined, 4, axis=0
                )
            )

        (
            self.V,
            self.J,
            self.remaining,
            self.z,
            self.q
        ) = arrays

        self.batch = len(snapshots) * 4

    def state_size(self):

        # Count dynamic real scalar states.
        # Complex z counts as two scalars.
        #
        # q participates only in linked hybrids.

        return (

            3 * len(self.l)

            + 2 * len(self.o)

            + (
                len(self.l)
                if self.cfg["cross"]
                else 0
            )
        )

    def edge_count(self):

        total = (

            np.count_nonzero(self.Wll)

            + np.count_nonzero(self.Koo)
        )

        if self.cfg["cross"]:

            total += (

                np.count_nonzero(self.Klo)

                + np.count_nonzero(self.Kol)
            )

        return int(total)


# ==========================================
# 5. CONTINUOUS SENSORY EXPERIENCE
# ==========================================

def simulate(
    W,
    name,
    frequency_seed,
    currents,
    symbols,
    dt=DT,
    capture=0
):

    brain = Brain(

        W,

        name,

        frequency_seed,

        dt=dt
    )

    X = np.empty(
        (len(symbols), 2 * N)
    )

    snapshots = []

    chosen = set()

    if capture:

        chosen = set(

            np.linspace(

                WASHOUT,

                len(symbols) - 2,

                capture,

                dtype=int
            )
        )

        assert len(chosen) == capture

    for t, symbol in enumerate(symbols):

        X[t] = brain.interval(

            currents[symbol][None, :]

        )[0]

        if t in chosen:

            snapshots.append(
                brain.snapshot()
            )

    for a in brain.snapshot():

        assert np.all(
            np.isfinite(a)
        )

    return (

        X,

        snapshots,

        brain.state_size(),

        brain.edge_count()
    )


# ==========================================
# 6. LINEAR MEASUREMENT INSTRUMENT
# ==========================================

def fit(X, Y):

    mean = X.mean(axis=0)

    std = X.std(axis=0)

    std = np.where(
        std > 1e-6, std, 1.0
    )

    Z = (X - mean) / std

    Z = np.column_stack([
        Z,
        np.ones(len(Z))
    ])

    regularizer = np.eye(
        Z.shape[1]
    )

    regularizer[-1, -1] = 0.0

    B = np.linalg.solve(

        Z.T @ Z / len(Z)

        + RIDGE * regularizer,

        Z.T @ Y / len(Z)
    )

    return mean, std, B


def predict(model, X):

    mean, std, B = model

    Z = (X - mean) / std

    Z = np.column_stack([
        Z,
        np.ones(len(Z))
    ])

    return Z @ B


# ==========================================
# 7. MEMORY, XOR AND PARITY
# ==========================================

def task_targets(symbols):

    idx = np.arange(
        WASHOUT,
        len(symbols)
    )

    output = {}

    for lag in LAGS:

        output[
            f"accuracy_{lag * STIMULUS_MS}ms"
        ] = (

            symbols[idx - lag],

            4,

            None
        )

    a = symbols[idx - 1] & 1
    b = symbols[idx - 2] & 1
    c = symbols[idx - 4] & 1

    output["xor"] = (

        a ^ b,

        2,

        2 * a + b
    )

    output["parity"] = (

        a ^ b ^ c,

        2,

        4 * a + 2 * b + c
    )

    return output


def fit_tasks(X, symbols):

    targets = task_targets(symbols)

    Y = np.concatenate(

        [

            np.eye(classes)[labels]

            for labels, classes, _
            in targets.values()
        ],

        axis=1
    )

    return fit(
        X[WASHOUT:], Y
    )


def measure_tasks(model, X, symbols):

    scores = predict(
        model,
        X[WASHOUT:]
    )

    targets = task_targets(symbols)

    offset = 0

    result = {}

    for name, (
        labels,
        classes,
        groups
    ) in targets.items():

        predicted = np.argmax(

            scores[
                :,
                offset:offset + classes
            ],

            axis=1
        )

        correct = predicted == labels

        if groups is None:

            result[name] = float(
                correct.mean()
            )

        else:

            n_groups = (

                4 if name == "xor"

                else 8
            )

            group_scores = []

            for g in range(n_groups):

                mask = groups == g

                assert mask.any()

                value = float(
                    correct[mask].mean()
                )

                group_scores.append(value)

                result[
                    f"{name}_group_{g}"
                ] = value

            result[
                f"{name}_accuracy"
            ] = float(correct.mean())

            result[
                f"{name}_balanced"
            ] = float(
                np.mean(group_scores)
            )

            result[
                f"{name}_worst"
            ] = min(group_scores)

        offset += classes

    result["primary_memory"] = float(

        np.mean([

            result[
                f"accuracy_{lag * STIMULUS_MS}ms"
            ]

            for lag in PRIMARY_LAGS
        ])
    )

    result["long_memory"] = float(

        np.mean([

            result["accuracy_320ms"],

            result["accuracy_640ms"]
        ])
    )

    return result


# ==========================================
# 8. EXPLICIT HISTORY CONTROLS
# ==========================================

def history_features(
    symbols,
    nonlinear=False
):

    # Separate one-hot history features:
    # A linear decoder sees past symbols,
    # but not their nonlinear combinations.

    features = [

        np.eye(4)[
            np.roll(symbols, lag)
        ]

        for lag in LAGS
    ]

    if nonlinear:

        a = np.roll(symbols, 1) & 1
        b = np.roll(symbols, 2) & 1
        c = np.roll(symbols, 4) & 1

        features.extend([

            np.eye(4)[2 * a + b],

            np.eye(8)[
                4 * a + 2 * b + c
            ]
        ])

    return np.concatenate(
        features, axis=1
    )


def history_controls():

    rows = []

    for _, stream_seed in EXPERIENCES:

        train, test = (
            ref.stimulus_sequences(
                stream_seed
            )
        )

        for nonlinear in (
            False, True
        ):

            Xtrain = history_features(
                train, nonlinear
            )

            Xtest = history_features(
                test, nonlinear
            )

            model = fit_tasks(
                Xtrain, train
            )

            metrics = measure_tasks(
                model, Xtest, test
            )

            if nonlinear:

                assert (
                    metrics["xor_worst"]
                    == 1.0
                )

                assert (
                    metrics["parity_worst"]
                    == 1.0
                )

            row = {

                "stream_seed": stream_seed,

                "control": (

                    "nonlinear_history"

                    if nonlinear

                    else "linear_history"
                ),

                **metrics
            }

            rows.append(row)

            print(

                row["control"],

                f"XOR {metrics['xor_balanced']:.2%}",

                f"Parity {metrics['parity_balanced']:.2%}"
            )

    write_csv(
        "history_controls.csv",
        rows
    )


# ==========================================
# 9. QUIET CUE-RETENTION PROBE
# ==========================================

def quiet_branches(
    W,
    name,
    frequency_seed,
    currents,
    snapshots
):

    brain = Brain(
        W,
        name,
        frequency_seed
    )

    brain.restore_branches(
        snapshots
    )

    labels = np.tile(

        np.arange(4),

        len(snapshots)
    )

    cue_currents = currents[
        labels
    ]

    # All four cues are presented to
    # identical preceding neural states.

    X = brain.interval(
        cue_currents
    )

    recorded = {0: X.copy()}

    trace = [
        brain.z[:4].copy()
    ]

    activity = {}

    def activity_metrics(features):

        osc_rms = (

            float(
                np.sqrt(
                    np.mean(
                        np.abs(brain.z) ** 2
                    )
                )
            )

            if len(brain.o)
            else np.nan
        )

        lif_hz = (

            float(
                features[:, brain.l].mean()
                / 0.020
            )

            if len(brain.l)
            else np.nan
        )

        return osc_rms, lif_hz

    activity[0] = activity_metrics(X)

    zero = np.zeros(
        (brain.batch, N)
    )

    for delay in range(
        20, 1001, 20
    ):

        X = brain.interval(zero)

        trace.append(
            brain.z[:4].copy()
        )

        if delay in QUIET_DELAYS:

            recorded[delay] = X.copy()

            activity[delay] = (
                activity_metrics(X)
            )

    return (

        recorded,

        labels,

        activity,

        np.asarray(trace)
    )


def quiet_probe(
    W,
    name,
    seed,
    frequency_seed,
    currents,
    train_snapshots,
    test_snapshots
):

    A, ya, _, _ = quiet_branches(

        W,

        name,

        frequency_seed,

        currents,

        train_snapshots
    )

    B, yb, activity, trace = (
        quiet_branches(

            W,

            name,

            frequency_seed,

            currents,

            test_snapshots
        )
    )

    Y = np.eye(4)[ya]

    immediate_decoder = fit(
        A[0], Y
    )

    for delay in QUIET_DELAYS:

        # Probe whether information remains
        # accessible at this specific delay.

        decoder = fit(
            A[delay], Y
        )

        retuned_prediction = np.argmax(

            predict(
                decoder,
                B[delay]
            ),

            axis=1
        )

        # Check whether the original cue
        # decoder remains usable without refitting.

        fixed_prediction = np.argmax(

            predict(
                immediate_decoder,
                B[delay]
            ),

            axis=1
        )

        osc_rms, lif_hz = (
            activity[delay]
        )

        QUIET_ROWS.append({

            "seed": seed,

            "frequency_seed":
                frequency_seed,

            "architecture": name,

            "delay_ms": delay,

            "retuned_accuracy": float(
                np.mean(
                    retuned_prediction == yb
                )
            ),

            "fixed_accuracy": float(
                np.mean(
                    fixed_prediction == yb
                )
            ),

            "oscillator_rms":
                osc_rms,

            "lif_firing_hz":
                lif_hz,

            "train_contexts":
                len(train_snapshots),

            "test_contexts":
                len(test_snapshots)
        })

    if seed == SEEDS[0]:

        np.savez_compressed(

            RESULTS / f"quiet_{name}.npz",

            trace=trace,

            times_ms=np.arange(
                len(trace)
            ) * 20
        )


# ==========================================
# 10. EVALUATE ARCHITECTURE
# ==========================================

def evaluate(
    W,
    seed,
    name,
    input_seed,
    stream_seed,
    frequency_seed,
    dt=DT,
    probe=False
):

    start = time.perf_counter()

    currents = ref.input_currents(
        input_seed
    )

    train, test = (
        ref.stimulus_sequences(
            stream_seed
        )
    )

    Xtrain, train_states, states, edges = (
        simulate(

            W,
            name,
            frequency_seed,
            currents,
            train,
            dt=dt,

            capture=(
                TRAIN_CONTEXTS
                if probe else 0
            )
        )
    )

    Xtest, test_states, _, _ = (
        simulate(

            W,
            name,
            frequency_seed,
            currents,
            test,
            dt=dt,

            capture=(
                TEST_CONTEXTS
                if probe else 0
            )
        )
    )

    model = fit_tasks(
        Xtrain, train
    )

    metrics = measure_tasks(
        model, Xtest, test
    )

    lif_ids, osc_ids, _ = population(
        name, frequency_seed
    )

    if len(lif_ids):

        silent_fraction = float(

            np.mean(

                Xtest[
                    WASHOUT:, lif_ids
                ].sum(axis=0) == 0
            )
        )

    else:
        silent_fraction = np.nan

    if len(osc_ids):

        amplitudes = np.sqrt(

            Xtest[
                WASHOUT:, osc_ids
            ] ** 2

            + Xtest[
                WASHOUT:, N + osc_ids
            ] ** 2
        )

        inactive_fraction = float(

            np.mean(

                amplitudes.max(axis=0)
                < 1e-4
            )
        )

    else:
        inactive_fraction = np.nan

    row = {

        "seed": seed,

        "input_seed": input_seed,

        "stream_seed": stream_seed,

        "frequency_seed": frequency_seed,

        "architecture": name,

        "dt_ms": dt,

        **metrics,

        "effective_dimension":
            old.effective_dimension(
                Xtrain
            ),

        "silent_lif_fraction":
            silent_fraction,

        "inactive_oscillator_fraction":
            inactive_fraction,

        "state_variables": states,

        "effective_connections": edges,

        "runtime_seconds":
            time.perf_counter() - start
    }

    if probe:

        quiet_probe(

            W,

            name,

            seed,

            frequency_seed,

            currents,

            train_states,

            test_states
        )

    return row


# ==========================================
# 11. VALIDATION AND REGRESSION
# ==========================================

def self_test():

    assert N == 64
    assert ref.STIMULUS_MS == 20

    W, _ = build_reference(42)

    frequency_seed = 151

    currents = ref.input_currents(43)

    rng = np.random.default_rng(123)

    # Validate the new LIF implementation
    # against COMPLEXUS-0001.

    original = old.make_lif(W)

    candidate = Brain(

        W,

        "NEXUS",

        frequency_seed
    )

    for symbol in rng.integers(
        4, size=100
    ):

        for _ in range(20):

            current = currents[symbol]

            V, S, J = original.step(
                current, 1.0
            )

            spikes = candidate.step(
                current[None, :]
            )

            np.testing.assert_allclose(

                candidate.V[0], V,

                atol=1e-10,
                rtol=1e-10
            )

            np.testing.assert_array_equal(

                spikes[0], S
            )

            np.testing.assert_allclose(

                candidate.J[0], J,

                atol=1e-10,
                rtol=1e-10
            )

    print(
        "LIF trajectory regression passed."
    )

    # Validate pure oscillator dynamics
    # against the previous implementation.

    omega, orientation, _ = (
        old.phase_parameters(
            frequency_seed
        )
    )

    K = W / DENOMINATOR

    for name, mu in (

        ("PHASE_damped", MU_DAMPED),

        ("PHASE_active", MU_ACTIVE)
    ):

        brain = Brain(
            W,
            name,
            frequency_seed
        )

        z = np.zeros(
            N, dtype=complex
        )

        for symbol in rng.integers(
            4, size=100
        ):

            for _ in range(20):

                current = currents[symbol]

                z = old.phase_step(

                    z,

                    K,

                    current,

                    omega,

                    orientation,

                    mu
                )

                brain.step(
                    current[None, :]
                )

                np.testing.assert_allclose(

                    brain.z[0],

                    z,

                    rtol=1e-9,

                    atol=1e-10
                )

    print(
        "Oscillator trajectory regression passed."
    )

    # Check isolated amplitude prediction.

    r = 0.1

    for _ in range(2000):

        r += (

            MU_ACTIVE

            - BETA * r * r

        ) * r

    np.testing.assert_allclose(

        r,

        np.sqrt(
            MU_ACTIVE / BETA
        ),

        rtol=1e-6
    )

    # Check integrated synaptic charge
    # at every tested integration step.

    for dt in (1.0, 0.5, 0.25):

        gain = (

            REFERENCE_CHARGE

            * -np.expm1(-dt / 20)

            / dt
        )

        area = (

            dt * gain

            / -np.expm1(-dt / 20)
        )

        assert np.isclose(
            area,
            REFERENCE_CHARGE
        )

    # Verify mixed population sizes
    # and identical feature budgets.

    for name in SPECS:

        brain = Brain(
            W, name, frequency_seed
        )

        result = brain.interval(
            currents[0][None, :]
        )

        assert result.shape == (1, 128)

        if name.startswith("CHIMERA_X"):

            assert len(brain.l) == 32
            assert len(brain.o) == 32

            assert np.sum(
                brain.mu > 0
            ) == 16

    # Test that four identical branches
    # remain identical under identical input.

    for name in (
        "NEXUS",
        "PHASE_active",
        "CHIMERA_X_linked"
    ):

        original = Brain(
            W, name, frequency_seed
        )

        original.interval(
            currents[0][None, :]
        )

        branched = Brain(
            W, name, frequency_seed
        )

        branched.restore_branches(
            [original.snapshot()]
        )

        output = branched.interval(

            np.repeat(

                currents[1][None, :],

                4,

                axis=0
            )
        )

        np.testing.assert_allclose(

            output,

            np.repeat(
                output[:1], 4, axis=0
            )
        )

    print(

        "Charge, amplitude, population "

        "and branching validation passed."
    )

    history_controls()


# ==========================================
# 12. ARCHITECTURAL EXPERIMENT
# ==========================================

def finite_mean(values):

    values = np.asarray(
        values, dtype=float
    )

    valid = np.isfinite(values)

    if not valid.any():
        return np.nan

    return float(
        values[valid].mean()
    )


def mean(rows, key):

    return finite_mean([
        row[key] for row in rows
    ])


def experiment():

    for seed in SEEDS:

        print(

            f"\n=== TOPOLOGY SEED {seed} ===",

            flush=True
        )

        W, xy = build_reference(seed)

        for name in SPECS:

            records = []

            for frequency_seed in (
                FREQUENCY_SEEDS
            ):

                for input_seed, stream_seed in (
                    EXPERIENCES
                ):

                    probe = (

                        name in QUIET_CONDITIONS

                        and frequency_seed
                        == FREQUENCY_SEEDS[0]

                        and (
                            input_seed,
                            stream_seed
                        ) == EXPERIENCES[0]
                    )

                    result = evaluate(

                        W,
                        seed,
                        name,
                        input_seed,
                        stream_seed,
                        frequency_seed,
                        probe=probe
                    )

                    ROWS.append(result)
                    records.append(result)

            print(

                f"{name:25s} | "

                f"Memory "
                f"{mean(records, 'primary_memory'):.2%} | "

                f"Long "
                f"{mean(records, 'long_memory'):.2%} | "

                f"XOR "
                f"{mean(records, 'xor_balanced'):.2%} | "

                f"Parity "
                f"{mean(records, 'parity_balanced'):.2%}",

                flush=True
            )

            if seed == SEEDS[0]:

                brain = Brain(

                    W,

                    name,

                    FREQUENCY_SEEDS[0]
                )

                # Save only effective connections.

                effective = np.zeros_like(W)

                effective[
                    np.ix_(brain.l, brain.l)
                ] = W[
                    np.ix_(brain.l, brain.l)
                ]

                if brain.cfg["coupled"]:

                    effective[
                        np.ix_(brain.o, brain.o)
                    ] = W[
                        np.ix_(brain.o, brain.o)
                    ]

                if brain.cfg["cross"]:

                    effective[
                        np.ix_(brain.l, brain.o)
                    ] = W[
                        np.ix_(brain.l, brain.o)
                    ]

                    effective[
                        np.ix_(brain.o, brain.l)
                    ] = W[
                        np.ix_(brain.o, brain.l)
                    ]

                types = np.full(
                    N, "LIF", dtype="U10"
                )

                types[brain.o] = np.where(

                    brain.mu > 0,

                    "active",

                    "damped"
                )

                np.savez_compressed(

                    RESULTS / f"{name}.npz",

                    weights=effective,

                    positions=xy,

                    types=types,

                    lif_ids=brain.l,

                    oscillator_ids=brain.o,

                    mu=brain.mu
                )


# ==========================================
# 13. NUMERICAL CONVERGENCE
# ==========================================

def convergence_test():

    print(
        "\n=== NUMERICAL CONVERGENCE ==="
    )

    seed = SEEDS[0]

    frequency_seed = (
        FREQUENCY_SEEDS[0]
    )

    input_seed, stream_seed = (
        EXPERIENCES[0]
    )

    W, _ = build_reference(seed)

    for name in CONVERGENCE_CONDITIONS:

        baseline = next(

            row for row in ROWS

            if row["seed"] == seed

            and row["architecture"] == name

            and row["frequency_seed"]
            == frequency_seed

            and row["input_seed"]
            == input_seed

            and row["stream_seed"]
            == stream_seed
        )

        CONVERGENCE.append(
            baseline.copy()
        )

        for dt in (0.5, 0.25):

            row = evaluate(

                W,
                seed,
                name,
                input_seed,
                stream_seed,
                frequency_seed,
                dt=dt
            )

            CONVERGENCE.append(row)

            print(

                f"{name:25s} "

                f"dt={dt:.2f} | "

                f"Memory "
                f"{row['primary_memory']:.2%} | "

                f"XOR "
                f"{row['xor_balanced']:.2%} | "

                f"Parity "
                f"{row['parity_balanced']:.2%}",

                flush=True
            )

    write_csv(

        "convergence.csv",

        CONVERGENCE
    )


# ==========================================
# 14. PAIRED ANALYSIS
# ==========================================

METRICS = [

    "primary_memory",

    "long_memory",

    "xor_balanced",

    "xor_worst",

    "parity_balanced",

    "parity_worst"
]


def select(name, seed=None):

    return [

        r for r in ROWS

        if r["architecture"] == name

        and (

            seed is None

            or r["seed"] == seed
        )
    ]


def paired(candidate, control):

    print(
        f"\n{candidate} vs {control}"
    )

    results = {}

    for metric in METRICS:

        differences = []

        for seed in SEEDS:

            a = select(
                candidate, seed
            )

            b = select(
                control, seed
            )

            assert len(a) == len(b) == 4

            assert {

                (

                    r["input_seed"],

                    r["stream_seed"],

                    r["frequency_seed"]
                )

                for r in a

            } == {

                (

                    r["input_seed"],

                    r["stream_seed"],

                    r["frequency_seed"]
                )

                for r in b
            }

            d = (

                mean(a, metric)

                - mean(b, metric)
            )

            differences.append(d)

            PAIRS.append({

                "candidate": candidate,

                "control": control,

                "metric": metric,

                "seed": seed,

                "difference": d
            })

        d = np.asarray(differences)

        results[metric] = d

        print(

            f"  {metric:20s} "

            f"{100 * d.mean():+.2f} pp | "

            f"Positive "
            f"{np.sum(d > 0)}/5"
        )

    return results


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


# ==========================================
# 15. SUMMARY
# ==========================================

def summarize():

    expected = (

        len(SEEDS)

        * len(SPECS)

        * len(EXPERIENCES)

        * len(FREQUENCY_SEEDS)
    )

    assert len(ROWS) == expected

    assert len({

        (

            r["seed"],

            r["architecture"],

            r["input_seed"],

            r["stream_seed"],

            r["frequency_seed"]
        )

        for r in ROWS

    }) == expected

    assert len(QUIET_ROWS) == (

        len(SEEDS)

        * len(QUIET_CONDITIONS)

        * len(QUIET_DELAYS)
    )

    write_csv(
        "evaluations.csv", ROWS
    )

    write_csv(
        "quiet_retention.csv",
        QUIET_ROWS
    )

    summary = []

    excluded = {

        "seed",

        "architecture",

        "frequency_seed",

        "input_seed",

        "stream_seed"
    }

    for name in SPECS:

        rows = select(name)

        item = {

            "architecture": name,

            "evaluations": len(rows)
        }

        for key in rows[0]:

            if key not in excluded:

                item[key] = mean(
                    rows, key
                )

        for key in (

            "silent_lif_fraction",

            "inactive_oscillator_fraction"
        ):

            values = [

                r[key]

                for r in rows

                if np.isfinite(r[key])
            ]

            item[
                f"{key}_worst"
            ] = (

                max(values)

                if values else np.nan
            )

        summary.append(item)

    write_csv(
        "summary.csv", summary
    )

    print(
        "\n=== AGGREGATE RESULTS ==="
    )

    for row in sorted(

        summary,

        key=lambda r: r["primary_memory"],

        reverse=True
    ):

        print(

            f"{row['architecture']:25s} | "

            f"Memory "
            f"{row['primary_memory']:.2%} | "

            f"Long "
            f"{row['long_memory']:.2%} | "

            f"XOR "
            f"{row['xor_balanced']:.2%} | "

            f"Parity "
            f"{row['parity_balanced']:.2%}"
        )

    quiet_summary = []

    for name in QUIET_CONDITIONS:

        for delay in QUIET_DELAYS:

            rows = [

                r for r in QUIET_ROWS

                if r["architecture"] == name

                and r["delay_ms"] == delay
            ]

            item = {

                "architecture": name,

                "delay_ms": delay
            }

            for key in (

                "retuned_accuracy",

                "fixed_accuracy",

                "oscillator_rms",

                "lif_firing_hz"
            ):

                item[key] = mean(
                    rows, key
                )

            quiet_summary.append(item)

    write_csv(

        "quiet_summary.csv",

        quiet_summary
    )

    return summary, quiet_summary


# ==========================================
# 16. RESEARCH DECISION
# ==========================================

def assess(summary):

    print(
        "\n=== MECHANISTIC COMPARISONS ==="
    )

    comparisons = [

        (name, "NEXUS")

        for name in SPECS

        if name != "NEXUS"
    ]

    comparisons.extend([

        (
            "PHASE_damped",
            "LINEAR_coupled"
        ),

        (
            "PHASE_damped_uncoupled",
            "LINEAR_uncoupled"
        ),

        (
            "PHASE_damped",
            "PHASE_damped_uncoupled"
        ),

        (
            "PHASE_active",
            "PHASE_active_uncoupled"
        ),

        (
            "PHASE_damped",
            "PHASE_nonrotating"
        ),

        (
            "CHIMERA_50",
            "CHIMERA_uncoupled"
        ),

        (
            "CHIMERA_50",
            "PHASE_mean"
        ),

        (
            "CHIMERA_50",
            "PHASE_active"
        ),

        (
            "CHIMERA_50",
            "PHASE_damped"
        ),

        (
            "CHIMERA_X_linked",
            "CHIMERA_X_parallel"
        )
    ])

    results = {}

    for candidate, control in comparisons:

        results[(candidate, control)] = (

            paired(candidate, control)
        )

    write_csv(
        "paired.csv", PAIRS
    )

    # Predetermined complementarity screen.
    #
    # These margins are engineering criteria,
    # not statistical noninferiority tests.

    active = results[

        (
            "CHIMERA_50",
            "PHASE_active"
        )
    ]

    damped = results[

        (
            "CHIMERA_50",
            "PHASE_damped"
        )
    ]

    def within_margin(d, margin):

        return bool(

            d.mean() >= -margin

            and np.sum(
                d >= -margin
            ) >= 4
        )

    criteria = {

        "retain_active_primary_memory":

            within_margin(

                active["primary_memory"],

                0.02
            ),

        "retain_active_extended_memory":

            within_margin(

                active["long_memory"],

                0.05
            ),

        "retain_damped_xor":

            within_margin(

                damped["xor_balanced"],

                0.02
            ),

        "retain_damped_parity":

            within_margin(

                damped["parity_balanced"],

                0.02
            )
    }

    # Hybrid must improve over both
    # NEXUS and the disconnected hybrid.

    def useful_hybrid(d):

        meaningful = (

            (
                d["primary_memory"].mean()
                >= 0.02

                and np.sum(
                    d["primary_memory"] > 0
                ) >= 4
            )

            or (

                d["xor_balanced"].mean()
                >= 0.05

                and np.sum(
                    d["xor_balanced"] > 0
                ) >= 4
            )

            or (

                d["parity_balanced"].mean()
                >= 0.05

                and np.sum(
                    d["parity_balanced"] > 0
                ) >= 4
            )
        )

        no_major_loss = all(

            within_margin(
                d[key], 0.02
            )

            for key in (

                "primary_memory",

                "xor_balanced",

                "parity_balanced"
            )
        )

        return bool(
            meaningful and no_major_loss
        )

    hybrid_criteria = {

        "improves_over_nexus":

            useful_hybrid(

                results[
                    (
                        "CHIMERA_X_linked",
                        "NEXUS"
                    )
                ]
            ),

        "improves_over_parallel":

            useful_hybrid(

                results[
                    (
                        "CHIMERA_X_linked",
                        "CHIMERA_X_parallel"
                    )
                ]
            )
    }

    numerical = {}

    for name in CONVERGENCE_CONDITIONS:

        rows = {

            r["dt_ms"]: r

            for r in CONVERGENCE

            if r["architecture"] == name
        }

        # Compare both 1 -> 0.5
        # and 0.5 -> 0.25 ms.

        sensitive = False

        for a, b in (
            (1.0, 0.5),
            (0.5, 0.25)
        ):

            for metric, tolerance in (

                ("primary_memory", 0.02),

                ("long_memory", 0.05),

                ("xor_balanced", 0.05),

                ("parity_balanced", 0.05)
            ):

                if abs(

                    rows[a][metric]

                    - rows[b][metric]

                ) > tolerance:

                    sensitive = True

        numerical[name] = {
            "step_sensitive": sensitive
        }

    decision = {

        "chimera_50_criteria":
            criteria,

        "chimera_50_passed":
            all(criteria.values()),

        "chimera_x_criteria":
            hybrid_criteria,

        "chimera_x_passed":
            all(hybrid_criteria.values()),

        "numerical_screen":
            numerical
    }

    with open(

        RESULTS / "decision.json",

        "w"
    ) as f:

        json.dump(
            decision, f, indent=4
        )

    print(
        "\n=== COMPLEMENTARITY SCREEN ==="
    )

    print(
        json.dumps(
            decision, indent=4
        )
    )

    # Descriptive Pareto frontier.
    # Not proof of statistical superiority.

    objectives = [

        "primary_memory",

        "long_memory",

        "xor_balanced",

        "parity_balanced"
    ]

    frontier = []

    for row in summary:

        a = np.array([
            row[k] for k in objectives
        ])

        dominated = False

        for other in summary:

            b = np.array([
                other[k] for k in objectives
            ])

            if (

                np.all(b >= a)

                and np.any(b > a)
            ):

                dominated = True
                break

        if not dominated:

            frontier.append(
                row["architecture"]
            )

    with open(

        RESULTS / "pareto.json",

        "w"
    ) as f:

        json.dump(
            frontier, f, indent=4
        )

    print(
        "\nDescriptive frontier:",
        frontier
    )


# ==========================================
# 17. SCIENTIFIC VISUALIZATIONS
# ==========================================

def plots(summary, quiet_summary):

    lookup = {

        r["architecture"]: r

        for r in summary
    }

    # A. Uniform growth-parameter sweep.

    uniform = [

        ("PHASE_damped", -0.025),

        ("PHASE_weak_damped", -0.0125),

        ("PHASE_near_zero", -0.004),

        ("PHASE_zero", 0.0),

        ("PHASE_weak_active", 0.004),

        ("PHASE_active", 0.008)
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    for ax, keys in zip(

        axes,

        [

            (
                "primary_memory",
                "long_memory"
            ),

            (
                "xor_balanced",
                "parity_balanced"
            )
        ]
    ):

        for key in keys:

            ax.plot(

                [mu for _, mu in uniform],

                [
                    100 * lookup[n][key]
                    for n, _ in uniform
                ],

                marker="o",

                label=key
            )

        ax.axvline(
            0,
            linestyle="--",
            color="gray"
        )

        ax.set_xlabel("Growth parameter mu")
        ax.set_ylabel("Accuracy (%)")
        ax.legend()

    fig.tight_layout()

    fig.savefig(

        RESULTS / "dynamical_transition.png",

        dpi=200
    )

    plt.close(fig)

    # B. Mixed oscillator populations.

    names = [

        "PHASE_damped",

        "CHIMERA_25",

        "CHIMERA_50",

        "CHIMERA_75",

        "PHASE_active"
    ]

    plt.figure(figsize=(9, 6))

    for key in (

        "primary_memory",

        "long_memory",

        "xor_balanced",

        "parity_balanced"
    ):

        plt.plot(

            [0, 25, 50, 75, 100],

            [
                100 * lookup[n][key]
                for n in names
            ],

            marker="o",

            label=key
        )

    plt.xlabel(
        "Active oscillator population (%)"
    )

    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(

        RESULTS / "chimera_mixture.png",

        dpi=200
    )

    plt.close()

    # C. Main memory comparison.

    names = [

        "NEXUS",

        "PHASE_damped",

        "PHASE_active",

        "PHASE_active_uncoupled",

        "LINEAR_uncoupled",

        "CHIMERA_50",

        "CHIMERA_X_parallel",

        "CHIMERA_X_linked"
    ]

    plt.figure(figsize=(11, 7))

    delays = [

        lag * STIMULUS_MS

        for lag in LAGS
    ]

    for name in names:

        plt.plot(

            delays,

            [

                100 * lookup[name][
                    f"accuracy_{d}ms"
                ]

                for d in delays
            ],

            marker="o",

            label=name
        )

    plt.axhline(
        25,
        color="gray",
        linestyle="--"
    )

    plt.xscale(
        "symlog", linthresh=20
    )

    plt.xticks(delays, delays)
    plt.xlabel("Stimulus delay (ms)")
    plt.ylabel("Decoding accuracy (%)")
    plt.ylim(0, 105)
    plt.legend(fontsize=9)
    plt.tight_layout()

    plt.savefig(

        RESULTS / "memory_curves.png",

        dpi=180
    )

    plt.close()

    # D. Quiet retention of specific cues.

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6)
    )

    for ax, metric in zip(

        axes,

        [
            "retuned_accuracy",
            "fixed_accuracy"
        ]
    ):

        for name in QUIET_CONDITIONS:

            rows = [

                r for r in quiet_summary

                if r["architecture"] == name
            ]

            ax.plot(

                [r["delay_ms"] for r in rows],

                [
                    100 * r[metric]
                    for r in rows
                ],

                marker="o",

                label=name
            )

        ax.axhline(
            25,
            color="gray",
            linestyle="--"
        )

        ax.set_xlabel(
            "Time without input (ms)"
        )

        ax.set_ylabel(
            "Final-cue decoding (%)"
        )

        ax.set_title(metric)

        ax.set_ylim(0, 105)

        ax.legend(fontsize=7)

    fig.tight_layout()

    fig.savefig(

        RESULTS / "quiet_cue_retention.png",

        dpi=200
    )

    plt.close(fig)

    # E. Actual CHIMERA architectures.

    names = [

        "PHASE_active",

        "CHIMERA_25",

        "CHIMERA_50",

        "CHIMERA_75",

        "CHIMERA_X_parallel",

        "CHIMERA_X_linked"
    ]

    colors = {

        "active": "#8b5cf6",

        "damped": "#0d9488",

        "LIF": "#d97706"
    }

    fig, axes = plt.subplots(

        2, 3, figsize=(14, 9)
    )

    for ax, name in zip(
        axes.flat, names
    ):

        with np.load(

            RESULTS / f"{name}.npz",

            allow_pickle=False
        ) as data:

            W = data["weights"]

            xy = data["positions"]

            types = data["types"]

        target, source = np.nonzero(W)

        for t, s in zip(target, source):

            ax.plot(

                [xy[s, 0], xy[t, 0]],

                [xy[s, 1], xy[t, 1]],

                color=colors[types[s]],

                alpha=0.14,

                linewidth=0.7
            )

        for kind, color in colors.items():

            mask = types == kind

            ax.scatter(

                xy[mask, 0],

                xy[mask, 1],

                s=24,

                color=color,

                label=kind,

                zorder=3
            )

        ax.set_title(name)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.legend(fontsize=7)

    fig.tight_layout()

    fig.savefig(

        RESULTS / "chimera_architectures.png",

        dpi=220
    )

    plt.close(fig)

    # F. Actual cue-dependent oscillations.
    # Same preceding context, four final cues.

    names = [

        "PHASE_damped",

        "PHASE_active",

        "CHIMERA_50",

        "CHIMERA_X_linked"
    ]

    fig, axes = plt.subplots(

        len(names), 4,

        figsize=(15, 10)
    )

    for i, name in enumerate(names):

        with np.load(

            RESULTS / f"quiet_{name}.npz",

            allow_pickle=False
        ) as data:

            trace = data["trace"]

            times = data["times_ms"]

        for cue in range(4):

            ax = axes[i, cue]

            for unit in range(

                min(
                    6,
                    trace.shape[-1]
                )
            ):

                ax.plot(

                    times,

                    trace[
                        :, cue, unit
                    ].real,

                    linewidth=0.8
                )

            ax.set_title(
                f"Cue {cue}"
            )

            if cue == 0:

                ax.set_ylabel(name)

            ax.set_xlabel(
                "Time (ms)"
            )

    fig.tight_layout()

    fig.savefig(

        RESULTS / "internal_dynamics.png",

        dpi=180
    )

    plt.close(fig)

    # G. Complete computational trade-offs.

    keys = [

        "primary_memory",

        "long_memory",

        "xor_balanced",

        "xor_worst",

        "parity_balanced",

        "parity_worst"
    ]

    matrix = np.array([

        [
            100 * r[k]
            for k in keys
        ]

        for r in summary
    ])

    fig, ax = plt.subplots(
        figsize=(12, 12)
    )

    image = ax.imshow(

        matrix,

        cmap="viridis",

        vmin=0,

        vmax=100,

        aspect="auto"
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(

                j, i,

                f"{matrix[i, j]:.1f}",

                ha="center",

                va="center",

                color=(

                    "white"

                    if matrix[i, j] < 65

                    else "black"
                )
            )

    ax.set_xticks(

        range(len(keys)),

        keys,

        rotation=30,

        ha="right"
    )

    ax.set_yticks(

        range(len(summary)),

        [
            r["architecture"]
            for r in summary
        ]
    )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(

        RESULTS / "performance_heatmap.png",

        dpi=200
    )

    plt.close(fig)


# ==========================================
# 18. REPRODUCIBILITY
# ==========================================

def save_config():

    config = {

        "experiment": "COMPLEXUS-0002",

        "seeds": SEEDS,

        "experiences": EXPERIENCES,

        "frequency_seeds": FREQUENCY_SEEDS,

        "conditions": SPECS,

        "units": N,

        "accessible_features": 2 * N,

        "initial_connections": 512,

        "dt_ms": DT,

        "stimulus_ms": STIMULUS_MS,

        "lags": LAGS,

        "primary_lags": PRIMARY_LAGS,

        "washout": WASHOUT,

        "ridge": RIDGE,

        "quiet_conditions": QUIET_CONDITIONS,

        "quiet_delays_ms": QUIET_DELAYS,

        "train_contexts": TRAIN_CONTEXTS,

        "test_contexts": TEST_CONTEXTS,

        "oscillator_beta": BETA,

        "oscillator_coupling": COUPLING,

        "oscillator_to_lif": OSC_TO_LIF,

        "lif_to_oscillator": LIF_TO_OSC,

        "spike_trace_tau_ms":
            SPIKE_TRACE_TAU,

        "recurrent_plasticity": False
    }

    with open(

        Path(__file__).parent
        / "config.json",

        "w"
    ) as f:

        json.dump(
            config, f, indent=4
        )


# ==========================================
# 19. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print(
        "\n=== COMPLEXUS-0002 VALIDATION ==="
    )

    self_test()

    save_config()

    experiment()

    convergence_test()

    summary, quiet_summary = (
        summarize()
    )

    assess(summary)

    plots(
        summary,
        quiet_summary
    )

    print(

        "\nMain neural evaluations:",

        len(ROWS)
    )

    print(

        "Quiet cue-retention records:",

        len(QUIET_ROWS)
    )

    print(

        "Additional integration-step evaluations:",

        len(CONVERGENCE)
        - len(CONVERGENCE_CONDITIONS)
    )

    print(

        "Elapsed seconds:",

        time.perf_counter() - start
    )

    print(
        "COMPLEXUS-0002 completed."
    )


if __name__ == "__main__":

    main()
