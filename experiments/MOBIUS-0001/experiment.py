
import os

# Prevent excessive BLAS threading on a laptop CPU.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np


# ============================================================
# MOBIUS-0001
# PROJECT GENESIS
# Complex non-orientable reservoir cognition screening
# ============================================================

N_U = 12
N_V = 4
N = N_U * N_V

# 48 complex states = 96 real scalar states.
D = 2 * N

LEAK = 0.65
GAIN = 0.98
RIDGE = 0.03

DELAYS = (1, 4, 8, 16, 32)

ARCHITECTURES = (
    "RANDOM",
    "CYLINDER-C",
    "MOBIUS-R",
    "MOBIUS-C",
    "MOBIUS-X",
)

EPS = 1e-12


# ============================================================
# 1. GEOMETRIC SUBSTRATE
# ============================================================

def geometry(mobius=True):
    """
    Embed a negative-half-twist Mobius surface
    into C^3 using an injective complex lift.

    Real parts retain the original spatial geometry.
    Imaginary parts introduce a nontrivial complex
    coordinate field.
    """

    u = np.arange(N_U) * 2 * np.pi / N_U
    v = np.linspace(-0.45, 0.45, N_V)

    U, V = np.meshgrid(u, v, indexing="ij")

    R = 1.5

    if mobius:
        X = (R + V * np.cos(U / 2)) * np.cos(U)
        Y = (R + V * np.cos(U / 2)) * np.sin(U)
        Z = -V * np.sin(U / 2)
    else:
        X = R * np.cos(U)
        Y = R * np.sin(U)
        Z = V

    P = np.stack([X, Y, Z], axis=-1).reshape(N, 3)

    x, y, z = P.T

    imaginary = np.stack([
        0.35 * y + 0.15 * x * z,
        0.35 * z + 0.15 * x * y,
        0.35 * x + 0.15 * y * z,
    ], axis=-1)

    C = P + 1j * imaginary

    return P, C


def geometric_weights(mobius, conjugation):
    """
    Local geometric coupling.

    Distance controls amplitude.
    Hermitian inner products control phase.
    Negative twist reverses transverse coordinates
    at the recurrent seam.
    """

    _, C = geometry(mobius)

    W = np.zeros((N, N), dtype=np.complex128)
    V = np.zeros_like(W)

    def index(i, j):
        return i * N_V + j

    for i in range(N_U):
        for j in range(N_V):

            a = index(i, j)

            # Local persistence.
            W[a, a] = 0.35

            neighbours = []

            # Directional temporal transport.
            for di, strength in [(-1, 1.0), (1, 0.30)]:

                ni = i + di
                nj = j
                seam = False

                if ni < 0 or ni >= N_U:
                    ni %= N_U

                    if mobius:
                        nj = N_V - 1 - j
                        seam = True

                neighbours.append(
                    (ni, nj, strength, seam)
                )

            # Transverse information exchange.
            for dj in (-1, 1):
                nj = j + dj

                if 0 <= nj < N_V:
                    neighbours.append(
                        (i, nj, 0.35, False)
                    )

            for ni, nj, strength, seam in neighbours:

                b = index(ni, nj)

                distance = np.linalg.norm(C[a] - C[b])

                amplitude = strength * np.exp(
                    -(distance ** 2) / 1.5
                )

                inner = np.vdot(C[a], C[b])

                phase = np.angle(inner)

                weight = amplitude * np.exp(1j * phase)

                if seam and conjugation:
                    V[a, b] += weight
                else:
                    W[a, b] += weight

    return W, V


# ============================================================
# 2. RECURRENT COGNITIVE SUBSTRATE
# ============================================================

class Reservoir:

    def __init__(self, architecture, seed):

        self.name = architecture
        rng = np.random.default_rng(seed)

        self.complex = architecture in (
            "CYLINDER-C",
            "MOBIUS-C",
            "MOBIUS-X",
        )

        # Same real input coefficient budget.
        B = rng.normal(0, 0.55, size=(D, 5))

        if architecture == "RANDOM":

            W = rng.normal(size=(D, D))
            mask = rng.random((D, D)) < (5 / D)
            W *= mask

            self.W = W
            self.V = np.zeros_like(W)
            self.B = B

        else:

            W, V = geometric_weights(
                mobius=architecture != "CYLINDER-C",
                conjugation=architecture == "MOBIUS-X",
            )

            if self.complex:

                self.W = W
                self.V = V
                self.B = B[:N] + 1j * B[N:]

            else:

                # Two real channels with the same
                # underlying Mobius lattice.
                A = W.real

                self.W = np.block([
                    [A, np.zeros_like(A)],
                    [np.zeros_like(A), A],
                ])

                self.V = np.zeros_like(self.W)
                self.B = B

        # Bound absolute recurrent row sums.
        # This also accounts for conjugate coupling.
        row_sum = (
            np.abs(self.W).sum(axis=1)
            + np.abs(self.V).sum(axis=1)
        )

        scale = GAIN / max(row_sum.max(), EPS)

        self.W *= scale
        self.V *= scale

    def initial_state(self):

        if self.complex:
            return np.zeros(N, dtype=np.complex128)

        return np.zeros(D, dtype=np.float64)

    def advance(self, h, observation, action):

        # Map binary inputs into [-1, 1].
        x = np.concatenate([
            2.0 * np.asarray(observation) - 1.0,
            [2.0 * action - 1.0, 1.0],
        ])

        q = (
            self.W @ h
            + self.V @ np.conjugate(h)
            + self.B @ x
        )

        if self.complex:

            # Radial nonlinearity:
            # bound amplitude while preserving phase.
            amplitude = np.abs(q)

            activated = (
                np.tanh(amplitude)
                * q / np.maximum(amplitude, EPS)
            )

        else:
            activated = np.tanh(q)

        return (1.0 - LEAK) * h + LEAK * activated

    def features(self, h):

        if self.complex:
            state = np.concatenate([h.real, h.imag])
        else:
            state = h

        return np.concatenate([[1.0], state])


# ============================================================
# 3. NONLINEAR ENVIRONMENT
# ============================================================

def make_episode(seed, length):

    rng = np.random.default_rng(seed)

    x = np.zeros((length + 1, 3), dtype=np.int8)

    x[:3] = rng.integers(0, 2, size=(3, 3))

    actions = rng.integers(0, 2, size=length)

    for t in range(2, length):

        x[t + 1, 0] = (
            x[t, 1] ^ x[t - 2, 0]
        )

        x[t + 1, 1] = (
            x[t, 2] ^ x[t - 1, 1]
        )

        x[t + 1, 2] = (
            x[t, 0]
            ^ x[t - 2, 1]
            ^ actions[t]
        )

    return x, actions


def make_episodes(base_seed, count, length):

    return [
        make_episode(base_seed + i, length)
        for i in range(count)
    ]


# ============================================================
# 4. TRAINABLE READOUTS
# ============================================================

def fit_readout(X, Y, ridge=RIDGE):

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    regularizer = ridge * np.eye(X.shape[1])

    # Do not penalize the bias.
    regularizer[0, 0] = 0.0

    return np.linalg.solve(
        X.T @ X + regularizer,
        X.T @ Y,
    )


def binary(prediction):
    return (np.asarray(prediction) >= 0.5).astype(np.int8)


def accuracy(prediction, target):
    return 100.0 * np.mean(binary(prediction) == target)


def collect(model, episodes):

    data = {
        "world_X": [],
        "world_Y": [],
        "memory_X": [],
        "memory_Y": [],
        "logic_X": [],
        "logic_Y": [],
        "policy_X": [],
        "policy_Y": [],
    }

    for observations, actions in episodes:

        h = model.initial_state()

        for t, action in enumerate(actions):

            obs = observations[t]

            # Counterfactual state: what if action = 0?
            h_zero = model.advance(h, obs, 0)

            # Actual environmental transition.
            h_actual = model.advance(h, obs, action)

            if t >= max(DELAYS):

                f = model.features(h_actual)
                f_zero = model.features(h_zero)

                data["world_X"].append(f)
                data["world_Y"].append(observations[t + 1])

                data["memory_X"].append(f)

                data["memory_Y"].append([
                    observations[t - delay, 0]
                    for delay in DELAYS
                ])

                # Temporal XOR reasoning.
                logic = (
                    observations[t, 0]
                    ^ observations[t - 4, 1]
                )

                data["logic_X"].append(f)
                data["logic_Y"].append(logic)

                # Correct action prevents next hazard.
                safe_action = (
                    observations[t, 0]
                    ^ observations[t - 2, 1]
                )

                data["policy_X"].append(f_zero)
                data["policy_Y"].append(safe_action)

            h = h_actual

    return {
        key: np.asarray(value)
        for key, value in data.items()
    }


# ============================================================
# 5. AUTONOMOUS IMAGINATION
# ============================================================

def test_imagination(model, world, episodes):

    scores = {1: [], 4: [], 8: [], 16: []}

    for observations, actions in episodes:

        h = model.initial_state()

        for t in range(len(actions)):

            if (
                t >= 32
                and t % 16 == 0
                and t + 16 <= len(actions)
            ):

                dream_h = h.copy()
                dream_obs = observations[t].copy()

                for k in range(1, 17):

                    action = actions[t + k - 1]

                    dream_h = model.advance(
                        dream_h, dream_obs, action
                    )

                    predicted = (
                        model.features(dream_h) @ world
                    )

                    dream_obs = binary(predicted)

                    if k in scores:
                        scores[k].append(
                            np.mean(
                                dream_obs == observations[t + k]
                            )
                        )

            h = model.advance(
                h, observations[t], actions[t]
            )

    return {
        f"imagination_{k}": 100.0 * np.mean(v)
        for k, v in scores.items()
    }


# ============================================================
# 6. DREAM-BASED POLICY LEARNING
# ============================================================

def dream_training(model, world, episodes, seed):

    rng = np.random.default_rng(seed)

    dream_X = []
    dream_Y = []

    # The dream begins from genuine training history.
    # No held-out observations or labels are used.
    for observations, actions in episodes:

        h = model.initial_state()

        for t in range(48):
            h = model.advance(
                h, observations[t], actions[t]
            )

        start_h = h.copy()
        start_obs = observations[48].copy()

        for _ in range(4):

            h = start_h.copy()
            obs = start_obs.copy()

            for _ in range(16):

                h0 = model.advance(h, obs, 0)
                h1 = model.advance(h, obs, 1)

                f0 = model.features(h0)
                f1 = model.features(h1)

                prediction_0 = f0 @ world
                prediction_1 = f1 @ world

                # Choose the action that the internal
                # world model considers less dangerous.
                imagined_action = int(
                    prediction_1[2] < prediction_0[2]
                )

                confidence = abs(
                    prediction_0[2] - prediction_1[2]
                )

                if confidence >= 0.15:
                    dream_X.append(f0)
                    dream_Y.append(imagined_action)

                # Continue with an exploratory action.
                action = rng.integers(0, 2)

                if action == 0:
                    h = h0
                    obs = binary(prediction_0)
                else:
                    h = h1
                    obs = binary(prediction_1)

    return np.asarray(dream_X), np.asarray(dream_Y)


# ============================================================
# 7. CLOSED-LOOP SURVIVAL
# ============================================================

def survival(model, policy, episodes, random_seed=None):

    rng = np.random.default_rng(random_seed)

    safe_count = 0
    total = 0
    longest_streaks = []

    for observations, actions in episodes:

        h = model.initial_state()

        for t in range(32):
            h = model.advance(
                h, observations[t], actions[t]
            )

        # Independent closed-loop world.
        history = [
            row.copy()
            for row in observations[:33]
        ]

        streak = 0
        longest = 0

        for _ in range(96):

            current = history[-1]

            h0 = model.advance(h, current, 0)

            if policy is None:
                action = int(rng.integers(0, 2))
            else:
                action = int(binary(
                    model.features(h0) @ policy
                ))

            next_obs = np.array([
                current[1] ^ history[-3][0],
                current[2] ^ history[-2][1],
                current[0] ^ history[-3][1] ^ action,
            ], dtype=np.int8)

            safe = int(next_obs[2] == 0)

            safe_count += safe
            total += 1

            streak = streak + 1 if safe else 0
            longest = max(streak, longest)

            h = model.advance(h, current, action)

            history.append(next_obs)

        longest_streaks.append(longest)

    return (
        100.0 * safe_count / total,
        float(np.mean(longest_streaks)),
    )


# ============================================================
# 8. PERTURBATION RECOVERY
# ============================================================

def robustness(model, world, episodes, seed):

    rng = np.random.default_rng(seed)

    errors = {1: [], 4: [], 8: [], 16: []}
    prediction_scores = []

    for observations, actions in episodes:

        clean = model.initial_state()

        for t in range(48):
            clean = model.advance(
                clean, observations[t], actions[t]
            )

        if model.complex:
            noise = (
                rng.normal(size=N)
                + 1j * rng.normal(size=N)
            )
        else:
            noise = rng.normal(size=D)

        # Equal perturbation norm relative to state size.
        noise = noise / max(np.linalg.norm(noise), EPS)

        corrupted = clean + noise * max(
            np.linalg.norm(clean), 1.0
        )

        for k in range(1, 17):

            t = 48 + k - 1

            clean = model.advance(
                clean, observations[t], actions[t]
            )

            corrupted = model.advance(
                corrupted, observations[t], actions[t]
            )

            if k in errors:

                relative = (
                    np.linalg.norm(clean - corrupted)
                    / max(np.linalg.norm(clean), EPS)
                )

                errors[k].append(relative)

            pred = model.features(corrupted) @ world

            prediction_scores.append(
                np.mean(
                    binary(pred) == observations[t + 1]
                )
            )

    result = {
        f"perturbation_error_{k}": float(np.mean(v))
        for k, v in errors.items()
    }

    result["perturbed_prediction"] = (
        100.0 * np.mean(prediction_scores)
    )

    return result


# ============================================================
# 9. COMPLETE EXPERIMENT
# ============================================================

def run_architecture(name, seed, train, test):

    start = time.perf_counter()

    model = Reservoir(name, seed)

    training = collect(model, train)

    world = fit_readout(
        training["world_X"],
        training["world_Y"],
    )

    memory = fit_readout(
        training["memory_X"],
        training["memory_Y"],
    )

    logic = fit_readout(
        training["logic_X"],
        training["logic_Y"],
    )

    policy = fit_readout(
        training["policy_X"],
        training["policy_Y"],
    )

    # Scarce-data policy: only 64 real labels.
    rng = np.random.default_rng(seed + 600)

    indices = rng.choice(
        len(training["policy_X"]),
        size=64,
        replace=False,
    )

    few_X = training["policy_X"][indices]
    few_Y = training["policy_Y"][indices]

    few_policy = fit_readout(few_X, few_Y)

    dream_X, dream_Y = dream_training(
        model, world, train, seed + 800
    )

    if len(dream_X) > 0:

        # Downweight uncertain synthetic supervision.
        weight = np.sqrt(0.25)

        dream_policy = fit_readout(
            np.concatenate([few_X, weight * dream_X]),
            np.concatenate([few_Y, weight * dream_Y]),
        )

    else:
        dream_policy = few_policy.copy()

    training_seconds = time.perf_counter() - start

    inference_start = time.perf_counter()

    testing = collect(model, test)

    inference_seconds = (
        time.perf_counter() - inference_start
    )

    memory_prediction = (
        testing["memory_X"] @ memory
    )

    result = {
        "architecture": name,
        "seed": seed,
        "real_state_budget": D,
        "training_seconds": training_seconds,
        "test_collection_seconds": inference_seconds,
        "prediction": accuracy(
            testing["world_X"] @ world,
            testing["world_Y"],
        ),
        "memory_mean": accuracy(
            memory_prediction,
            testing["memory_Y"],
        ),
        "cognition_xor": accuracy(
            testing["logic_X"] @ logic,
            testing["logic_Y"],
        ),
        "policy_accuracy": accuracy(
            testing["policy_X"] @ policy,
            testing["policy_Y"],
        ),
        "few_shot_policy": accuracy(
            testing["policy_X"] @ few_policy,
            testing["policy_Y"],
        ),
        "dream_policy": accuracy(
            testing["policy_X"] @ dream_policy,
            testing["policy_Y"],
        ),
        "dream_samples": len(dream_X),
    }

    for k, delay in enumerate(DELAYS):

        result[f"memory_{delay}"] = accuracy(
            memory_prediction[:, k],
            testing["memory_Y"][:, k],
        )

    result["dream_gain"] = (
        result["dream_policy"]
        - result["few_shot_policy"]
    )

    result.update(
        test_imagination(model, world, test)
    )

    survival_rate, longest = survival(
        model, policy, test
    )

    few_survival, _ = survival(
        model, few_policy, test
    )

    dream_survival, _ = survival(
        model, dream_policy, test
    )

    random_survival, _ = survival(
        model, None, test, random_seed=seed
    )

    result.update({
        "survival": survival_rate,
        "longest_safe_streak": longest,
        "few_shot_survival": few_survival,
        "dream_survival": dream_survival,
        "random_survival": random_survival,
    })

    result.update(
        robustness(
            model, world, test, seed + 1000
        )
    )

    # Ensure the result contains no NaN or infinity.
    for key, value in result.items():
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                raise RuntimeError(
                    f"Non-finite metric: {name}, {key}"
                )

    return result


# ============================================================
# 10. RESULTS AND COMPARISON
# ============================================================

def write_csv(path, rows):

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize(results):

    summary = []

    for name in ARCHITECTURES:

        rows = [
            r for r in results
            if r["architecture"] == name
        ]

        row = {"architecture": name}

        for key in rows[0]:

            if key in ("architecture", "seed"):
                continue

            values = [float(r[key]) for r in rows]

            row[key] = float(np.mean(values))
            row[key + "_std"] = float(np.std(values))

        summary.append(row)

    return summary


def paired_comparisons(results):

    comparisons = []

    metrics = [
        "memory_mean",
        "prediction",
        "cognition_xor",
        "imagination_16",
        "dream_gain",
        "survival",
        "dream_survival",
        "perturbed_prediction",
        "perturbation_error_16",
        "training_seconds",
    ]

    candidate = {
        r["seed"]: r for r in results
        if r["architecture"] == "MOBIUS-X"
    }

    for name in ARCHITECTURES:

        if name == "MOBIUS-X":
            continue

        control = {
            r["seed"]: r for r in results
            if r["architecture"] == name
        }

        for metric in metrics:

            deltas = np.asarray([
                candidate[seed][metric]
                - control[seed][metric]
                for seed in sorted(candidate)
            ])

            comparisons.append({
                "candidate": "MOBIUS-X",
                "control": name,
                "metric": metric,
                "mean_delta": float(deltas.mean()),
                "std_delta": float(deltas.std()),
                "seeds": len(deltas),
                "lower_is_better": metric in (
                    "training_seconds",
                    "perturbation_error_16",
                ),
            })

    return comparisons


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--train", type=int, default=40)
    parser.add_argument("--test", type=int, default=16)
    parser.add_argument("--length", type=int, default=112)

    args = parser.parse_args()

    if (
        args.seeds < 1
        or args.train < 2
        or args.test < 1
        or args.length < 80
    ):
        parser.error(
            "Need seeds >= 1, train >= 2, "
            "test >= 1 and length >= 80"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = (
        Path("results")
        / "MOBIUS-0001"
        / timestamp
    )

    output.mkdir(parents=True, exist_ok=False)

    results = []

    print("\nPROJECT GENESIS — MOBIUS-0001")
    print("=" * 65)
    print(f"Complex neurons: {N}")
    print(f"Real scalar state budget: {D}")
    print(f"Seeds: {args.seeds}")
    print(f"Train episodes: {args.train}")
    print(f"Test episodes: {args.test}")
    print("=" * 65)

    for seed in range(args.seeds):

        train = make_episodes(
            100000 * seed + 1000,
            args.train,
            args.length,
        )

        test = make_episodes(
            100000 * seed + 50000,
            args.test,
            args.length,
        )

        for architecture in ARCHITECTURES:

            result = run_architecture(
                architecture, seed, train, test
            )

            results.append(result)

            print(
                f"{architecture:12s} "
                f"seed={seed} | "
                f"MEM={result['memory_mean']:6.2f}% | "
                f"PRED={result['prediction']:6.2f}% | "
                f"COG={result['cognition_xor']:6.2f}% | "
                f"DREAM={result['dream_gain']:+6.2f} | "
                f"SURV={result['survival']:6.2f}%"
            )

    summary = summarize(results)
    comparisons = paired_comparisons(results)

    write_csv(output / "metrics.csv", results)
    write_csv(output / "summary.csv", summary)
    write_csv(
        output / "paired_comparisons.csv",
        comparisons,
    )

    P, C = geometry(True)

    np.savez_compressed(
        output / "geometry.npz",
        real_coordinates=P,
        complex_coordinates=C,
    )

    with open(output / "config.json", "w") as f:

        json.dump({
            "experiment": "MOBIUS-0001",
            "architecture": "MOBIUS-X",
            "arguments": vars(args),
            "real_state_budget": D,
            "complex_nodes": N,
            "complex_embedding": "C^3",
            "half_twist": -180,
            "gain": GAIN,
            "leak": LEAK,
            "ridge": RIDGE,
            "comparison_scope": (
                "Standalone matched-state screening; "
                "not directly comparable with historical "
                "AEON/TRINITY-S benchmark scores."
            ),
        }, f, indent=2)

    print("\n" + "=" * 65)
    print("AGGREGATE RESULTS")
    print("=" * 65)

    for row in summary:

        print(
            f"{row['architecture']:12s} | "
            f"MEM {row['memory_mean']:6.2f} | "
            f"PRED {row['prediction']:6.2f} | "
            f"COG {row['cognition_xor']:6.2f} | "
            f"IMAG16 {row['imagination_16']:6.2f} | "
            f"DREAM {row['dream_gain']:+6.2f} | "
            f"SURV {row['survival']:6.2f}"
        )

    print("\nSaved results to:", output)


if __name__ == "__main__":
    main()
