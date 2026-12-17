
from pathlib import Path
import argparse
import importlib.util
import json
import sys
import time

import numpy as np


# ==========================================
# 1. EXISTING GENESIS COMPONENTS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.environment.eden_life import EdenLife

spec = importlib.util.spec_from_file_location(
    "synapse",
    ROOT / "experiments"
    / "PREDICTION-0003B"
    / "experiment.py"
)

synapse = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = synapse
spec.loader.exec_module(synapse)

p3 = synapse.p3
p2 = synapse.p2
p1 = synapse.p1
ch = synapse.ch

N = 64
ACTIONS = 4
SENSORS = 9

MAX_ENERGY = 100.0
FOOD_ENERGY = 12.0

GAMMA = 0.95
VALUE_ALPHA = 0.15

PREDICTION_BETA = 0.30
RLS_FORGETTING = 0.995

TRAIN_EPSILON = 0.20
TEST_EPSILON = 0.05

MODELS = [
    "RANDOM",
    "DIRECT_SARSA",
    "TRINITY_VALUE",
    "TRINITY_PREDICT",
    "TRINITY_FULL"
]

PRESETS = {
    "pilot": {
        "seeds": [180],
        "train_lives": 3,
        "test_lives": 2,
        "max_age": 180,
        "seconds": 20
    },

    "standard": {
        "seeds": list(range(182, 187)),
        "train_lives": 4,
        "test_lives": 3,
        "max_age": 240,
        "seconds": 120
    },

    "extended": {
        "seeds": list(range(182, 189)),
        "train_lives": 6,
        "test_lives": 4,
        "max_age": 300,
        "seconds": 240
    }
}


# ==========================================
# 2. ENVIRONMENT INTERFACE
# ==========================================

def make_environment(seed, max_age):

    return EdenLife(
        seed=seed,
        max_age=max_age
    )


def observation(env):

    x = np.asarray(
        env.observe(),
        dtype=float
    ).reshape(-1)

    if x.shape != (SENSORS,):

        raise RuntimeError(
            f"Expected {SENSORS} EDEN sensors, "
            f"received shape {x.shape}"
        )

    if not np.all(
        (x == 0) | (x == 1)
    ):

        raise RuntimeError(
            "EDEN observations must be binary."
        )

    return x


def terminal(env, max_age):

    return (
        env.energy <= 0
        or env.age >= max_age
    )


def body_features(obs, energy, previous_action):

    action = np.zeros(ACTIONS)

    if previous_action is not None:
        action[previous_action] = 1.0

    return np.concatenate((
        2.0 * obs - 1.0,

        np.array([
            2.0 * np.clip(
                energy / MAX_ENERGY,
                0.0, 1.0
            ) - 1.0
        ]),

        action
    ))


# ==========================================
# 3. SENSORY REPRESENTATION
# ==========================================

class SensoryCode:

    def __init__(self, seed):

        rng = np.random.default_rng(
            seed + 10000
        )

        # Each environmental sensor is
        # represented by several neural inputs.
        #
        # No food direction or future state
        # is supplied by this mapping.

        self.indices = np.resize(
            np.arange(SENSORS),
            N
        )

        rng.shuffle(self.indices)

        self.signs = rng.choice(
            [-1.0, 1.0],
            size=N
        )

    def encode(self, obs):

        return (
            2.0 * obs[self.indices] - 1.0
        ) * self.signs


# ==========================================
# 4. NEURAL BACKBONES
# ==========================================

class NeuralBackbone:

    def __init__(self, W, seed):

        self.chronos = ch.ControlledNetwork(
            W, "ROT-M128", seed
        )

        self.equinox = ch.NativeNetwork(
            W, "EQUINOX-S63", seed
        )

        self.rate = ch.NativeNetwork(
            W, "RATE-S63", seed
        )

    def observe(self, pattern):

        C = self.chronos.observe(
            pattern
        )["state"]

        E = self.equinox.observe(
            pattern
        )["raw"]

        R = self.rate.observe(
            pattern
        )["raw"]

        assert C.shape == (128,)
        assert E.shape == (128,)
        assert R.shape == (64,)

        return C, E, R


# ==========================================
# 5. COMPACT QUADRATIC REPRESENTATION
# ==========================================

class NeuralFeatureMap:

    def __init__(self, C, E, seed):

        self.pca_c = synapse.PCA(C, 8)
        self.pca_e = synapse.PCA(E, 8)

        X = self.expand(C, E)

        self.mean = X.mean(axis=0)

        std = X.std(axis=0)

        self.std = np.where(
            std > 1e-6, std, 1.0
        )

        rng = np.random.default_rng(
            seed + 20000
        )

        # 152 expanded features -> 48.
        #
        # Fixed projection, shared across
        # all TRINITY controllers.

        A = rng.normal(
            size=(X.shape[1], 48)
        )

        self.projection, _ = np.linalg.qr(
            A, mode="reduced"
        )

        # Compact representation of
        # RATE's sensory or retrieved code.

        A = rng.normal(size=(64, 16))

        self.rate_projection, _ = (
            np.linalg.qr(
                A, mode="reduced"
            )
        )

    def expand(self, C, E):

        Z = np.column_stack((
            self.pca_c.transform(C),
            self.pca_e.transform(E)
        ))

        return synapse.quadratic_features(Z)

    def transform(self, C, E, R):

        X = self.expand(
            C[None, :],
            E[None, :]
        )[0]

        X = np.clip(
            (X - self.mean) / self.std,
            -6.0, 6.0
        )

        ce = np.tanh(
            X @ self.projection
        )

        rate = np.tanh(
            R @ self.rate_projection
        )

        return np.concatenate((
            ce / np.sqrt(len(ce)),
            rate / np.sqrt(len(rate))
        ))


def calibrate(W, seed, code, budget):

    rng = np.random.default_rng(
        seed + 30000
    )

    env = make_environment(
        seed + 31000, 240
    )

    brain = NeuralBackbone(W, seed)

    C = np.empty((128, 128))
    E = np.empty((128, 128))

    for i in range(128):

        if i % 16 == 0:
            budget.check()

        if terminal(env, 240):

            env = make_environment(
                seed + 31001 + i,
                240
            )

            brain = NeuralBackbone(
                W, seed
            )

        pattern = code.encode(
            observation(env)
        )

        C[i], E[i], _ = brain.observe(
            pattern
        )

        env.step(
            int(rng.integers(ACTIONS))
        )

    assert np.all(np.isfinite(C))
    assert np.all(np.isfinite(E))

    return NeuralFeatureMap(
        C, E, seed
    )


# ==========================================
# 6. ACTION-CONDITIONED WORLD MODEL
# ==========================================

class WorldModel:

    def __init__(self, dimension):

        # Predict nine next sensor values
        # and one normalized energy reward.

        self.W = np.zeros((
            ACTIONS,
            dimension,
            SENSORS + 1
        ))

        self.P = np.repeat(
            (10.0 * np.eye(dimension))[None],
            ACTIONS,
            axis=0
        )

    def predict_all(self, x):

        return np.einsum(
            "d,ado->ao",
            x,
            self.W
        )

    def update(self, x, action, target):

        W = self.W[action]
        P = self.P[action]

        prediction = x @ W

        error = target - prediction

        Px = P @ x

        denominator = (
            RLS_FORGETTING
            + float(x @ Px)
        )

        if denominator <= 0:
            raise FloatingPointError(
                "Invalid RLS denominator"
            )

        gain = Px / denominator

        self.W[action] += np.outer(
            gain,
            error
        )

        P = (
            P - np.outer(gain, Px)
        ) / RLS_FORGETTING

        self.P[action] = (
            P + P.T
        ) / 2.0

        assert np.all(
            np.isfinite(self.W[action])
        )


# ==========================================
# 7. ACTION POLICY
# ==========================================

def epsilon_greedy(scores, epsilon):

    scores = np.asarray(scores)

    best = np.flatnonzero(
        np.isclose(
            scores, scores.max(),
            atol=1e-10,
            rtol=0.0
        )
    )

    probabilities = np.full(
        ACTIONS,
        epsilon / ACTIONS
    )

    probabilities[best] += (
        (1.0 - epsilon) / len(best)
    )

    return probabilities


# ==========================================
# 8. ADAM CONTROLLER
# ==========================================

class Adam:

    def __init__(
        self, W, seed, model,
        code, encoder, feature_map
    ):

        self.W = W
        self.seed = seed
        self.model = model

        self.code = code
        self.encoder = encoder
        self.feature_map = feature_map

        self.neural = model.startswith(
            "TRINITY"
        )

        self.predictive = model in (
            "TRINITY_PREDICT",
            "TRINITY_FULL"
        )

        self.associative = (
            model == "TRINITY_FULL"
        )

        self.memory = (
            p1.AssociativeMemory()
            if self.associative
            else None
        )

        # Common body features:
        # 9 sensory + 1 energy + 4 previous action.

        self.dimension = (
            14 + 64 + 1
            if self.neural
            else 14 + 1
        )

        self.Q = np.zeros((
            ACTIONS,
            self.dimension
        ))

        self.world = (
            WorldModel(self.dimension)
            if self.predictive
            else None
        )

        self.memory_hits = 0
        self.memory_changes = 0

        self.reset_body()

    def reset_body(self):

        self.previous_action = None

        if self.neural:

            self.brain = NeuralBackbone(
                self.W,
                self.seed
            )

        # Neural activity is reset when
        # entering another evaluation world.
        #
        # Learned weights and associative
        # memories remain available.

        if self.memory is not None:
            self.memory.previous = None

    def features(
        self, obs, energy,
        training
    ):

        body = body_features(
            obs, energy,
            self.previous_action
        )

        body = body / np.sqrt(
            len(body)
        )

        if not self.neural:

            return np.concatenate((
                body,
                [1.0]
            ))

        pattern = self.code.encode(obs)

        C, E, R = self.brain.observe(
            pattern
        )

        encoded = self.encoder.encode(R)

        retrieved = encoded

        if self.associative:

            if self.memory.writes > 0:

                candidate, accepted, _, _ = (
                    p2.gated_reconstruction(
                        self.memory,
                        encoded
                    )
                )

                if accepted:

                    retrieved = candidate

                    self.memory_hits += 1

                    self.memory_changes += int(
                        np.any(
                            candidate != encoded
                        )
                    )

            # Retrieval uses only earlier
            # memories. Consolidation occurs
            # after the current retrieval.

            if training:

                self.memory.observe(
                    encoded
                )

        neural = self.feature_map.transform(
            C, E, retrieved
        )

        x = np.concatenate((
            body,
            neural,
            [1.0]
        ))

        assert len(x) == self.dimension
        assert np.all(np.isfinite(x))

        return x

    def values(self, x):

        return self.Q @ x

    def action_scores(self, x):

        scores = self.values(x)

        if self.predictive:

            predicted_reward = (
                self.world.predict_all(x)[:, -1]
            )

            scores = scores + (
                PREDICTION_BETA
                * np.clip(
                    predicted_reward,
                    -1.0, 1.0
                )
            )

        return scores

    def probabilities(self, x, epsilon):

        if self.model == "RANDOM":

            return np.full(
                ACTIONS, 1.0 / ACTIONS
            )

        return epsilon_greedy(
            self.action_scores(x),
            epsilon
        )

    def choose(self, x, epsilon, rng):

        p = self.probabilities(
            x, epsilon
        )

        return int(
            rng.choice(ACTIONS, p=p)
        )

    def learn(
        self, x, action, reward,
        next_x, next_obs,
        done, epsilon
    ):

        if self.model == "RANDOM":
            return

        if done:

            target = reward

        else:

            p = self.probabilities(
                next_x, epsilon
            )

            expected_value = float(
                p @ self.values(next_x)
            )

            target = (
                reward
                + GAMMA * expected_value
            )

        delta = (
            target
            - float(self.Q[action] @ x)
        )

        self.Q[action] += (

            VALUE_ALPHA
            * delta
            * x
            / max(1.0, float(x @ x))
        )

        if self.predictive:

            target_world = np.concatenate((
                next_obs,
                [reward]
            ))

            self.world.update(
                x, action,
                target_world
            )


# ==========================================
# 9. ONE LIFETIME IN EDEN
# ==========================================

def run_lifetime(
    adam, environment_seed,
    max_age, training, budget
):

    env = make_environment(
        environment_seed,
        max_age
    )

    rng = np.random.default_rng(
        environment_seed + 500000
    )

    adam.reset_body()

    epsilon = (
        TRAIN_EPSILON
        if training
        else TEST_EPSILON
    )

    obs = observation(env)

    x = adam.features(
        obs,
        env.energy,
        training
    )

    energy_sum = 0.0
    reward_sum = 0.0

    positive_energy_events = 0
    steps = 0

    sensor_squared_error = 0.0
    reward_squared_error = 0.0

    initial_hits = adam.memory_hits

    initial_changes = (
        adam.memory_changes
    )

    initial_writes = (
        adam.memory.writes
        if adam.associative
        else 0
    )

    # Confirm evaluation does not
    # modify learned weights.

    if not training:

        old_Q = adam.Q.copy()

        old_world = (
            adam.world.W.copy()
            if adam.predictive
            else None
        )

        old_memory = (
            adam.memory.W.copy()
            if adam.associative
            else None
        )

    while not terminal(env, max_age):

        if steps % 16 == 0:
            budget.check()

        action = adam.choose(
            x, epsilon, rng
        )

        # Forecast BEFORE acting.

        if adam.predictive:

            forecast = (
                adam.world.predict_all(x)[action]
            )

        old_energy = float(env.energy)
        old_age = env.age

        env.step(action)

        if env.age <= old_age:

            raise RuntimeError(
                "EDEN did not advance its age "
                "after an action."
            )

        new_energy = float(env.energy)

        energy_change = (
            new_energy - old_energy
        )

        reward = float(np.clip(
            energy_change / FOOD_ENERGY,
            -1.0, 1.0
        ))

        next_obs = observation(env)

        done = terminal(
            env, max_age
        )

        # Compare predicted consequences
        # with actual consequences.

        if adam.predictive:

            predicted_sensors = np.clip(
                forecast[:-1],
                0.0, 1.0
            )

            sensor_squared_error += float(
                np.mean(
                    (predicted_sensors
                     - next_obs) ** 2
                )
            )

            reward_squared_error += float(
                (forecast[-1] - reward) ** 2
            )

        adam.previous_action = action

        next_x = (
            x
            if done
            else adam.features(
                next_obs,
                new_energy,
                training
            )
        )

        if training:

            adam.learn(
                x, action, reward,
                next_x, next_obs,
                done, epsilon
            )

        positive_energy_events += int(
            energy_change > 0.0
        )

        energy_sum += new_energy
        reward_sum += reward

        steps += 1

        x = next_x

    if not training:

        np.testing.assert_array_equal(
            old_Q,
            adam.Q
        )

        if adam.predictive:

            np.testing.assert_array_equal(
                old_world,
                adam.world.W
            )

        if adam.associative:

            np.testing.assert_array_equal(
                old_memory,
                adam.memory.W
            )

    writes = (
        adam.memory.writes - initial_writes
        if adam.associative
        else 0
    )

    return {

        "environment_seed":
            environment_seed,

        "age": int(env.age),

        "survived": int(
            env.age >= max_age
            and env.energy > 0
        ),

        "final_energy":
            float(env.energy),

        "mean_energy":
            energy_sum / max(steps, 1),

        "reward_sum": reward_sum,

        "positive_energy_events":
            positive_energy_events,

        "energy_events_per_100_steps":
            100.0 * positive_energy_events
            / max(steps, 1),

        "sensor_prediction_mse": (
            sensor_squared_error / max(steps, 1)
            if adam.predictive
            else None
        ),

        "reward_prediction_mse": (
            reward_squared_error / max(steps, 1)
            if adam.predictive
            else None
        ),

        "memory_writes": writes,

        "memory_hits":
            adam.memory_hits - initial_hits,

        "memory_changed_codes":
            adam.memory_changes - initial_changes
    }


# ==========================================
# 10. MATCHED EXPERIMENTAL WORLDS
# ==========================================

def run_seed(seed, config, budget):

    started = time.perf_counter()

    W, _ = ch.c2.build_reference(seed)

    W = np.asarray(W, dtype=float)

    code = SensoryCode(seed)

    # Shared sensory calibration only.
    # No predictive outcomes or test
    # environments enter calibration.

    encoder = p1.RateEncoder(
        W, seed
    )

    feature_map = calibrate(
        W, seed, code, budget
    )

    rows = []

    for model in MODELS:

        budget.check()

        adam = Adam(
            W, seed, model,
            code, encoder,
            feature_map
        )

        for phase, count in (

            ("train", config["train_lives"]),

            ("test", config["test_lives"])

        ):

            for life in range(count):

                environment_seed = (
                    seed * 10000
                    + (1000 if phase == "test" else 0)
                    + life
                )

                result = run_lifetime(

                    adam,
                    environment_seed,

                    config["max_age"],

                    training=(phase == "train"),

                    budget=budget
                )

                rows.append({

                    "seed": seed,
                    "model": model,
                    "phase": phase,
                    "life": life,

                    **result
                })

        evaluation = [

            r for r in rows

            if r["model"] == model

            and r["phase"] == "test"
        ]

        age = np.mean([
            r["age"] for r in evaluation
        ])

        survived = np.mean([
            r["survived"] for r in evaluation
        ])

        energy = np.mean([
            r["mean_energy"] for r in evaluation
        ])

        print(
            f"{model:18s} | "
            f"Age {age:6.1f} | "
            f"Survival {survived:6.1%} | "
            f"Energy {energy:6.2f}",
            flush=True
        )

    timing = {
        "seed": seed,

        "seconds":
            time.perf_counter() - started
    }

    return rows, timing


# ==========================================
# 11. AGGREGATE RESULTS
# ==========================================

def summarize(rows, phase, seeds):

    results = []

    metrics = [
        "age",
        "survived",
        "mean_energy",
        "final_energy",
        "reward_sum",
        "energy_events_per_100_steps",
        "sensor_prediction_mse",
        "reward_prediction_mse",
        "memory_writes",
        "memory_hits",
        "memory_changed_codes"
    ]

    for model in MODELS:

        selected = [

            r for r in rows

            if r["model"] == model

            and r["phase"] == phase
        ]

        result = {
            "model": model,
            "phase": phase,
            "lifetimes": len(selected)
        }

        for metric in metrics:

            values = []

            for seed in seeds:

                records = [

                    r[metric]

                    for r in selected

                    if r["seed"] == seed

                    and r[metric] is not None
                ]

                if records:

                    values.append(
                        np.mean(records)
                    )

            result[metric] = (

                float(np.mean(values))
                if values
                else None
            )

            result[metric + "_std"] = (

                float(np.std(values, ddof=1))

                if len(values) > 1

                else 0.0 if values else None
            )

        results.append(result)

    return results


def paired_analysis(rows, seeds):

    def get(seed, model, metric):

        values = [

            r[metric]

            for r in rows

            if r["seed"] == seed

            and r["model"] == model

            and r["phase"] == "test"
        ]

        return float(np.mean(values))

    comparisons = [

        ("TRINITY_VALUE", "DIRECT_SARSA"),

        ("TRINITY_PREDICT", "TRINITY_VALUE"),

        ("TRINITY_FULL", "TRINITY_PREDICT"),

        ("TRINITY_FULL", "DIRECT_SARSA")
    ]

    results = []

    for a, b in comparisons:

        for metric in (
            "age",
            "survived",
            "mean_energy",
            "energy_events_per_100_steps"
        ):

            differences = np.array([

                get(s, a, metric)
                - get(s, b, metric)

                for s in seeds
            ])

            results.append({

                "model": a,
                "control": b,
                "metric": metric,

                "mean_difference":
                    float(differences.mean()),

                "positive_seeds":
                    int(np.sum(differences > 0)),

                "negative_seeds":
                    int(np.sum(differences < 0)),

                "total_seeds":
                    len(seeds)
            })

    return results


# ==========================================
# 12. VALIDATION
# ==========================================

def self_test():

    env = make_environment(
        12345, 20
    )

    obs = observation(env)

    code = SensoryCode(42)

    pattern = code.encode(obs)

    assert pattern.shape == (64,)

    assert np.all(
        np.abs(pattern) == 1
    )

    altered = obs.copy()
    altered[0] = 1 - altered[0]

    assert np.any(
        code.encode(altered) != pattern
    )

    age = env.age

    env.step(0)

    assert env.age > age

    # Validate action probabilities.

    p = epsilon_greedy(
        [0.0, 1.0, 0.0, 0.0],
        0.20
    )

    np.testing.assert_allclose(
        p,
        [0.05, 0.85, 0.05, 0.05]
    )

    # Validate action-conditioned learning
    # and independence of different actions.

    model = WorldModel(4)

    x = np.array([
        1.0, 0.5, 0.2, 1.0
    ])

    target = np.ones(SENSORS + 1)

    for _ in range(20):

        model.update(
            x, 2, target
        )

    prediction = model.predict_all(x)

    assert np.mean(
        (prediction[2] - target) ** 2
    ) < 0.01

    np.testing.assert_array_equal(

        prediction[[0, 1, 3]],

        np.zeros((3, SENSORS + 1))
    )

    print(
        "EDEN interface, sensory encoding, "
        "action policy and world-model "
        "validation passed.",
        flush=True
    )


# ==========================================
# 13. EXECUTION AND CHECKPOINTS
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=list(PRESETS),
        default="pilot"
    )

    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None
    )

    args = parser.parse_args()

    config = PRESETS[args.mode].copy()

    if args.max_seconds is not None:

        if args.max_seconds <= 0:

            parser.error(
                "--max-seconds must be positive"
            )

        config["seconds"] = args.max_seconds

    results = (

        Path(__file__).parent
        / "results"
        / args.mode
        / time.strftime("%Y%m%d-%H%M%S")
    )

    results.mkdir(
        parents=True,
        exist_ok=False
    )

    config.update({

        "experiment": "EDEN-0006",

        "models": MODELS,

        "mode": args.mode,

        "gamma": GAMMA,

        "value_alpha": VALUE_ALPHA,

        "prediction_beta": PREDICTION_BETA,

        "rls_forgetting": RLS_FORGETTING,

        "train_epsilon": TRAIN_EPSILON,

        "test_epsilon": TEST_EPSILON
    })

    for path in (

        results / "config.json",

        Path(__file__).parent
        / "config.json"

    ):

        with open(path, "w") as f:

            json.dump(
                config, f, indent=4
            )

    budget = p3.RuntimeBudget(
        config["seconds"]
    )

    self_test()

    rows = []
    timings = []

    completed = []
    stopped = False

    for seed in config["seeds"]:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        try:

            records, timing = run_seed(
                seed, config, budget
            )

        except p3.BudgetExceeded as error:

            print(str(error), flush=True)

            stopped = True
            break

        completed.append(seed)

        rows.extend(records)
        timings.append(timing)

        p3.write_csv(
            results / "lifetimes.csv",
            rows
        )

        p3.write_csv(
            results / "timings.csv",
            timings
        )

        print(
            f"Seed runtime: "
            f"{timing['seconds']:.2f}s",
            flush=True
        )

    if completed:

        summary = (

            summarize(
                rows, "train", completed
            )

            + summarize(
                rows, "test", completed
            )
        )

        paired = paired_analysis(
            rows, completed
        )

        p3.write_csv(
            results / "summary.csv",
            summary
        )

        p3.write_csv(
            results / "paired.csv",
            paired
        )

        print("\n=== EVALUATION SUMMARY ===")

        for row in summary:

            if row["phase"] == "test":

                print(

                    f"{row['model']:18s} | "

                    f"Mean age "
                    f"{row['age']:.2f} | "

                    f"Survival "
                    f"{row['survived']:.2%} | "

                    f"Mean energy "
                    f"{row['mean_energy']:.2f}"
                )

        print("\n=== PAIRED COMPARISONS ===")

        for row in paired:

            print(json.dumps(row))

    decision = {

        "mode": args.mode,

        "requested_seeds":
            config["seeds"],

        "completed_seeds":
            completed,

        "budget_stopped":
            stopped,

        "formal_evaluation_complete": (

            args.mode != "pilot"

            and completed == config["seeds"]
        ),

        "elapsed_seconds":
            budget.elapsed()
    }

    with open(
        results / "decision.json", "w"
    ) as f:

        json.dump(
            decision, f, indent=4
        )

    print("\n=== EXECUTION STATUS ===")

    print(
        json.dumps(decision, indent=4)
    )

    print(f"\nResults: {results}")


if __name__ == "__main__":

    main()
