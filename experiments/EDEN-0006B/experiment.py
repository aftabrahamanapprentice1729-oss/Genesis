
from pathlib import Path
from copy import deepcopy
import argparse
import importlib.util
import json
import sys
import time

import numpy as np


# ==========================================
# 1. IMPORT EXACT EXISTING IMPLEMENTATIONS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_experiment(folder, name):

    path = ROOT / "experiments" / folder / "experiment.py"

    if not path.is_file():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


original = load_experiment(
    "EDEN-0005C", "homeostasis_original"
)

e6 = load_experiment(
    "EDEN-0006", "homeostasis_eden6"
)

p3 = e6.p3
p1 = e6.p1
p2 = e6.p2

JUVENILE = original.JUVENILE
ADULT = original.ADULT

ALPHA = original.ALPHA
GAMMA = original.GAMMA

LAMBDA = 0.50

RESIDUAL_DIM = 64
FORECAST_DIM = 10

MODELS = [
    "ADAM_V06",
    "ADAM_DIRECT_RESIDUAL",
    "ADAM_TRINITY"
]

PRESETS = {
    "pilot": {
        "seeds": [42],
        "worlds": [46999],
        "seconds": 40
    },
    "standard": {
        "seeds": [42, 43, 44, 45, 46],
        "worlds": list(range(47000, 47003)),
        "seconds": 180
    },
    "extended": {
        "seeds": [42, 43, 44, 45, 46],
        "worlds": list(range(47100, 47106)),
        "seconds": 360
    }
}


# ==========================================
# 2. ORIGINAL PHYSIOLOGY AND CALIBRATION
# ==========================================

def calibrate(seed, budget):

    W, _ = e6.ch.c2.build_reference(seed)

    W = np.asarray(W, dtype=float)

    code = e6.SensoryCode(seed)

    encoder = p1.RateEncoder(W, seed)

    # Use the ORIGINAL protected environment,
    # not the lower-energy EDEN-0006 environment.

    world = original.old.DevelopmentalWorld(
        seed + 81000, JUVENILE
    )

    brain = e6.NeuralBackbone(W, seed)

    rng = np.random.default_rng(seed + 82000)

    C = np.empty((128, 128))
    E = np.empty((128, 128))

    for i in range(128):

        if i % 16 == 0:
            budget.check()

        observation = world.observe()

        C[i], E[i], _ = brain.observe(
            code.encode(observation)
        )

        world.transition(int(rng.integers(4)))

    feature_map = e6.NeuralFeatureMap(
        C, E, seed
    )

    return W, code, encoder, feature_map


# ==========================================
# 3. MATCHED RESIDUAL CONTROLLER
# ==========================================

class ResidualADAM:

    def __init__(
        self,
        seed,
        world_seed,
        mode,
        calibration,
        juvenile_steps=JUVENILE,
        initial_weights=None,
        learning=True
    ):

        # Instantiate the actual original ADAM.
        # Its internal electrical state, sensory
        # features and body are preserved.

        self.trial = original.Trial(
            seed,
            world_seed,
            juvenile_steps,
            initial_weights=initial_weights
        )

        self.seed = seed
        self.mode = mode

        self.neural = (
            mode == "ADAM_TRINITY"
        )

        self.influence = LAMBDA

        self.use_memory = self.neural
        self.use_prediction = True

        self.previous_action = None
        self.history = np.zeros((3, 9))

        self.memory_hits = 0
        self.memory_changes = 0

        # Exactly the same additional trainable
        # parameter count in both residual models.

        self.V = np.zeros((
            4,
            RESIDUAL_DIM + FORECAST_DIM
        ))

        base_dim = len(self.trial.x)

        self.world_model = e6.WorldModel(
            base_dim + RESIDUAL_DIM + 1
        )

        W, code, encoder, feature_map = (
            calibration
        )

        self.code = code
        self.encoder = encoder
        self.feature_map = feature_map

        if self.neural:

            self.brain = e6.NeuralBackbone(
                W, seed
            )

            self.memory = (
                p1.AssociativeMemory()
            )

        else:

            self.memory = None

            rng = np.random.default_rng(
                seed + 83000
            )

            # Same 64-dimensional residual input.
            # This control sees current and recent
            # observations and uses nonlinear
            # random features without neural dynamics.

            self.direct_projection = rng.normal(
                0.0,
                1.0 / np.sqrt(34),
                size=(34, RESIDUAL_DIM)
            )

        self.observe(learning)

    @property
    def world(self):

        return self.trial.world

    @property
    def W(self):

        return self.trial.weights

    def retrieve(self, encoded, count=True):

        if (
            not self.use_memory
            or self.memory is None
            or self.memory.writes == 0
        ):

            return encoded

        candidate, accepted, _, _ = (
            p2.gated_reconstruction(
                self.memory,
                encoded
            )
        )

        if accepted:

            if count:

                self.memory_hits += 1

                self.memory_changes += int(
                    np.any(candidate != encoded)
                )

            return candidate

        return encoded

    def observe(self, learning):

        obs = np.asarray(
            self.trial.observation,
            dtype=float
        )

        assert obs.shape == (9,)

        if self.neural:

            C, E, R = self.brain.observe(
                self.code.encode(obs)
            )

            encoded = self.encoder.encode(R)

            self.C = C.copy()
            self.E = E.copy()
            self.encoded = encoded.copy()

            retrieved = self.retrieve(
                encoded
            )

            self.z = self.feature_map.transform(
                C, E, retrieved
            )

            # Consolidation after retrieval:
            # no future experience is used.

            if learning and self.use_memory:

                self.memory.observe(encoded)

        else:

            self.history[:-1] = (
                self.history[1:].copy()
            )

            self.history[-1] = 2.0 * obs - 1.0

            fraction = self.world.energy / 100.0

            body = np.array([
                fraction,
                float(fraction < 0.30),
                self.trial.adam.recent_food
            ])

            previous = np.zeros(4)

            if self.previous_action is not None:

                previous[self.previous_action] = 1.0

            direct = np.concatenate((
                self.history.ravel(),
                body,
                previous
            ))

            assert len(direct) == 34

            self.z = np.tanh(
                direct @ self.direct_projection
            )

        # Match the total feature scale across
        # both residual configurations.

        self.z = self.z / max(
            1.0, np.linalg.norm(self.z)
        )

        assert self.z.shape == (RESIDUAL_DIM,)
        assert np.all(np.isfinite(self.z))

    def disable_memory(self):

        # Counterfactual ablation without
        # advancing the neural simulation.

        self.use_memory = False

        if self.neural:

            self.z = self.feature_map.transform(
                self.C,
                self.E,
                self.encoded
            )

            self.z /= max(
                1.0, np.linalg.norm(self.z)
            )

    def model_input(self):

        return np.concatenate((
            self.trial.x,
            self.z,
            [1.0]
        ))

    def action_features(self):

        x = self.model_input()

        if self.use_prediction:

            predictions = (
                self.world_model.predict_all(x)
            )

            # Predicted next observation.
            sensory = np.clip(
                predictions[:, :9],
                0.0, 1.0
            )

            # Predicted natural energy reward.
            reward = np.clip(
                predictions[:, 9:],
                -1.0, 1.0
            )

            forecast = np.column_stack((
                sensory, reward
            )) / np.sqrt(FORECAST_DIM)

        else:

            forecast = np.zeros((
                4, FORECAST_DIM
            ))

        return np.column_stack((
            np.broadcast_to(
                self.z, (4, RESIDUAL_DIM)
            ),
            forecast
        ))

    def values(self, features):

        base = self.W @ self.trial.x

        correction = np.einsum(
            "ad,ad->a",
            self.V,
            features
        )

        return (
            base
            + self.influence * correction
        )

    def plastic_state(self):

        state = [
            self.W.copy(),
            self.V.copy(),
            self.world_model.W.copy(),
            self.world_model.P.copy()
        ]

        if self.memory is not None:

            state.append(
                self.memory.W.copy()
            )

            state.append(
                np.array([self.memory.writes])
            )

        return state

    def advance(
        self,
        steps,
        learning,
        budget,
        stress=False
    ):

        start_age = self.world.age
        start_energy = self.world.energy

        food_before = self.world.food_eaten
        collisions_before = self.world.collisions

        support_before = self.world.total_support

        hits_before = self.memory_hits
        changes_before = self.memory_changes

        writes_before = (
            self.memory.writes
            if self.memory is not None
            else 0
        )

        old_state = (
            None if learning
            else self.plastic_state()
        )

        energies = [self.world.energy]

        model_error = 0.0
        reward_error = 0.0

        correction_magnitude = 0.0

        updates = 0

        for i in range(steps):

            if self.world.done:
                break

            if i % 16 == 0:
                budget.check()

            # Same external challenge for all
            # models, introduced after 150
            # adult steps without notification.

            if stress and i >= 150:
                self.world.FOOD_ENERGY = 15.0

            base_x = self.trial.x

            model_x = self.model_input()

            features = self.action_features()

            q = self.values(features)

            correction_magnitude += float(
                np.mean(np.abs(
                    q - self.W @ base_x
                ))
            )

            # EXACT original softmax policy.

            probabilities = original.policy(
                q, "softmax"
            )

            action = int(
                self.trial.rng.choice(
                    4, p=probabilities
                )
            )

            forecast = (
                self.world_model
                .predict_all(model_x)[action]
            )

            transition = self.world.transition(
                action
            )

            # EXACT original reward function.
            # Juvenile support is excluded.

            reward = original.old.calculate_reward(
                "clipped",
                transition
            )

            target_world = np.concatenate((
                transition["observation"],
                [reward]
            ))

            model_error += float(np.mean(
                (
                    np.clip(
                        forecast[:9],
                        0.0, 1.0
                    )
                    - target_world[:9]
                ) ** 2
            ))

            reward_error += float(
                (forecast[-1] - reward) ** 2
            )

            self.previous_action = action

            self.trial.observation = (
                transition["observation"]
            )

            self.trial.adam.recent_food = float(
                transition["ate"]
            )

            terminal = not transition["alive"]

            # Preserve the original distinction:
            # death is terminal; reaching the
            # experimental age limit is truncation.

            next_x = None

            if transition["alive"] and (
                not transition["done"]
                or learning
            ):

                next_x = (
                    self.trial.adam.features(
                        self.trial.observation,
                        self.world.energy
                    )
                )

            self.trial.x = next_x

            future = 0.0

            if next_x is not None:

                self.observe(learning)

                if not terminal:

                    next_features = (
                        self.action_features()
                    )

                    next_q = self.values(
                        next_features
                    )

                    next_p = original.policy(
                        next_q, "softmax"
                    )

                    future = float(
                        next_p @ next_q
                    )

            if learning:

                if self.influence == 0.0:

                    # Exact reference update when
                    # the residual pathway is off.

                    original.learn(
                        self.W,
                        base_x,
                        action,
                        reward,
                        next_x,
                        terminal,
                        "softmax"
                    )

                else:

                    delta = (
                        reward
                        + GAMMA * future
                        - q[action]
                    )

                    # Original ADAM learning rate
                    # and feature normalization.

                    self.W[action] += (
                        ALPHA
                        * delta
                        * base_x
                        / max(
                            1.0,
                            float(base_x @ base_x)
                        )
                    )

                    # Supplementary gradient
                    # scaled by its contribution.

                    f = features[action]

                    self.V[action] += (
                        ALPHA
                        * self.influence
                        * delta
                        * f
                        / max(1.0, float(f @ f))
                    )

                if self.use_prediction:

                    self.world_model.update(
                        model_x,
                        action,
                        target_world
                    )

                updates += 1

                assert np.all(np.isfinite(self.W))
                assert np.all(np.isfinite(self.V))

                if (
                    np.abs(self.W).max() > 10000
                    or np.abs(self.V).max() > 10000
                ):

                    raise FloatingPointError(
                        "Possible learning divergence"
                    )

            energies.append(self.world.energy)

        age = self.world.age - start_age

        if not learning:

            for before, after in zip(
                old_state,
                self.plastic_state()
            ):

                np.testing.assert_array_equal(
                    before, after
                )

        writes = (
            self.memory.writes - writes_before
            if self.memory is not None
            else 0
        )

        return {
            "age": int(age),

            "survived": int(
                self.world.alive
                and age == steps
            ),

            "food": int(
                self.world.food_eaten - food_before
            ),

            "collisions": int(
                self.world.collisions
                - collisions_before
            ),

            "start_energy": float(start_energy),
            "end_energy": float(self.world.energy),

            "mean_energy": float(
                np.mean(
                    energies[1:]
                    if age else energies
                )
            ),

            "support": float(
                self.world.total_support
                - support_before
            ),

            "updates": updates,

            "sensor_mse":
                model_error / max(age, 1),

            "reward_mse":
                reward_error / max(age, 1),

            "memory_hits":
                self.memory_hits - hits_before,

            "memory_changes":
                self.memory_changes - changes_before,

            "memory_writes": writes,

            "correction_magnitude":
                correction_magnitude / max(age, 1)
        }


# ==========================================
# 4. EXACT ORIGINAL CONTROLLER
# ==========================================

def advance_original(
    trial, steps, learning, budget, stress=False
):

    budget.check()

    start_age = trial.world.age
    support_before = trial.world.total_support
    start_energy = trial.world.energy

    food_before = trial.world.food_eaten
    collisions_before = trial.world.collisions

    energies = [trial.world.energy]

    # Delegate to original Trial.advance.
    # Splitting at the stress boundary preserves
    # neural, physiological and random states.

    blocks = (
        [(150, False), (steps - 150, True)]
        if stress else [(steps, False)]
    )

    before = trial.weights.copy()

    for length, change in blocks:

        if trial.world.done:
            break

        budget.check()

        if change:
            trial.world.FOOD_ENERGY = 15.0

        result = trial.advance(
            length,
            "softmax",
            learning
        )

        energies.extend(
            result["energy_history"][1:]
        )

    age = trial.world.age - start_age

    if not learning:

        np.testing.assert_array_equal(
            before, trial.weights
        )

    return {
        "age": int(age),

        "survived": int(
            trial.world.alive
            and age == steps
        ),

        "food": int(
            trial.world.food_eaten - food_before
        ),

        "collisions": int(
            trial.world.collisions - collisions_before
        ),

        "start_energy": float(start_energy),
        "end_energy": float(trial.world.energy),

        "mean_energy": float(
            np.mean(
                energies[1:]
                if age else energies
            )
        ),

        "support": float(
            trial.world.total_support
            - support_before
        ),

        "updates": int(age if learning else 0),

        "sensor_mse": None,
        "reward_mse": None,

        "memory_hits": 0,
        "memory_changes": 0,
        "memory_writes": 0,

        "correction_magnitude": 0.0
    }


# ==========================================
# 5. MATCHED COUNTERFACTUAL EXPERIMENTS
# ==========================================

def run_world(
    seed, world_seed, calibration, budget
):

    rows = []

    def record(model, phase, result):

        rows.append({
            "seed": seed,
            "world_seed": world_seed,
            "model": model,
            "phase": phase,
            **result
        })

    # --------------------------------------
    # Original ADAM juvenile development
    # --------------------------------------

    original_juvenile = original.Trial(
        seed, world_seed, JUVENILE
    )

    result = advance_original(
        original_juvenile,
        JUVENILE,
        True,
        budget
    )

    assert original_juvenile.world.alive
    assert result["age"] == JUVENILE

    record(
        "ADAM_V06", "juvenile", result
    )

    # Exact clones of the same juvenile.

    for phase, adaptive, stress in [
        ("normal_adaptive", True, False),
        ("normal_frozen", False, False),
        ("stress_adaptive", True, True)
    ]:

        branch = deepcopy(original_juvenile)

        record(
            "ADAM_V06", phase,

            advance_original(
                branch,
                ADULT,
                adaptive,
                budget,
                stress=stress
            )
        )

    # --------------------------------------
    # Residual organisms
    # --------------------------------------

    for name in MODELS[1:]:

        budget.check()

        juvenile = ResidualADAM(
            seed,
            world_seed,
            name,
            calibration
        )

        result = juvenile.advance(
            JUVENILE,
            True,
            budget
        )

        assert juvenile.world.alive
        assert result["age"] == JUVENILE

        record(name, "juvenile", result)

        # Three matched adult branches.

        for phase, adaptive, stress in [
            ("normal_adaptive", True, False),
            ("normal_frozen", False, False),
            ("stress_adaptive", True, True)
        ]:

            branch = deepcopy(juvenile)

            assert branch.world is not juvenile.world

            assert not np.shares_memory(
                branch.W, juvenile.W
            )

            result = branch.advance(
                ADULT,
                adaptive,
                budget,
                stress=stress
            )

            record(name, phase, result)

        # ----------------------------------
        # Same-trained-state ablations
        # ----------------------------------

        if name == "ADAM_TRINITY":

            no_memory = deepcopy(juvenile)

            no_memory.disable_memory()

            record(
                "TRINITY_NO_MEMORY",
                "normal_frozen",

                no_memory.advance(
                    ADULT, False, budget
                )
            )

            no_prediction = deepcopy(juvenile)

            no_prediction.use_prediction = False

            record(
                "TRINITY_NO_PREDICTION",
                "normal_frozen",

                no_prediction.advance(
                    ADULT, False, budget
                )
            )

            # Only the original pathway remains.
            # Its weights were jointly trained.

            residual_off = deepcopy(
                juvenile.trial
            )

            record(
                "TRINITY_RESIDUAL_OFF",
                "normal_frozen",

                advance_original(
                    residual_off,
                    ADULT,
                    False,
                    budget
                )
            )

    for row in rows:

        if row["phase"] == "juvenile":
            continue

        print(
            f"{row['model']:23s} | "
            f"{row['phase']:16s} | "
            f"Age {row['age']:3d} | "
            f"Food {row['food']:3d} | "
            f"Energy {row['mean_energy']:.2f}",
            flush=True
        )

    return rows


# ==========================================
# 6. IMPLEMENTATION EQUIVALENCE TEST
# ==========================================

def equivalence_test(
    seed, calibration, budget
):

    world_seed = 46800

    baseline = original.Trial(
        seed, world_seed, JUVENILE
    )

    augmented = ResidualADAM(
        seed,
        world_seed,
        "ADAM_TRINITY",
        calibration
    )

    np.testing.assert_array_equal(
        baseline.x,
        augmented.trial.x
    )

    np.testing.assert_array_equal(
        baseline.weights,
        augmented.W
    )

    # Before residual learning, the initial
    # action values must be identical.

    np.testing.assert_allclose(
        baseline.weights @ baseline.x,

        augmented.values(
            augmented.action_features()
        ),

        rtol=0,
        atol=0
    )

    augmented.influence = 0.0

    a = advance_original(
        baseline, 24, True, budget
    )

    b = augmented.advance(
        24, True, budget
    )

    np.testing.assert_array_equal(
        baseline.weights,
        augmented.W
    )

    np.testing.assert_array_equal(
        baseline.x,
        augmented.trial.x
    )

    for key in [
        "age",
        "food",
        "collisions",
        "end_energy",
        "support"
    ]:

        assert np.isclose(a[key], b[key]), key

    assert (
        baseline.world.position
        == augmented.world.position
    )

    assert (
        baseline.rng.bit_generator.state
        == augmented.trial.rng.bit_generator.state
    )

    print(
        "PASS: Exact initial action values and "
        "24-step original-controller equivalence "
        "with residual disabled.",
        flush=True
    )


# ==========================================
# 7. SUMMARY AND PAIRED COMPARISONS
# ==========================================

METRICS = [
    "age",
    "survived",
    "food",
    "collisions",
    "mean_energy",
    "end_energy",
    "support",
    "updates",
    "memory_hits",
    "memory_changes",
    "memory_writes",
    "correction_magnitude"
]


def summarize(rows):

    output = []

    groups = sorted(set(
        (r["model"], r["phase"])
        for r in rows
    ))

    for model, phase in groups:

        records = [
            r for r in rows

            if r["model"] == model
            and r["phase"] == phase
        ]

        result = {
            "model": model,
            "phase": phase,
            "lifetimes": len(records)
        }

        for metric in METRICS + [
            "sensor_mse",
            "reward_mse"
        ]:

            values = [
                r[metric] for r in records
                if r[metric] is not None
            ]

            result[metric] = (
                float(np.mean(values))
                if values else None
            )

        total_age = sum(
            r["age"] for r in records
        )

        result["food_per100"] = (
            100.0 * sum(
                r["food"] for r in records
            ) / max(total_age, 1)
        )

        result["collisions_per100"] = (
            100.0 * sum(
                r["collisions"] for r in records
            ) / max(total_age, 1)
        )

        output.append(result)

    return output


def compare(rows, candidate, control, phase):

    def select(model):

        return {
            (r["seed"], r["world_seed"]): r

            for r in rows

            if r["model"] == model
            and r["phase"] == phase
        }

    A = select(candidate)
    B = select(control)

    assert A.keys() == B.keys()

    keys = sorted(A.keys())

    results = []

    for metric in [
        "age", "survived",
        "mean_energy", "food", "collisions"
    ]:

        differences = np.array([
            A[k][metric] - B[k][metric]
            for k in keys
        ])

        seed_differences = []

        for seed in sorted(set(
            k[0] for k in keys
        )):

            seed_differences.append(
                np.mean([
                    A[k][metric] - B[k][metric]

                    for k in keys
                    if k[0] == seed
                ])
            )

        results.append({
            "candidate": candidate,
            "control": control,
            "phase": phase,
            "metric": metric,

            "mean_difference": float(
                differences.mean()
            ),

            "wins": int(
                np.sum(differences > 0)
            ),

            "ties": int(
                np.sum(differences == 0)
            ),

            "losses": int(
                np.sum(differences < 0)
            ),

            "positive_seeds": int(
                np.sum(
                    np.array(seed_differences) > 0
                )
            ),

            "total_seeds": len(seed_differences),

            "matched_lifetimes": len(keys)
        })

    return results


def paired_analysis(rows):

    pairs = []

    for phase in [
        "normal_adaptive",
        "normal_frozen",
        "stress_adaptive"
    ]:

        for candidate, control in [
            (
                "ADAM_TRINITY",
                "ADAM_V06"
            ),
            (
                "ADAM_TRINITY",
                "ADAM_DIRECT_RESIDUAL"
            ),
            (
                "ADAM_DIRECT_RESIDUAL",
                "ADAM_V06"
            )
        ]:

            pairs.extend(compare(
                rows,
                candidate,
                control,
                phase
            ))

    for control in [
        "TRINITY_NO_MEMORY",
        "TRINITY_NO_PREDICTION",
        "TRINITY_RESIDUAL_OFF"
    ]:

        pairs.extend(compare(
            rows,
            "ADAM_TRINITY",
            control,
            "normal_frozen"
        ))

    return pairs


# ==========================================
# 8. EXECUTION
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

    config = deepcopy(PRESETS[args.mode])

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
        "experiment": "EDEN-0006B",
        "mode": args.mode,
        "juvenile_steps": JUVENILE,
        "adult_steps": ADULT,
        "lambda": LAMBDA,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "temperature": original.TEMPERATURE,
        "residual_features": RESIDUAL_DIM,
        "forecast_features": FORECAST_DIM
    })

    with open(
        results / "config.json", "w"
    ) as f:

        json.dump(config, f, indent=4)

    budget = p3.RuntimeBudget(
        config["seconds"]
    )

    original.self_test()

    rows = []
    timings = []
    completed = []

    validated = False
    stopped = False

    for seed in config["seeds"]:

        print(
            f"\n=== BRAIN SEED {seed} ===",
            flush=True
        )

        start = time.perf_counter()

        seed_rows = []

        try:

            calibration = calibrate(
                seed, budget
            )

            if not validated:

                equivalence_test(
                    seed, calibration, budget
                )

                validated = True

            for world_seed in config["worlds"]:

                print(
                    f"\nWorld {world_seed}",
                    flush=True
                )

                seed_rows.extend(run_world(
                    seed,
                    world_seed,
                    calibration,
                    budget
                ))

        except p3.BudgetExceeded as error:

            print(str(error), flush=True)

            stopped = True
            break

        # Only complete matched seed blocks
        # enter the primary summary.

        rows.extend(seed_rows)
        completed.append(seed)

        elapsed = (
            time.perf_counter() - start
        )

        timings.append({
            "seed": seed,
            "seconds": elapsed
        })

        p3.write_csv(
            results / "lifetimes.csv",
            rows
        )

        p3.write_csv(
            results / "timings.csv",
            timings
        )

        print(
            f"\nSeed runtime: {elapsed:.2f}s",
            flush=True
        )

    decision = {
        "mode": args.mode,

        "requested_seeds":
            config["seeds"],

        "completed_seeds": completed,

        "equivalence_test_passed":
            validated,

        "budget_stopped": stopped,

        "formal_evaluation_complete": (
            args.mode != "pilot"
            and completed == config["seeds"]
        ),

        "elapsed_seconds":
            budget.elapsed()
    }

    if rows:

        summary = summarize(rows)
        paired = paired_analysis(rows)

        p3.write_csv(
            results / "summary.csv",
            summary
        )

        p3.write_csv(
            results / "paired.csv",
            paired
        )

        print("\n=== ADULT RESULTS ===")

        for row in summary:

            if row["phase"] == "juvenile":
                continue

            print(
                f"{row['model']:23s} | "
                f"{row['phase']:16s} | "
                f"Age {row['age']:7.2f} | "
                f"Survival {row['survived']:6.1%} | "
                f"Energy {row['mean_energy']:6.2f}"
            )

        primary = [
            r for r in paired

            if r["candidate"] == "ADAM_TRINITY"

            and r["phase"] == "normal_adaptive"

            and r["metric"] in [
                "age", "survived"
            ]
        ]

        decision["primary_comparisons"] = primary

    with open(
        results / "decision.json", "w"
    ) as f:

        json.dump(decision, f, indent=4)

    print("\n=== DECISION ===")
    print(json.dumps(decision, indent=4))
    print(f"\nResults: {results}")


if __name__ == "__main__":

    main()
