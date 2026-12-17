
from pathlib import Path
from copy import deepcopy
import importlib.util
import sys
import csv
import json
import time

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.neuromodulation.hunger import HungerSignal


# ==========================================
# 1. IMPORT THE VALIDATED EDEN ARCHITECTURE
# ==========================================

spec = importlib.util.spec_from_file_location(
    "instinct_eden_reference",
    ROOT / "experiments"
    / "EDEN-0005C" / "experiment.py"
)

ref = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ref
spec.loader.exec_module(ref)

Trial = ref.Trial
old = ref.old

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
WORLD_SEEDS = list(range(47000, 47010))

JUVENILE = 600
ADULT = 300

ALPHA = ref.ALPHA
GAMMA = ref.GAMMA

FIXED_T = 0.10
HUNGER_TAU = 10.0
MIN_T = 0.05
MAX_T = 0.15

ENVIRONMENTS = {
    "normal": 18.0,
    "stress": 12.0
}

CONDITIONS = [
    "fixed",
    "hunger",
    "reverse",
    "yoked",
    "untrained",
    "greedy"
]

ROWS = []


# ==========================================
# 2. NUMERICALLY STABLE ACTION SELECTION
# ==========================================

def softmax(q, temperature):

    q = np.asarray(q, dtype=float)

    if not np.all(np.isfinite(q)):
        raise FloatingPointError("Invalid action values")

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid temperature")

    logits = (
        q - q.max()
    ) / temperature

    p = np.exp(logits)
    p /= p.sum()

    assert np.all(np.isfinite(p))
    assert np.all(p >= 0)
    assert np.isclose(p.sum(), 1.0)

    return p


# ==========================================
# 3. TEMPERATURE-DEPENDENT EXPECTED SARSA
# ==========================================

def learn(
    W,
    x,
    action,
    reward,
    next_x,
    terminal,
    next_temperature
):

    current_q = float(W[action] @ x)

    future = 0.0

    if not terminal:

        assert next_x is not None

        next_q = W @ next_x

        next_p = softmax(
            next_q,
            next_temperature
        )

        future = float(next_p @ next_q)

    delta = (
        reward
        + GAMMA * future
        - current_q
    )

    scale = max(
        1.0,
        float(x @ x)
    )

    W[action] += (
        ALPHA * delta * x / scale
    )

    if not np.all(np.isfinite(W)):
        raise FloatingPointError("Invalid weights")

    if np.abs(W).max() > 10000:
        raise FloatingPointError("Learning divergence")

    return delta


# ==========================================
# 4. INTERNAL REGULATION
# ==========================================

def make_regulator(energy):

    return HungerSignal(
        energy=energy,
        tau=HUNGER_TAU,
        min_temperature=MIN_T,
        max_temperature=MAX_T
    )


def reconstruct_hunger(energy_history):

    # Hunger develops throughout juvenile life
    # even though it does not yet control actions.

    regulator = make_regulator(
        energy_history[0]
    )

    for energy in energy_history[1:]:

        regulator.update(energy)

    return regulator


def get_temperature(
    condition,
    regulator,
    index,
    donor=None
):

    if condition == "hunger":

        return regulator.temperature()

    if condition == "reverse":

        return regulator.temperature(
            reverse=True
        )

    if condition == "yoked":

        if donor is None or len(donor) == 0:
            raise ValueError("Missing donor schedule")

        # A donor may die before its recipient.
        # Hold its final temperature if necessary.

        return float(
            donor[min(index, len(donor) - 1)]
        )

    return FIXED_T


# ==========================================
# 5. ONE ADULT LIFETIME
# ==========================================

def run_adult(
    trial,
    regulator,
    condition,
    steps=ADULT,
    learning=True,
    donor=None
):

    world = trial.world

    start_age = world.age
    start_energy = world.energy
    start_food = world.food_eaten
    start_collisions = world.collisions

    start_weights = (
        None if trial.greedy
        else trial.weights.copy()
    )

    initial_hunger = regulator.hunger

    energies = [world.energy]
    hunger_trace = [regulator.hunger]

    temperature = get_temperature(
        condition,
        regulator,
        0,
        donor
    )

    temperatures = [temperature]

    entropies = []

    visible = 0
    correct = 0

    no_food_steps = 0
    no_food_collisions = 0

    low_energy_steps = 0

    visited = {world.position}

    absolute_td_errors = []

    actions = []

    for t in range(steps):

        if world.done:
            break

        observation = trial.observation

        if world.energy < 30.0:
            low_energy_steps += 1

        preferred = np.flatnonzero(
            (observation[:4] == 1)
            & (observation[4:8] == 0)
        )

        if trial.greedy:

            action = ref.nav.greedy_action(
                observation,
                trial.rng
            )

        else:

            q = trial.weights @ trial.x

            p = softmax(q, temperature)

            action = int(
                trial.rng.choice(4, p=p)
            )

            entropy = -np.sum(
                p * np.log(p + 1e-12)
            )

            entropies.append(
                float(entropy)
            )

        actions.append(action)

        if len(preferred):

            visible += 1
            correct += int(
                action in preferred
            )

        else:

            no_food_steps += 1

        # Environment and physiological transition.

        tr = world.transition(action)

        reward = old.calculate_reward(
            "clipped", tr
        )

        if not len(preferred):

            no_food_collisions += int(
                tr["collision"]
            )

        visited.add(world.position)

        # Update the internal regulatory state
        # using the actual successor energy.

        regulator.update(world.energy)

        next_temperature = get_temperature(
            condition,
            regulator,
            t + 1,
            donor
        )

        if trial.adam is not None:

            trial.adam.recent_food = float(
                tr["ate"]
            )

            terminal = not tr["alive"]

            next_x = None

            # Integrate the next neural state
            # exactly once per transition.
            #
            # A surviving time truncation
            # is not treated as biological death.

            if tr["alive"] and (
                not tr["done"] or learning
            ):

                next_x = trial.adam.features(
                    tr["observation"],
                    world.energy
                )

            if learning:

                delta = learn(
                    trial.weights,
                    trial.x,
                    action,
                    reward,
                    next_x,
                    terminal,
                    next_temperature
                )

                absolute_td_errors.append(
                    abs(delta)
                )

            trial.x = next_x

        trial.observation = tr["observation"]

        temperature = next_temperature

        energies.append(world.energy)
        hunger_trace.append(regulator.hunger)
        temperatures.append(temperature)

    age = world.age - start_age

    assert len(actions) == age
    assert len(energies) == age + 1
    assert len(temperatures) == age + 1

    assert np.all(
        (np.array(hunger_trace) >= 0.0)
        & (np.array(hunger_trace) <= 1.0)
    )

    assert np.all(
        (np.array(temperatures) >= MIN_T - 1e-12)
        & (np.array(temperatures) <= MAX_T + 1e-12)
    )

    if trial.adam is not None and not learning:

        np.testing.assert_array_equal(
            start_weights,
            trial.weights
        )

    weight_change = (
        0.0 if start_weights is None
        else float(np.linalg.norm(
            trial.weights - start_weights
        ))
    )

    metrics = {

        "age": age,

        "survived": int(
            world.alive and age == steps
        ),

        "food": world.food_eaten - start_food,

        "collisions": (
            world.collisions - start_collisions
        ),

        "start_energy": start_energy,

        "end_energy": world.energy,

        "initial_hunger": initial_hunger,

        "mean_hunger": float(
            np.mean(hunger_trace[:-1])
        ),

        "mean_temperature": (
            np.nan if trial.greedy
            else float(np.mean(temperatures[:-1]))
        ),

        "mean_entropy": (
            float(np.mean(entropies))
            if entropies else np.nan
        ),

        "visible": visible,

        "correct": correct,

        "no_food_steps": no_food_steps,

        "no_food_collisions": no_food_collisions,

        "low_energy_steps": low_energy_steps,

        "unique_cells": len(visited),

        "weight_change": weight_change,

        "mean_absolute_td_error": (
            float(np.mean(absolute_td_errors))
            if absolute_td_errors else np.nan
        )
    }

    return {

        "metrics": metrics,

        "energy": np.array(energies),

        "hunger": np.array(hunger_trace),

        "temperature": np.array(temperatures),

        "entropy": np.array(entropies),

        "actions": np.array(actions)
    }


# ==========================================
# 6. IMPLEMENTATION AND REGRESSION TESTS
# ==========================================

def self_test():

    ref.self_test()

    # Verify hunger increases as energy falls.

    regulator = make_regulator(100.0)

    assert regulator.hunger == 0.0

    previous = regulator.hunger

    for _ in range(100):

        regulator.update(0.0)

        assert regulator.hunger >= previous

        previous = regulator.hunger

    assert regulator.hunger > 0.99

    assert np.isclose(
        regulator.hunger,
        1.0 - np.exp(-100 / HUNGER_TAU)
    )

    # Verify recovery after energy replenishment.

    for _ in range(100):

        regulator.update(100.0)

    assert regulator.hunger < 0.001

    # Verify that opposite regulatory laws
    # produce opposite temperature changes.

    regulator = make_regulator(20.0)

    assert (
        regulator.temperature()
        > regulator.temperature(reverse=True)
    )

    # Uniform action values must produce
    # uniform action distributions.

    for temperature in (MIN_T, FIXED_T, MAX_T):

        np.testing.assert_allclose(
            softmax(np.zeros(4), temperature),
            np.full(4, 0.25)
        )

    # Verify stress actually changes food energy,
    # rather than merely changing a label.

    world = old.DevelopmentalWorld(
        seed=42,
        juvenile_steps=0
    )

    world.FOOD_ENERGY = 12.0

    world.energy = 60.0

    available = np.flatnonzero(
        world.observe()[4:8] == 0
    )

    assert len(available) > 0

    action = int(available[0])

    dr, dc = world.DIRECTIONS[action]

    target = (
        world.position[0] + dr,
        world.position[1] + dc
    )

    world.food.clear()
    world.food.add(target)

    tr = world.transition(action)

    assert tr["ate"]
    assert not tr["collision"]

    assert np.isclose(
        world.energy,
        71.0
    )

    # Confirm reward normalization remains 18.

    assert np.isclose(
        old.calculate_reward("clipped", tr),
        11.0 / 18.0
    )

    # Regression test against EDEN-0005C:
    # fixed temperature must reproduce the
    # validated learner's behaviour.

    reference = Trial(
        seed=42,
        world_seed=47000,
        juvenile_steps=JUVENILE
    )

    candidate = deepcopy(reference)

    original_result = reference.advance(
        30,
        "softmax",
        True
    )

    new_result = run_adult(
        candidate,
        make_regulator(candidate.world.energy),
        condition="fixed",
        steps=30,
        learning=True
    )

    np.testing.assert_allclose(
        reference.weights,
        candidate.weights,
        atol=1e-12,
        rtol=1e-12
    )

    np.testing.assert_array_equal(
        original_result["energy_history"],
        new_result["energy"]
    )

    np.testing.assert_allclose(
        reference.x,
        candidate.x
    )

    assert (
        reference.world.position
        == candidate.world.position
    )

    assert (
        reference.world.food
        == candidate.world.food
    )

    assert (
        reference.rng.bit_generator.state
        == candidate.rng.bit_generator.state
    )

    print(
        "Hunger dynamics, metabolic stress "
        "and EDEN regression checks passed."
    )


# ==========================================
# 7. DATA STORAGE
# ==========================================

def record(
    environment,
    condition,
    seed,
    world_seed,
    result,
    donor_world=-1
):

    ROWS.append({

        "environment": environment,

        "condition": condition,

        "seed": seed,

        "world_seed": world_seed,

        "donor_world": donor_world,

        **result["metrics"]
    })


def save_trajectory(
    environment,
    condition,
    seed,
    world_seed,
    result,
    weights
):

    path = RESULTS / (
        f"{environment}_{condition}_"
        f"{seed}_{world_seed}.npz"
    )

    np.savez_compressed(

        path,

        energy=result["energy"],

        hunger=result["hunger"],

        temperature=result["temperature"],

        entropy=result["entropy"],

        actions=result["actions"],

        final_weights=weights
    )


# ==========================================
# 8. MATCHED DEVELOPMENTAL EXPERIMENT
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== BRAIN SEED {seed} ===",
            flush=True
        )

        juveniles = {}
        untrained_juveniles = {}

        regulators = {}
        untrained_regulators = {}

        # Every learned adult condition shares
        # the same completed juvenile history.

        for world_seed in WORLD_SEEDS:

            juvenile = Trial(
                seed,
                world_seed,
                JUVENILE
            )

            history = juvenile.advance(
                JUVENILE,
                "softmax",
                True
            )

            assert juvenile.world.alive

            assert (
                juvenile.world.age == JUVENILE
            )

            juveniles[world_seed] = juvenile

            regulators[world_seed] = (
                reconstruct_hunger(
                    history["energy_history"]
                )
            )

            # Matched developmental opportunity,
            # without learning or acquired knowledge.

            untrained = Trial(
                seed,
                world_seed,
                JUVENILE
            )

            control_history = untrained.advance(
                JUVENILE,
                "softmax",
                False
            )

            assert untrained.world.alive

            untrained_juveniles[world_seed] = (
                untrained
            )

            untrained_regulators[world_seed] = (
                reconstruct_hunger(
                    control_history["energy_history"]
                )
            )

        for environment, food_energy in (
            ENVIRONMENTS.items()
        ):

            print(
                f"\n--- {environment.upper()} ---",
                flush=True
            )

            donor_schedules = {}

            # First run the closed-loop hunger
            # condition to obtain donor schedules.

            for world_seed in WORLD_SEEDS:

                trial = deepcopy(
                    juveniles[world_seed]
                )

                regulator = deepcopy(
                    regulators[world_seed]
                )

                trial.world.FOOD_ENERGY = (
                    food_energy
                )

                result = run_adult(
                    trial,
                    regulator,
                    "hunger",
                    learning=True
                )

                donor_schedules[world_seed] = (
                    result["temperature"].copy()
                )

                record(
                    environment,
                    "hunger",
                    seed,
                    world_seed,
                    result
                )

                save_trajectory(
                    environment,
                    "hunger",
                    seed,
                    world_seed,
                    result,
                    trial.weights
                )

            # Independent copies for the controls.

            for index, world_seed in enumerate(
                WORLD_SEEDS
            ):

                for condition in (
                    "fixed",
                    "reverse",
                    "yoked",
                    "untrained",
                    "greedy"
                ):

                    donor = None
                    donor_world = -1

                    learning = condition not in (
                        "untrained",
                        "greedy"
                    )

                    if condition == "greedy":

                        trial = Trial(
                            seed,
                            world_seed,
                            juvenile_steps=0,
                            greedy=True
                        )

                        regulator = make_regulator(
                            trial.world.energy
                        )

                    elif condition == "untrained":

                        trial = deepcopy(
                            untrained_juveniles[
                                world_seed
                            ]
                        )

                        regulator = deepcopy(
                            untrained_regulators[
                                world_seed
                            ]
                        )

                    else:

                        trial = deepcopy(
                            juveniles[world_seed]
                        )

                        regulator = deepcopy(
                            regulators[world_seed]
                        )

                        np.testing.assert_array_equal(
                            trial.weights,
                            juveniles[world_seed].weights
                        )

                        np.testing.assert_array_equal(
                            trial.x,
                            juveniles[world_seed].x
                        )

                        assert (
                            trial.world.energy
                            == juveniles[
                                world_seed
                            ].world.energy
                        )

                        assert not np.shares_memory(
                            trial.weights,
                            juveniles[world_seed].weights
                        )

                    if condition == "yoked":

                        # Predetermined cyclic pairing
                        # with a DIFFERENT world.

                        donor_world = WORLD_SEEDS[
                            (index + 1)
                            % len(WORLD_SEEDS)
                        ]

                        assert donor_world != world_seed

                        donor = donor_schedules[
                            donor_world
                        ]

                    trial.world.FOOD_ENERGY = (
                        food_energy
                    )

                    result = run_adult(
                        trial,
                        regulator,
                        condition,
                        learning=learning,
                        donor=donor
                    )

                    record(
                        environment,
                        condition,
                        seed,
                        world_seed,
                        result,
                        donor_world
                    )

                    if condition in (
                        "fixed",
                        "reverse",
                        "yoked"
                    ):

                        save_trajectory(
                            environment,
                            condition,
                            seed,
                            world_seed,
                            result,
                            trial.weights
                        )

                print(
                    f"World {world_seed}: completed",
                    flush=True
                )


# ==========================================
# 9. AGGREGATE METRICS
# ==========================================

def ratio(rows, numerator, denominator):

    n = sum(
        r[numerator] for r in rows
    )

    d = sum(
        r[denominator] for r in rows
    )

    return n / d if d else np.nan


def mean(rows, metric):

    return float(np.mean([
        r[metric] for r in rows
    ]))


def aggregate(rows):

    return {

        "mean_age": mean(rows, "age"),

        "survival": mean(rows, "survived"),

        "food_per100": (
            100 * ratio(rows, "food", "age")
        ),

        "collisions_per100": (
            100 * ratio(
                rows, "collisions", "age"
            )
        ),

        "food_direction_accuracy": ratio(
            rows, "correct", "visible"
        ),

        "no_food_collision_rate": ratio(
            rows,
            "no_food_collisions",
            "no_food_steps"
        ),

        "low_energy_fraction": ratio(
            rows,
            "low_energy_steps",
            "age"
        ),

        "mean_start_energy": mean(
            rows, "start_energy"
        ),

        "mean_final_energy": mean(
            rows, "end_energy"
        ),

        "mean_hunger": mean(
            rows, "mean_hunger"
        ),

        "mean_temperature": mean(
            rows, "mean_temperature"
        ),

        "mean_entropy": mean(
            rows, "mean_entropy"
        ),

        "mean_unique_cells": mean(
            rows, "unique_cells"
        ),

        "mean_weight_change": mean(
            rows, "weight_change"
        ),

        "mean_absolute_td_error": mean(
            rows, "mean_absolute_td_error"
        )
    }


# ==========================================
# 10. PAIRED ANALYSIS
# ==========================================

def paired(environment, candidate, control):

    def select(name):

        return {

            (r["seed"], r["world_seed"]): r

            for r in ROWS

            if r["environment"] == environment

            and r["condition"] == name
        }

    a = select(candidate)
    b = select(control)

    assert a.keys() == b.keys()

    keys = sorted(a.keys())

    d = np.array([

        a[k]["age"] - b[k]["age"]

        for k in keys
    ])

    survival_diff = np.mean([

        a[k]["survived"] - b[k]["survived"]

        for k in keys
    ])

    by_seed = {}

    for seed in SEEDS:

        by_seed[seed] = float(np.mean([

            a[k]["age"] - b[k]["age"]

            for k in keys

            if k[0] == seed
        ]))

    print(
        f"\n{environment}: "
        f"{candidate} vs {control}"
    )

    print("Pairs:", len(keys))

    print(
        "Mean age difference:",
        round(float(d.mean()), 4)
    )

    print(
        "Survival difference:",
        f"{100 * survival_diff:+.2f} pp"
    )

    print(
        "Wins / ties / losses:",

        int((d > 0).sum()),

        int((d == 0).sum()),

        int((d < 0).sum())
    )

    print(
        "Mean age difference by seed:",
        by_seed
    )


# ==========================================
# 11. EXPORT AND VISUALIZATION
# ==========================================

def write_csv(path, rows):

    with open(
        path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize():

    expected_rows = (
        len(SEEDS)
        * len(WORLD_SEEDS)
        * len(ENVIRONMENTS)
        * len(CONDITIONS)
    )

    assert len(ROWS) == expected_rows

    keys = {

        (
            r["environment"],
            r["condition"],
            r["seed"],
            r["world_seed"]
        )

        for r in ROWS
    }

    assert len(keys) == expected_rows

    write_csv(
        RESULTS / "lifetimes.csv",
        ROWS
    )

    summary = []

    print("\n=== AGGREGATE RESULTS ===")

    for environment in ENVIRONMENTS:

        for condition in CONDITIONS:

            rows = [

                r for r in ROWS

                if r["environment"] == environment

                and r["condition"] == condition
            ]

            m = aggregate(rows)

            summary.append({

                "environment": environment,

                "condition": condition,

                "individuals": len(rows),

                **m
            })

            print(
                f"\n{environment} | {condition}"
            )

            for metric, value in m.items():

                print(
                    metric,
                    round(value, 5)
                )

    write_csv(
        RESULTS / "summary.csv",
        summary
    )

    print("\n=== PAIRED ANALYSIS ===")

    for environment in ENVIRONMENTS:

        for candidate, control in (

            ("fixed", "untrained"),

            ("hunger", "fixed"),

            ("hunger", "yoked"),

            ("hunger", "reverse"),

            ("reverse", "fixed"),

            ("yoked", "fixed")
        ):

            paired(
                environment,
                candidate,
                control
            )

    # Compare adult survival between environments.

    x = np.arange(len(CONDITIONS))

    plt.figure(figsize=(10, 5))

    for i, environment in enumerate(
        ENVIRONMENTS
    ):

        values = [

            100 * next(

                r["survival"]

                for r in summary

                if r["environment"] == environment

                and r["condition"] == condition
            )

            for condition in CONDITIONS
        ]

        plt.bar(
            x + (i - 0.5) * 0.4,
            values,
            width=0.4,
            label=environment
        )

    plt.xticks(
        x,
        CONDITIONS,
        rotation=15
    )

    plt.ylabel("Adult survival (%)")
    plt.ylim(0, 105)

    plt.title(
        "INSTINCT-0001 — Internal Regulation"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "adult_survival.png",
        dpi=150
    )

    plt.close()

    # Predetermined example:
    # no post-hoc selection of a successful trial.

    path = RESULTS / (
        "stress_hunger_42_47000.npz"
    )

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        energy = data["energy"]
        hunger = data["hunger"]
        temperature = data["temperature"]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 7),
        sharex=True
    )

    axes[0].plot(energy)
    axes[0].set_ylabel("Energy")
    axes[0].set_ylim(0, 105)

    axes[1].plot(hunger)
    axes[1].set_ylabel("Hunger")
    axes[1].set_ylim(0, 1.05)

    axes[2].plot(temperature)
    axes[2].set_ylabel("Temperature")
    axes[2].set_ylim(0, 0.16)
    axes[2].set_xlabel("Adult step")

    fig.suptitle(
        "Internal Regulatory Dynamics"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "regulatory_dynamics.png",
        dpi=150
    )

    plt.close(fig)


# ==========================================
# 12. REPRODUCIBILITY CONFIGURATION
# ==========================================

def save_config():

    config = {

        "experiment": "INSTINCT-0001",

        "brain_seeds": SEEDS,

        "world_seeds": WORLD_SEEDS,

        "juvenile_steps": JUVENILE,

        "adult_steps": ADULT,

        "learning_rate": ALPHA,

        "discount": GAMMA,

        "fixed_temperature": FIXED_T,

        "hunger_tau": HUNGER_TAU,

        "minimum_temperature": MIN_T,

        "maximum_temperature": MAX_T,

        "environments": ENVIRONMENTS,

        "conditions": CONDITIONS,

        "reward": "clipped_energy_change",

        "reference": "EDEN-0005C"
    }

    with open(
        Path(__file__).parent / "config.json",
        "w"
    ) as f:

        json.dump(
            config,
            f,
            indent=4
        )


# ==========================================
# 13. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== VALIDATION ===")

    self_test()

    save_config()

    experiment()

    summarize()

    print(
        "\nTotal evaluation records:",
        len(ROWS)
    )

    print(
        "Elapsed seconds:",
        time.perf_counter() - start
    )

    print("INSTINCT-0001 completed.")


if __name__ == "__main__":

    main()
