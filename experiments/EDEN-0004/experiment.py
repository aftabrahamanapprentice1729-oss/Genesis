
from pathlib import Path
import sys
import csv
import time

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.environment.eden import Eden
from src.networks.adam_continuous import ContinuousADAM


RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44]

TRAIN_EPISODES = 900
CHECKPOINTS = (0, 300, 900)

TRAIN_MAPS = range(10000, 10900)

# Previously used evaluation environments
LEGACY_MAPS = range(90000, 90060)

# New evaluation environments
FRESH_MAPS = range(91000, 91060)

MAX_STEPS = 30

ALPHA = 0.1
GAMMA = 0.95

CONDITIONS = {
    "table_q": ("table", "q"),
    "table_expected": ("table", "expected"),
    "direct": ("direct", "expected"),
    "recurrent": ("recurrent", "expected"),
    "hybrid": ("hybrid", "expected"),
    "hybrid_exact": ("hybrid_exact", "expected")
}


# ==========================================
# 1. MATHEMATICAL UTILITIES
# ==========================================

def normalize(x):

    x = np.asarray(x, dtype=float)

    norm = np.linalg.norm(x)

    return x / max(norm, 1e-12)


def epsilon_policy(q, epsilon):

    q = np.asarray(q, dtype=float)

    best = np.flatnonzero(q == q.max())

    p = np.full(
        len(q),
        epsilon / len(q)
    )

    p[best] += (
        (1.0 - epsilon) / len(best)
    )

    return p


def td_update(
    W, x, action, reward,
    next_x, done, epsilon, rule
):

    current_q = float(W[action] @ x)

    future = 0.0

    if not done:

        next_q = W @ next_x

        if rule == "q":

            future = float(next_q.max())

        elif rule == "expected":

            probabilities = epsilon_policy(
                next_q, epsilon
            )

            future = float(
                probabilities @ next_q
            )

        else:

            raise ValueError(rule)

    delta = (
        reward + GAMMA * future - current_q
    )

    scale = max(
        1.0,
        float(x @ x)
    )

    W[action] += (
        ALPHA * delta * x / scale
    )

    if not np.all(np.isfinite(W)):

        raise FloatingPointError(
            "Non-finite action weights"
        )

    if np.abs(W).max() > 10000:

        raise FloatingPointError(
            "Possible learning divergence"
        )

    return delta


# ==========================================
# 2. VERIFY LEARNING MATHEMATICS
# ==========================================

def self_test():

    x = np.array([1.0, 0.0])
    y = np.array([0.0, 1.0])

    q = np.array([1., 2., 3., 4.])

    p = epsilon_policy(q, 0.2)

    assert np.isclose(p.sum(), 1.0)

    assert np.isclose(
        p @ q, 3.7
    )

    assert np.allclose(
        epsilon_policy(np.zeros(4), 0.2),
        np.full(4, 0.25)
    )

    for rule in ("q", "expected"):

        W = np.zeros((4, 2))

        W[:, 1] = q

        future = (
            4.0 if rule == "q" else 3.7
        )

        delta = td_update(
            W, x, 0, 0.2,
            y, False, 0.2, rule
        )

        assert np.isclose(
            delta, 0.2 + GAMMA * future
        )

        # Terminal transition must not
        # bootstrap from the next state.

        W[:] = 0.0
        W[:, 1] = 100.0

        delta = td_update(
            W, x, 0, 1.0,
            y, True, 0.0, rule
        )

        assert np.isclose(delta, 1.0)

        assert np.isclose(W[0, 0], 0.1)

        # Negative consequences must
        # decrease the selected value.

        W[:] = 0.0

        td_update(
            W, x, 1, -0.5,
            None, True, 0.0, rule
        )

        assert np.isclose(W[1, 0], -0.05)

        # Delayed reward propagation
        # State 0 -> State 1 -> Reward

        W[:] = 0.0

        for _ in range(200):

            td_update(
                W, x, 0, 0.0,
                y, False, 0.0, rule
            )

            td_update(
                W, y, 0, 1.0,
                None, True, 0.0, rule
            )

        assert np.allclose(
            [W[0] @ x, W[0] @ y],
            [GAMMA, 1.0],
            atol=1e-5
        )

    print("All mathematical checks passed.")


# ==========================================
# 3. ADAM LEARNING ARCHITECTURE
# ==========================================

class PredictiveADAM:

    def __init__(self, seed, mode, rule):

        self.seed = seed
        self.mode = mode
        self.rule = rule

        self.brain = None

        if mode in (
            "recurrent",
            "hybrid",
            "hybrid_exact"
        ):

            self.brain = ContinuousADAM(
                brain_seed=seed,
                individual_seed=seed,
                mode="recurrent",
                learning=False,
                reset_brain=False
            )

        if mode == "table":

            n_features = 512

        elif mode == "direct":

            n_features = 9

        elif mode == "recurrent":

            n_features = 25

        elif mode == "hybrid":

            n_features = 9 + 24

        elif mode == "hybrid_exact":

            n_features = 512 + 24

        else:

            raise ValueError(mode)

        self.W = np.zeros(
            (4, n_features),
            dtype=float
        )

    def reset_episode(self):

        # Reset once per independent episode.
        # Never reset between movements.

        if self.brain is not None:

            self.brain.network.reset()

    def features(self, observation,
                 ablate=False):

        observation = np.asarray(
            observation, dtype=float
        )

        assert observation.shape == (9,)

        assert np.all(
            (observation == 0)
            | (observation == 1)
        )

        # Preserve exact original observation.
        state = int(
            observation @ (2 ** np.arange(9))
        )

        if self.mode in (
            "table", "hybrid_exact"
        ):

            exact = np.zeros(512)
            exact[state] = 1.0

            if self.mode == "table":
                return exact

        direct = normalize(observation)

        if self.mode == "direct":

            return direct

        # EDEN-0001 has no physiological
        # inputs, so disable those channels.

        sensory = np.concatenate([
            observation,
            np.zeros(3)
        ])

        before = self.brain.neural_steps

        core = self.brain.neural_features(
            sensory
        )

        expected_steps = (
            self.brain.n_core
            * int(
                self.brain.decision_ms
                / self.brain.dt
            )
        )

        assert (
            self.brain.neural_steps - before
            == expected_steps
        )

        assert core.shape == (24,)

        assert np.all(np.isfinite(core))

        if ablate:

            core = np.zeros_like(core)

        if self.mode == "recurrent":

            # Constant feature permits a basic
            # action preference during silence.

            return np.concatenate([
                [0.25],
                core
            ])

        if self.mode == "hybrid":

            return np.concatenate([
                direct,
                0.5 * core
            ])

        return np.concatenate([
            exact,
            0.5 * core
        ])

    def act(self, x, epsilon, rng):

        p = epsilon_policy(
            self.W @ x,
            epsilon
        )

        return int(
            rng.choice(4, p=p)
        )

    def learn(
        self, x, action, reward,
        next_x, done, epsilon
    ):

        return td_update(
            self.W,
            x,
            action,
            reward,
            next_x,
            done,
            epsilon,
            self.rule
        )


# ==========================================
# 4. REPRESENTATION DIAGNOSTICS
# ==========================================

def representation_probe(seed):

    agent = PredictiveADAM(
        seed, "recurrent", "expected"
    )

    patterns = []

    for index in range(8):

        observation = np.zeros(9)
        observation[8] = 1.0
        observation[index] = 1.0

        patterns.append(observation)

    blank = np.zeros(9)
    blank[8] = 1.0
    patterns.append(blank)

    representations = []

    for observation in patterns:

        agent.reset_episode()

        x = agent.features(observation)

        # Exclude the constant readout feature.
        representations.append(x[1:])

    F = np.array(representations)

    # First four probes represent different
    # food directions.

    food_features = F[:4]

    similarities = []

    for i in range(4):

        for j in range(i + 1, 4):

            a = food_features[i]
            b = food_features[j]

            denominator = (
                np.linalg.norm(a)
                * np.linalg.norm(b)
            )

            if denominator > 1e-12:

                similarities.append(
                    float(
                        np.clip(
                            (a @ b) / denominator,
                            -1.0, 1.0
                        )
                    )
                )

    silent = int(
        np.sum(
            np.linalg.norm(F, axis=1) < 1e-12
        )
    )

    unique = len(
        np.unique(
            np.round(F, 8),
            axis=0
        )
    )

    similarity = (
        float(np.mean(similarities))
        if similarities
        else np.nan
    )

    print(
        f"Seed {seed} | "
        f"Unique responses: {unique}/9 | "
        f"Silent probes: {silent}/9 | "
        f"Food-direction cosine: "
        f"{similarity:.4f}"
    )

    np.savez_compressed(
        RESULTS / f"representation_{seed}.npz",
        observations=np.array(patterns),
        features=F,
        food_cosine=np.array(similarities)
    )


# ==========================================
# 5. ORIGINAL EDEN ENVIRONMENT
# ==========================================

def greedy_action(observation, rng):

    observation = np.asarray(observation)

    preferred = np.flatnonzero(
        (observation[:4] == 1)
        & (observation[4:8] == 0)
    )

    if len(preferred):

        return int(rng.choice(preferred))

    available = np.flatnonzero(
        observation[4:8] == 0
    )

    if len(available):

        return int(rng.choice(available))

    return int(rng.integers(4))


def episode(
    agent, map_seed, rng,
    training=False, epsilon=0.0,
    baseline=None, ablate=False
):

    world = Eden(max_steps=MAX_STEPS)

    observation = world.reset(int(map_seed))

    total_reward = 0.0
    collisions = 0

    if agent is not None:

        agent.reset_episode()

        x = agent.features(
            observation,
            ablate=ablate
        )

    while not world.done:

        if baseline == "random":

            action = int(rng.integers(4))

        elif baseline == "greedy":

            action = greedy_action(
                observation, rng
            )

        else:

            action = agent.act(
                x, epsilon, rng
            )

        assert action in range(4)

        next_observation, reward, done = (
            world.step(action)
        )

        total_reward += reward

        collisions += int(
            np.isclose(reward, -0.5)
        )

        if agent is not None:

            # Compute the next representation
            # exactly once per transition.

            next_x = (
                None if done
                else agent.features(
                    next_observation,
                    ablate=ablate
                )
            )

            if training:

                agent.learn(
                    x,
                    action,
                    reward,
                    next_x,
                    done,
                    epsilon
                )

            x = next_x

        observation = next_observation

    return [
        int(world.success),
        total_reward,
        world.steps,
        collisions
    ]


# ==========================================
# 6. FROZEN EVALUATION
# ==========================================

evaluation_rows = []


def evaluate(
    name, agent, seed, checkpoint,
    split, maps, baseline=None,
    ablate=False
):

    weights_before = (
        None if agent is None
        else agent.W.copy()
    )

    results = []

    for map_seed in maps:

        # Evaluation randomness is separate
        # from training randomness.

        rng = np.random.default_rng(
            seed * 100000 + int(map_seed)
        )

        result = episode(
            agent,
            map_seed,
            rng,
            training=False,
            epsilon=0.0,
            baseline=baseline,
            ablate=ablate
        )

        results.append(result)

        evaluation_rows.append([
            name,
            seed,
            checkpoint,
            split,
            map_seed,
            *result
        ])

    if agent is not None:

        assert np.array_equal(
            weights_before, agent.W
        ), "Evaluation modified weights"

    return np.mean(
        np.array(results, dtype=float),
        axis=0
    )


# ==========================================
# 7. TRAINING
# ==========================================

def run_condition(name, seed):

    mode, rule = CONDITIONS[name]

    agent = PredictiveADAM(
        seed, mode, rule
    )

    rng = np.random.default_rng(seed)

    training_history = []

    initial = evaluate(
        name, agent, seed, 0,
        "legacy", LEGACY_MAPS
    )

    print(
        f"Initial success: {initial[0]:.2%}",
        flush=True
    )

    for index, map_seed in enumerate(
        TRAIN_MAPS
    ):

        # Original EDEN-0001 exploration
        # schedule over the first 300 episodes.

        progress = min(
            index / 299.0, 1.0
        )

        epsilon = (
            0.8 * (1.0 - progress)
            + 0.05
        )

        result = episode(
            agent,
            map_seed,
            rng,
            training=True,
            epsilon=epsilon
        )

        training_history.append(result)

        count = index + 1

        if count % 100 == 0:

            recent = np.array(
                training_history[-100:]
            )

            print(
                f"Episode {count:4d} | "
                f"Training success: "
                f"{recent[:, 0].mean():.2%} | "
                f"Reward: "
                f"{recent[:, 1].mean():.3f}",
                flush=True
            )

        if count in CHECKPOINTS:

            metrics = evaluate(
                name,
                agent,
                seed,
                count,
                "legacy",
                LEGACY_MAPS
            )

            print(
                f"Frozen evaluation at {count}: "
                f"{metrics[0]:.2%}",
                flush=True
            )

    fresh = evaluate(
        name,
        agent,
        seed,
        TRAIN_EPISODES,
        "fresh",
        FRESH_MAPS
    )

    print(
        f"FINAL FRESH SUCCESS: {fresh[0]:.2%}"
    )

    print(
        f"Final mean reward: {fresh[1]:.4f}"
    )

    print(
        f"Final mean collisions: {fresh[3]:.4f}"
    )

    if mode in ("hybrid", "hybrid_exact"):

        ablated = evaluate(
            name + "_ablated",
            agent,
            seed,
            TRAIN_EPISODES,
            "fresh",
            FRESH_MAPS,
            ablate=True
        )

        print(
            f"Recurrent contribution disabled: "
            f"{ablated[0]:.2%}"
        )

    checkpoint = {

        "weights": agent.W,

        "training_history": np.array(
            training_history
        ),

        "brain_seed": seed,

        "mode": mode,

        "rule": rule,

        "alpha": ALPHA,

        "gamma": GAMMA
    }

    if agent.brain is not None:

        checkpoint.update({

            "core_weights":
                agent.brain.network.W,

            "core_thresholds":
                agent.brain.network.v_threshold,

            "input_weights":
                agent.brain.input_weights,

            "dt":
                agent.brain.dt,

            "decision_ms":
                agent.brain.decision_ms
        })

    np.savez_compressed(
        RESULTS / f"{name}_{seed}.npz",
        **checkpoint
    )


# ==========================================
# 8. RESULT AGGREGATION
# ==========================================

def summarize(name, checkpoint, split):

    per_seed = []

    for seed in SEEDS:

        values = [

            row[5:]

            for row in evaluation_rows

            if row[0] == name
            and row[1] == seed
            and row[2] == checkpoint
            and row[3] == split
        ]

        if values:

            per_seed.append(
                np.mean(
                    np.array(values, dtype=float),
                    axis=0
                )
            )

    if not per_seed:

        return None

    values = np.array(per_seed)

    return (
        values.mean(axis=0),
        values.std(axis=0),
        values[:, 0]
    )


def main():

    start = time.perf_counter()

    print("\n=== MATHEMATICAL VALIDATION ===")

    self_test()

    print("\n=== REPRESENTATION DIAGNOSTICS ===")

    for seed in SEEDS:

        representation_probe(seed)

    print("\n=== ENVIRONMENT CONTROLS ===")

    for name in ("random", "greedy"):

        for seed in SEEDS:

            for split, maps in (
                ("legacy", LEGACY_MAPS),
                ("fresh", FRESH_MAPS)
            ):

                metrics = evaluate(
                    name,
                    None,
                    seed,
                    TRAIN_EPISODES,
                    split,
                    maps,
                    baseline=name
                )

                print(
                    f"{name} | "
                    f"Seed {seed} | "
                    f"{split}: {metrics[0]:.2%}"
                )

    for name in CONDITIONS:

        for seed in SEEDS:

            print(
                f"\n=== {name.upper()} "
                f"| SEED {seed} ===",
                flush=True
            )

            run_condition(name, seed)

    with open(
        RESULTS / "evaluations.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "condition",
            "seed",
            "checkpoint",
            "split",
            "world_seed",
            "success",
            "reward",
            "steps",
            "collisions"
        ])

        writer.writerows(evaluation_rows)

    names = [
        "random",
        "greedy",
        *CONDITIONS,
        "hybrid_ablated",
        "hybrid_exact_ablated"
    ]

    summary_rows = []

    print("\n=== FINAL FRESH EVALUATION ===")

    for name in names:

        result = summarize(
            name,
            TRAIN_EPISODES,
            "fresh"
        )

        if result is None:
            continue

        mean, std, seed_success = result

        print(
            f"\n{name}"
        )

        print(
            f"Success: "
            f"{mean[0]:.2%} "
            f"+/- {std[0]:.2%}"
        )

        print(
            "Per-seed success:",
            seed_success
        )

        print("Mean reward:", mean[1])
        print("Mean steps:", mean[2])
        print("Mean collisions:", mean[3])

        summary_rows.append([
            name,
            *mean,
            std[0],
            *seed_success
        ])

    with open(
        RESULTS / "summary.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "condition",
            "success",
            "reward",
            "steps",
            "collisions",
            "success_seed_std",
            "seed42_success",
            "seed43_success",
            "seed44_success"
        ])

        writer.writerows(summary_rows)

    plt.figure(figsize=(11, 6))

    for name in CONDITIONS:

        values = []

        for count in CHECKPOINTS:

            mean, _, _ = summarize(
                name, count, "legacy"
            )

            values.append(mean[0] * 100)

        plt.plot(
            CHECKPOINTS,
            values,
            marker="o",
            label=name
        )

    plt.xlabel("Training episodes")
    plt.ylabel("Frozen success (%)")
    plt.title("EDEN-0004 — Learning Recovery")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "learning_curves.png",
        dpi=150
    )

    plt.close()

    print(
        "\nElapsed seconds:",
        time.perf_counter() - start
    )

    print("EDEN-0004 completed.")


if __name__ == "__main__":
    main()
