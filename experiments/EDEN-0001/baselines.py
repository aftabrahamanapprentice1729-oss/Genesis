
from pathlib import Path
import sys
import csv

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.environment.eden import Eden

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44]

TRAIN_MAPS = range(10000, 10300)
TEST_MAPS = range(90000, 90060)


class QAgent:

    def __init__(self, seed):

        self.rng = np.random.default_rng(seed)

        # 9 binary sensors = 512 possible observations
        self.Q = np.zeros((512, 4))

        self.alpha = 0.1
        self.gamma = 0.95

    def encode(self, observation):

        return sum(
            int(v) * (2 ** i)
            for i, v in enumerate(observation)
        )

    def act(self, observation, epsilon=0.0):

        state = self.encode(observation)

        if self.rng.random() < epsilon:

            return int(self.rng.integers(4))

        values = self.Q[state]

        best = np.flatnonzero(
            values == values.max()
        )

        return int(self.rng.choice(best))

    def learn(self, obs, action, reward, nxt, done):

        s = self.encode(obs)
        ns = self.encode(nxt)

        future = (
            0.0 if done
            else self.gamma * self.Q[ns].max()
        )

        error = (
            reward + future - self.Q[s, action]
        )

        self.Q[s, action] += self.alpha * error


def greedy_action(observation, rng):

    food_direction = observation[:4]
    blocked = observation[4:8]

    preferred = np.flatnonzero(
        (food_direction == 1) & (blocked == 0)
    )

    if len(preferred):
        return int(rng.choice(preferred))

    available = np.flatnonzero(blocked == 0)

    if len(available):
        return int(rng.choice(available))

    return int(rng.integers(4))


def episode(mode, agent, seed, rng,
            training=False, epsilon=0.0):

    world = Eden(max_steps=30)
    observation = world.reset(int(seed))

    total_reward = 0.0
    collisions = 0

    while not world.done:

        if mode == "q_learning":

            action = agent.act(
                observation, epsilon
            )

        else:

            action = greedy_action(
                observation, rng
            )

        nxt, reward, done = world.step(action)

        if training and mode == "q_learning":

            agent.learn(
                observation,
                action,
                reward,
                nxt,
                done
            )

        total_reward += reward
        collisions += int(reward == -0.5)

        observation = nxt

    return [
        float(world.success),
        total_reward,
        world.steps,
        collisions
    ]


summary = []

for mode in ["q_learning", "greedy"]:

    for seed in SEEDS:

        rng = np.random.default_rng(seed)
        agent = QAgent(seed)

        if mode == "q_learning":

            history = []

            for i, map_seed in enumerate(TRAIN_MAPS):

                epsilon = (
                    0.8 * (1 - i / 299) + 0.05
                )

                result = episode(
                    mode, agent, map_seed, rng,
                    training=True,
                    epsilon=epsilon
                )

                history.append(result[0])

            print(
                f"\nTraining success, seed {seed}:",
                np.mean(history[-50:])
            )

        results = np.array([
            episode(mode, agent, s, rng)
            for s in TEST_MAPS
        ])

        metrics = results.mean(axis=0)

        print(f"\n{mode} | Seed {seed}")
        print("Unseen success:", metrics[0])
        print("Mean reward:", metrics[1])
        print("Mean steps:", metrics[2])
        print("Mean collisions:", metrics[3])

        summary.append([
            mode, seed, *metrics
        ])

        if mode == "q_learning":

            np.save(
                RESULTS / f"q_table_{seed}.npy",
                agent.Q
            )


with open(
    RESULTS / "conventional_baselines.csv",
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "seed",
        "unseen_success",
        "mean_reward",
        "mean_steps",
        "mean_collisions"
    ])

    writer.writerows(summary)


print("\n=== BASELINE AGGREGATES ===")

for mode in ["q_learning", "greedy"]:

    values = np.array([
        row[2:]
        for row in summary
        if row[0] == mode
    ])

    print(f"\n{mode}")

    for i, metric in enumerate([
        "Success",
        "Reward",
        "Steps",
        "Collisions"
    ]):

        print(
            f"{metric}: "
            f"{values[:, i].mean():.4f} "
            f"+/- {values[:, i].std():.4f}"
        )

print("\nBaselines completed.")
