import numpy as np

from .adam import ADAM
from .refractory import RefractoryLIFNetwork


class ContinuousADAM:

    VERSION = "0.3-CONTINUOUS"

    def __init__(
        self,
        brain_seed=42,
        individual_seed=42,
        mode="hybrid",
        learning=True,
        trace_decay=0.8,
        reset_brain=False
    ):

        self.rng = np.random.default_rng(
            individual_seed
        )

        self.mode = mode
        self.learning = learning
        self.reset_brain = reset_brain

        self.dt = 1.0
        self.decision_ms = 20.0

        self.temperature = 0.30
        self.eta = 0.025

        self.trace_decay = trace_decay

        self.baseline = 0.0
        self.baseline_alpha = 0.02

        # 12 sensory features:
        # 9 external + 3 internal

        self.n_sensory = 12
        self.n_core = 24
        self.n_actions = 4

        self.recent_food = 0.0
        self.age = 0

        self.neural_steps = 0
        self.total_spikes = 0

        # Preserve the original ADAM core.

        if mode != "direct":

            original = ADAM(seed=brain_seed)

            core = original.core

            recurrent_weights = original.W[
                np.ix_(core, core)
            ].copy()

            self.network = RefractoryLIFNetwork(
                recurrent_weights,
                refractory_ms=5.0
            )

            self.network.v_threshold = (
                original.thresholds[core].copy()
            )

            self.input_weights = np.zeros(
                (self.n_core, self.n_sensory)
            )

            # Original external sensory connections
            self.input_weights[:, :9] = (
                original.W[
                    np.ix_(
                        core,
                        original.sensory
                    )
                ]
            )

            # New internal sensory connections
            brain_rng = np.random.default_rng(
                brain_seed + 7000
            )

            self.input_weights[:, 9:] = (
                brain_rng.uniform(
                    0.02, 0.12,
                    size=(self.n_core, 3)
                )
            )

        if mode == "direct":

            self.n_features = self.n_sensory

        elif mode == "recurrent":

            self.n_features = self.n_core

        elif mode == "hybrid":

            self.n_features = (
                self.n_sensory + self.n_core
            )

        else:

            raise ValueError("Unknown mode")

        # Initially uniform action preferences.
        self.W = np.zeros(
            (self.n_actions, self.n_features)
        )

        self.initial_weights = self.W.copy()

        self.eligibility = np.zeros_like(
            self.W
        )

    def perceive(self, observation, energy):

        fraction = np.clip(
            energy / 100.0, 0.0, 1.0
        )

        internal = np.array([
            fraction,
            float(fraction < 0.3),
            self.recent_food
        ])

        return np.concatenate([
            observation.astype(float),
            internal
        ])

    def neural_features(self, sensory):

        if self.reset_brain:
            self.network.reset()

        # Convert sensory activity into
        # sustained neural input currents.

        current = (
            0.05
            + 0.35 * (
                self.input_weights @ sensory
            )
        )

        steps = int(
            self.decision_ms / self.dt
        )

        counts = np.zeros(self.n_core)

        for _ in range(steps):

            _, spikes, _ = self.network.step(
                current, self.dt
            )

            counts += spikes

            self.neural_steps += self.n_core
            self.total_spikes += int(
                spikes.sum()
            )

        # Firing rate within decision window
        rates = (
            counts * 1000.0
            / self.decision_ms
        )

        features = np.clip(
            rates / 200.0,
            0.0, 1.0
        )

        norm = np.linalg.norm(features)

        if norm > 1e-12:
            features /= norm

        return features

    def features(self, observation, energy):

        sensory = self.perceive(
            observation, energy
        )

        norm = np.linalg.norm(sensory)

        direct = sensory / max(
            norm, 1e-12
        )

        if self.mode == "direct":
            return direct

        recurrent = self.neural_features(
            sensory
        )

        if self.mode == "recurrent":
            return recurrent

        # Preserve the direct pathway.
        # Recurrent activity contributes
        # additional contextual information.

        return np.concatenate([
            direct,
            0.5 * recurrent
        ])

    def act(self, observation, energy):

        x = self.features(
            observation, energy
        )

        logits = (
            self.W @ x
        ) / self.temperature

        logits -= logits.max()

        p = np.exp(logits)
        p /= p.sum()

        action = int(
            self.rng.choice(4, p=p)
        )

        selected = np.zeros(4)
        selected[action] = 1.0

        gradient = (
            np.outer(selected - p, x)
            / self.temperature
        )

        self.eligibility = (
            self.trace_decay
            * self.eligibility
            + gradient
        )

        return action, p

    def feedback(self, reward, ate_food):

        self.age += 1

        self.recent_food = float(ate_food)

        if not self.learning:
            return

        advantage = reward - self.baseline

        self.W = np.clip(
            self.W
            + self.eta
            * advantage
            * self.eligibility,
            -2.0, 2.0
        )

        self.baseline += (
            self.baseline_alpha
            * advantage
        )