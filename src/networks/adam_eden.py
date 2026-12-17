
import numpy as np

from .adam_reward import RewardADAM


class EdenADAM(RewardADAM):

    VERSION = "0.2-EDEN"

    def __init__(self, seed=42):

        super().__init__(seed=seed)

        # Four movement neurons
        self.n_actions = 4

        self.W = self.rng.uniform(
            0.04,
            0.08,
            size=(4, self.n_inputs)
        )

        self.initial_weights = self.W.copy()

        # Signed environmental rewards
        self.baseline = 0.0

        self.eta = 0.02

        # Keep action neurons reasonably excitable
        self.bias = 0.12

    def act(
        self,
        pattern,
        explore=False,
        noise_std=0.06
    ):

        result = super().act(
            pattern,
            explore=explore,
            noise_std=noise_std
        )

        # Remove externally assigned abstention.
        # No action spike means no movement.
        if not result["decision_spiked"]:

            result["action"] = -1

        return result
