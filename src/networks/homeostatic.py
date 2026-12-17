
import numpy as np

from .refractory import RefractoryLIFNetwork


class HomeostaticNetwork(RefractoryLIFNetwork):

    def __init__(
        self,
        weights,
        target_rate=100.0,
        tau_rate=200.0,
        eta=0.0002,
        **kwargs
    ):
        self.target_rate = target_rate
        self.tau_rate = tau_rate
        self.eta = eta

        super().__init__(weights, **kwargs)

        self.initial_threshold = float(
            self.v_threshold
        )

        self.v_threshold = np.full(
            self.n, self.initial_threshold
        )

        self.rate = np.zeros(self.n)

    def reset(self):
        super().reset()

        self.rate = np.zeros(self.n)

        if hasattr(self, "initial_threshold"):
            self.v_threshold = np.full(
                self.n, self.initial_threshold
            )

    def step(self, external_current, dt=0.1):

        # Existing membrane and synaptic dynamics
        v, s, j = super().step(
            external_current, dt
        )

        # Estimate recent firing rate
        a = np.exp(-dt / self.tau_rate)

        self.rate = (
            a * self.rate
            + (1 - a) * s * 1000 / dt
        )

        # Calculate homeostatic error
        error = self.rate - self.target_rate

        # Adapt firing thresholds
        self.v_threshold += (
            self.eta * dt * error
        )

        # Constrain threshold values
        self.v_threshold = np.clip(
            self.v_threshold,
            -65.0,
            -40.0
        )

        return v, s, j
