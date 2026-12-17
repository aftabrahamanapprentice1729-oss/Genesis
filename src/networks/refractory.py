
import numpy as np

from .recurrent import RecurrentLIFNetwork


class RefractoryLIFNetwork(RecurrentLIFNetwork):

    def __init__(
        self,
        weights,
        refractory_ms=2.0,
        **kwargs
    ):
        if refractory_ms < 0:
            raise ValueError(
                "Refractory period cannot be negative"
            )

        self.refractory_ms = refractory_ms

        super().__init__(weights, **kwargs)

    def reset(self):
        super().reset()

        self.remaining = np.zeros(
            self.n, dtype=float
        )

    def ignite(self, neuron_index=0):

        if not 0 <= neuron_index < self.n:
            raise IndexError("Invalid neuron index")

        if self.time != 0:
            raise RuntimeError(
                "Ignition is allowed only at time zero"
            )

        if np.any(self.S) or np.any(self.J):
            raise RuntimeError(
                "Network has already been stimulated"
            )

        # Exactly one forced initial spike
        self.S = np.zeros(
            self.n, dtype=int
        )

        self.S[neuron_index] = 1

        # Deliver its synaptic consequences
        self.J += self.W @ self.S

        # Reset the firing neuron
        self.V[neuron_index] = self.v_reset

        self.remaining[neuron_index] = (
            self.refractory_ms
        )

    def step(self, external_current, dt=0.1):

        if not 0 < dt <= self.tau_m:
            raise ValueError("Invalid time step")

        external_current = np.asarray(
            external_current,
            dtype=float
        )

        if external_current.shape != (self.n,):
            raise ValueError(
                "Invalid current vector"
            )

        # Identify neurons currently allowed to fire
        active = self.remaining <= 1e-10

        total_current = external_current + self.J

        dv_dt = (
            -(self.V - self.v_rest)
            + self.resistance * total_current
        ) / self.tau_m

        # Only non-refractory neurons integrate
        self.V[active] += dt * dv_dt[active]

        # Clamp refractory neurons
        self.V[~active] = self.v_reset

        # Detect spikes
        self.S = (
            active
            & (self.V >= self.v_threshold)
        ).astype(int)

        fired = self.S == 1

        # Advance refractory timers
        self.remaining = np.maximum(
            0.0,
            self.remaining - dt
        )

        # Reset newly firing neurons
        self.V[fired] = self.v_reset

        self.remaining[fired] = (
            self.refractory_ms
        )

        # Synapses evolve even during refractoriness
        self.J *= np.exp(-dt / self.tau_s)

        self.J += self.W @ self.S

        self.time += dt

        return (
            self.V.copy(),
            self.S.copy(),
            self.J.copy()
        )
