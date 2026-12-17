
import numpy as np


class RecurrentLIFNetwork:

    def __init__(
        self,
        weights,
        v_rest=-70.0,
        v_reset=-70.0,
        v_threshold=-55.0,
        resistance=100.0,
        tau_m=20.0,
        tau_s=10.0
    ):
        self.W = np.array(weights, dtype=float)

        if (
            self.W.ndim != 2
            or self.W.shape[0] != self.W.shape[1]
            or self.W.shape[0] == 0
        ):
            raise ValueError(
                "Weight matrix must be nonempty and square"
            )

        if tau_m <= 0 or tau_s <= 0:
            raise ValueError("Time constants must be positive")

        self.n = self.W.shape[0]

        self.v_rest = v_rest
        self.v_reset = v_reset
        self.v_threshold = v_threshold
        self.resistance = resistance
        self.tau_m = tau_m
        self.tau_s = tau_s

        self.reset()

    def step(self, external_current, dt=0.1):

        if not 0 < dt <= self.tau_m:
            raise ValueError("Invalid time step")

        external_current = np.asarray(
            external_current, dtype=float
        )

        if external_current.shape != (self.n,):
            raise ValueError("Invalid current vector")

        # Combined stimulation
        total_current = external_current + self.J

        # Membrane dynamics
        dv_dt = (
            -(self.V - self.v_rest)
            + self.resistance * total_current
        ) / self.tau_m

        self.V += dt * dv_dt

        # Detect firing events
        self.S = (
            self.V >= self.v_threshold
        ).astype(int)

        # Reset firing neurons
        self.V[self.S == 1] = self.v_reset

        # Decay existing synaptic currents
        self.J *= np.exp(-dt / self.tau_s)

        # Distribute newly generated spikes
        self.J += self.W @ self.S

        self.time += dt

        return (
            self.V.copy(),
            self.S.copy(),
            self.J.copy()
        )

    def reset(self):
        self.V = np.full(
            self.n, self.v_rest, dtype=float
        )

        self.J = np.zeros(self.n)
        self.S = np.zeros(self.n, dtype=int)
        self.time = 0.0
