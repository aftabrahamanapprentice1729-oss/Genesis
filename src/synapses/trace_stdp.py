
import numpy as np


class TraceSTDP:

    def __init__(
        self,
        weights,
        mask,
        a_plus=0.020,
        a_minus=0.022,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=1.2
    ):
        self.W = np.array(weights, dtype=float)
        self.mask = np.array(mask, dtype=bool)

        self.n = len(self.W)

        self.a_plus = a_plus
        self.a_minus = a_minus

        self.tau_plus = tau_plus
        self.tau_minus = tau_minus

        self.w_min = w_min
        self.w_max = w_max

        self.pre = np.zeros(self.n)
        self.post = np.zeros(self.n)

    def update(self, spikes, dt, learning=True):

        spikes = np.asarray(spikes, dtype=float)

        # Decay existing spike history
        self.pre *= np.exp(-dt / self.tau_plus)
        self.post *= np.exp(-dt / self.tau_minus)

        # Calculate weight changes
        potentiation = self.a_plus * np.outer(
            spikes, self.pre
        )

        depression = self.a_minus * np.outer(
            self.post, spikes
        )

        dw = potentiation - depression

        if learning:

            self.W[self.mask] = np.clip(
                self.W[self.mask] + dw[self.mask],
                self.w_min,
                self.w_max
            )

        # Record current spikes after weight update
        self.pre += spikes
        self.post += spikes

        return self.W.copy()

    def reset_traces(self):

        self.pre.fill(0)
        self.post.fill(0)
