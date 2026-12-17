
import math


class ExponentialSynapse:

    def __init__(self, weight=0.5, tau=10.0):
        if tau <= 0:
            raise ValueError("tau must be positive")

        self.weight = weight
        self.tau = tau
        self.current = 0.0

    def receive(self, spike):

        # A spike increases the synaptic current
        if spike:
            self.current += self.weight

    def decay(self, dt=0.1):

        # Exponential decay
        self.current *= math.exp(-dt / self.tau)

    def reset(self):
        self.current = 0.0
