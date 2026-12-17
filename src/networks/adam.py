
import numpy as np

from .refractory import RefractoryLIFNetwork
from ..synapses.trace_stdp import TraceSTDP


class ADAM:

    VERSION = "0.1"

    def __init__(self, seed=42, recurrent=True):

        self.rng = np.random.default_rng(seed)

        # Neural populations
        self.n = 35

        self.sensory = np.arange(0, 9)
        self.excitatory = np.arange(9, 27)
        self.inhibitory = np.arange(27, 33)
        self.core = np.arange(9, 33)
        self.output = np.arange(33, 35)

        self.dt = 0.1

        # Homeostasis parameters
        self.target_rate = 20.0
        self.tau_rate = 200.0
        self.eta_homeo = 0.0002

        self.thresholds = np.full(self.n, -55.0)

        # Initial connectivity
        self.W = np.zeros((self.n, self.n))
        self.mask = np.zeros(
            (self.n, self.n), dtype=bool
        )

        self.build_connections(recurrent)

        self.initial_weights = self.W.copy()

        # Experience-dependent plasticity
        self.plasticity = TraceSTDP(
            self.W,
            self.mask,
            a_plus=0.003,
            a_minus=0.0033,
            tau_plus=20.0,
            tau_minus=20.0,
            w_min=0.0,
            w_max=0.8
        )

        self.age_ms = 0.0
        self.experiences = 0
        self.rate = np.zeros(self.n)

    def build_connections(self, recurrent):

        # Sensory -> core
        for i in self.core:
            for j in self.sensory:

                self.W[i, j] = self.rng.uniform(
                    0.05, 0.30
                )

                self.mask[i, j] = True

        # Recurrent excitatory connections
        for i in self.core:
            for j in self.excitatory:

                if i != j and self.rng.random() < 0.25:

                    w = self.rng.uniform(
                        0.03, 0.12
                    )

                    if recurrent:
                        self.W[i, j] = w
                        self.mask[i, j] = True

        # Fixed inhibitory connections
        for i in self.core:
            for j in self.inhibitory:

                if i != j and self.rng.random() < 0.35:

                    w = -self.rng.uniform(
                        0.10, 0.30
                    )

                    if recurrent:
                        self.W[i, j] = w

        # Excitatory core -> output
        for i in self.output:
            for j in self.excitatory:

                self.W[i, j] = self.rng.uniform(
                    0.015, 0.040
                )

                self.mask[i, j] = True

    def experience(
        self,
        pattern,
        teacher=None,
        learning=True,
        homeostasis=True,
        duration=100.0,
        spark=False
    ):

        pattern = np.asarray(
            pattern, dtype=int
        )

        if pattern.shape != (9,):
            raise ValueError("Expected 9 sensory pixels")

        if not np.all((pattern == 0) | (pattern == 1)):
            raise ValueError("Pixels must be binary")

        if teacher not in (None, 0, 1):
            raise ValueError("Invalid teaching signal")

        # Reset electrical state between experiences.
        # Preserve learned weights and thresholds.
        net = RefractoryLIFNetwork(
            self.plasticity.W,
            refractory_ms=5.0
        )

        net.v_threshold = self.thresholds.copy()

        self.plasticity.reset_traces()

        rate = self.rate.copy()

        # Encode sensory input
        initial = np.zeros(self.n, dtype=int)
        initial[self.sensory] = pattern

        # Optional first spark
        if spark:
            initial[self.excitatory[0]] = 1

        net.S = initial.copy()
        net.J += net.W @ net.S

        net.V[initial == 1] = net.v_reset
        net.remaining[initial == 1] = 5.0

        self.plasticity.update(
            initial, 0.0, learning=False
        )

        steps = round(duration / self.dt)

        spikes = np.zeros(
            (steps + 1, self.n),
            dtype=np.uint8
        )

        spikes[0] = initial

        first_output = np.full(2, np.inf)

        a = np.exp(
            -self.dt / self.tau_rate
        )

        for k in range(steps):

            t = k * self.dt

            current = np.zeros(self.n)

            # Intrinsic activity in the core
            current[self.core] = 0.12

            # Teaching current, not a forced spike.
            # Actual firing time follows LIF dynamics.
            if teacher is not None:

                if 20.0 <= t < 35.0:

                    current[
                        self.output[teacher]
                    ] = 0.8

            # Neural dynamics
            _, s, _ = net.step(
                current, self.dt
            )

            spikes[k + 1] = s

            # Recent firing-rate estimate
            rate = (
                a * rate
                + (1 - a) * s * 1000 / self.dt
            )

            # Adapt thresholds of core neurons
            if homeostasis:

                error = (
                    rate[self.core]
                    - self.target_rate
                )

                net.v_threshold[self.core] += (
                    self.eta_homeo
                    * self.dt
                    * error
                )

                net.v_threshold[self.core] = np.clip(
                    net.v_threshold[self.core],
                    -65.0,
                    -40.0
                )

            # Synaptic learning from actual spikes
            net.W = self.plasticity.update(
                s,
                self.dt,
                learning=learning
            )

            output_spikes = s[self.output]

            new = (
                (output_spikes == 1)
                & np.isinf(first_output)
            )

            first_output[new] = (
                (k + 1) * self.dt
            )

        # Retain adaptive parameters
        if homeostasis:
            self.thresholds = net.v_threshold.copy()
            self.rate = rate.copy()

        self.W = self.plasticity.W.copy()

        if learning or homeostasis:

            self.age_ms += duration
            self.experiences += 1

        # First-spike response decoder
        if first_output[0] == first_output[1]:

            prediction = -1

        else:

            prediction = int(
                np.argmin(first_output)
            )

        core_rates = (
            spikes[1:, self.core].sum(axis=0)
            * 1000 / duration
        )

        return {
            "prediction": prediction,
            "latencies": first_output,
            "spikes": spikes,
            "core_rates": core_rates,
            "mean_core_rate": np.mean(core_rates)
        }

    def save(self, path):

        np.savez_compressed(
            path,
            version=self.VERSION,
            weights=self.plasticity.W,
            thresholds=self.thresholds,
            mask=self.mask,
            age_ms=self.age_ms,
            experiences=self.experiences,
            rate=self.rate,
        )

    def load(self, path):

        with np.load(path, allow_pickle=False) as data:

            W = data["weights"]
            theta = data["thresholds"]

            if W.shape != (self.n, self.n):
                raise ValueError("Incompatible architecture")

            if theta.shape != (self.n,):
                raise ValueError("Incompatible thresholds")

            if not np.array_equal(data["mask"], self.mask):
                raise ValueError("Incompatible connectivity")

            self.plasticity.W = W.copy()
            self.W = W.copy()

            self.thresholds = theta.copy()

            self.age_ms = float(data["age_ms"])
            self.experiences = int(data["experiences"])

            self.plasticity.reset_traces()
            self.rate = (
                data["rate"].copy()
                if "rate" in data.files
                else np.zeros(self.n)
            )
