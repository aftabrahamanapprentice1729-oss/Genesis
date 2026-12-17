
import numpy as np

from .adam import ADAM


class RewardADAM:

    VERSION = "0.1-R"

    def __init__(self, seed=42):

        self.rng = np.random.default_rng(seed)

        # Preserve the original recurrent core
        self.brain = ADAM(seed=seed)

        self.n_actions = 3
        self.n_inputs = len(self.brain.excitatory)

        self.dt = 0.1
        self.duration = 100.0

        self.tau_m = 20.0
        self.tau_s = 10.0
        self.tau_pre = 20.0
        self.tau_e = 200.0

        self.v_rest = -70.0
        self.threshold = -55.0
        self.resistance = 100.0

        self.eta = 0.04
        self.baseline = 1 / 3

        self.bias = 0.08

        # Excitatory core -> action neurons
        self.W = self.rng.uniform(
            0.04, 0.08,
            size=(self.n_actions, self.n_inputs)
        )

        self.initial_weights = self.W.copy()

        self.experiences = 0

        self.cache = {}

    def encode(self, pattern):

        pattern = np.asarray(pattern, dtype=int)

        key = tuple(pattern)

        if key in self.cache:
            return self.cache[key]

        # Actual recurrent spiking activity
        result = self.brain.experience(
            pattern,
            teacher=None,
            learning=False,
            homeostasis=False
        )

        spikes = result["spikes"][
            :, self.brain.excitatory
        ].astype(float)

        steps = len(spikes) - 1

        # Unit-weight membrane responses
        voltage = np.zeros(
            (steps, self.n_inputs)
        )

        traces = np.zeros_like(voltage)

        current = spikes[0].copy()
        v = np.zeros(self.n_inputs)
        pre = spikes[0].copy()

        a_m = 1 - self.dt / self.tau_m
        a_s = np.exp(-self.dt / self.tau_s)
        a_pre = np.exp(
            -self.dt / self.tau_pre
        )

        for k in range(steps):

            # Membrane integration
            v = (
                a_m * v
                + self.dt / self.tau_m
                * self.resistance * current
            )

            voltage[k] = v

            # Trace before current-step spikes
            pre *= a_pre
            traces[k] = pre

            # Add newly generated spikes
            current = (
                a_s * current
                + spikes[k + 1]
            )

            pre += spikes[k + 1]

        times = (
            np.arange(1, steps + 1)
            * self.dt
        )

        # Response to constant external current
        bias_response = self.resistance * (
            1 - a_m ** np.arange(1, steps + 1)
        )

        encoded = {
            "voltage": voltage,
            "traces": traces,
            "times": times,
            "bias_response": bias_response
        }

        self.cache[key] = encoded

        return encoded

    def act(
        self,
        pattern,
        explore=False,
        noise_std=0.06
    ):

        data = self.encode(pattern)

        currents = np.full(
            self.n_actions,
            self.bias
        )

        # Exploration through random currents
        if explore:

            currents += self.rng.normal(
                0.0,
                noise_std,
                size=self.n_actions
            )

            currents = np.clip(
                currents, 0.0, 0.24
            )

        # LIF membrane dynamics before first spike
        V = (
            self.v_rest
            + data["voltage"] @ self.W.T
            + np.outer(
                data["bias_response"],
                currents
            )
        )

        latencies = np.full(
            self.n_actions, np.inf
        )

        spike_indices = np.full(
            self.n_actions, -1, dtype=int
        )

        for i in range(self.n_actions):

            crossings = np.flatnonzero(
                V[:, i] >= self.threshold
            )

            if len(crossings):

                k = crossings[0]

                spike_indices[i] = k
                latencies[i] = data["times"][k]

        earliest = np.min(latencies)

        winners = np.flatnonzero(
            latencies == earliest
        )

        eligibility = np.zeros_like(self.W)

        # No spike or simultaneous first spikes:
        # externally defined abstention
        if np.isinf(earliest) or len(winners) != 1:

            action = 2
            decision_spiked = False

        else:

            action = int(winners[0])
            decision_spiked = True

            k = spike_indices[action]

            # Causal pre-before-post eligibility
            eligibility[action] = (
                data["traces"][k]
                * np.exp(
                    -(self.duration - earliest)
                    / self.tau_e
                )
            )

        return {
            "action": action,
            "eligibility": eligibility,
            "latencies": latencies,
            "voltage": V,
            "decision_spiked": decision_spiked
        }

    def learn(self, eligibility, reward):

        advantage = reward - self.baseline

        dw = (
            self.eta
            * advantage
            * eligibility
        )

        self.W = np.clip(
            self.W + dw,
            0.0,
            0.6
        )

        self.experiences += 1

    def save(self, path):

        np.savez_compressed(
            path,
            version=self.VERSION,
            core_weights=self.brain.W[:33, :33],
            core_thresholds=self.brain.thresholds[:33],
            action_weights=self.W,
            initial_action_weights=self.initial_weights,
            experiences=self.experiences,
            bias=self.bias,
            dt=self.dt,
            tau_m=self.tau_m,
            tau_s=self.tau_s,
            tau_pre=self.tau_pre,
            tau_e=self.tau_e
        )
