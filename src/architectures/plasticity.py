
"""MORPH-0001: bounded excitatory recurrent plasticity."""
from contextlib import contextmanager
import numpy as np


class Plasticity:
    def __init__(self, net, mode):
        assert mode in ('FIXED', 'STDP', 'R_STDP')

        self.mode = mode
        self.initial = net.W.copy()

        self.post, self.pre = np.where(self.initial > 0)

        assert np.all(self.pre < 18)
        assert np.all(self.post != self.pre)

        self.idx = (self.post, self.pre)

        self.low = .25 * self.initial[self.idx]
        self.high = np.minimum(
            .30, 3 * self.initial[self.idx]
        )

        self.trace = np.zeros(net.n)
        self.elig = np.zeros(len(self.pre))
        self.baseline = 0.

        self.reset_metrics(net)

    def reset_metrics(self, net):
        self.count = np.zeros(net.n)
        self.window = np.zeros(net.n)
        self.ms = self.windows = self.silent = 0
        self.peak = 0.

    def change(self, net, dw):
        net.W[self.idx] = np.clip(
            net.W[self.idx] + dw,
            self.low, self.high
        )

    def spikes(self, net, s, dt, learning):
        self.count += s
        self.window += s
        self.ms += dt

        if not learning or self.mode == 'FIXED':
            return

        self.trace *= np.exp(-dt/20.)

        dw = (
            s[self.post] * self.trace[self.pre]
            - 1.1 * self.trace[self.post] * s[self.pre]
        )

        if self.mode == 'STDP':
            self.change(net, .0003*dw)

        else:
            self.elig *= np.exp(-dt/100.)
            self.elig += dw

        self.trace += s

    def reward(self, net, r, learning):
        if learning and self.mode == 'R_STDP':

            advantage = np.clip(
                r-self.baseline, -1., 1.
            )

            self.change(
                net,
                .001*advantage*np.clip(
                    self.elig, -10., 10.
                )
            )

            self.baseline += .02*(r-self.baseline)

    def end_window(self):
        self.windows += 1
        self.silent += int(self.window.sum() == 0)

        self.peak = max(
            self.peak,
            float(self.window.max()*50.)
        )

        self.window.fill(0)

    @contextmanager
    def capture(self, net, learning):
        step = net.step

        assert 'step' not in vars(net)

        def hooked(current, dt=.1):
            v, s, j = step(current, dt)
            self.spikes(net, s, dt, learning)
            return v, s, j

        net.step = hooked

        try:
            yield
        finally:
            del net.step

    def check(self, net):
        mask = self.initial > 0

        assert np.isfinite(net.W).all()

        np.testing.assert_array_equal(
            net.W[~mask],
            self.initial[~mask]
        )

        assert np.all(net.W[self.idx] >= self.low)
        assert np.all(net.W[self.idx] <= self.high)
