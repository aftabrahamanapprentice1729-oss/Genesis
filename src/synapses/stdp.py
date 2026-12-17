
import math


class STDPSynapse:

    def __init__(
        self,
        weight=0.5,
        a_plus=0.020,
        a_minus=0.022,
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=1.2
    ):
        self.weight = weight

        self.a_plus = a_plus
        self.a_minus = a_minus

        self.tau_plus = tau_plus
        self.tau_minus = tau_minus

        self.w_min = w_min
        self.w_max = w_max

    def update(self, t_pre, t_post):

        delta_t = t_post - t_pre

        if delta_t > 0:

            dw = self.a_plus * math.exp(
                -delta_t / self.tau_plus
            )

        elif delta_t < 0:

            dw = -self.a_minus * math.exp(
                delta_t / self.tau_minus
            )

        else:
            dw = 0.0

        old_weight = self.weight

        self.weight = max(
            self.w_min,
            min(self.w_max, self.weight + dw)
        )

        return self.weight - old_weight
