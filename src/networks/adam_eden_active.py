import numpy as np

from .adam_eden import EdenADAM


class ActiveEdenADAM(EdenADAM):

    VERSION = "0.2-EDEN-B"

    def __init__(self, seed=42):

        super().__init__(seed=seed)

        self.bias = 0.12
        self.bias_increment = 0.025
        self.max_bias = 0.30

    def act(
        self,
        pattern,
        explore=False,
        noise_std=0.06
    ):

        original_bias = self.bias

        try:

            # Increase common motor stimulation
            # only when no unique action occurs.

            for bias in np.arange(
                original_bias,
                self.max_bias + 1e-9,
                self.bias_increment
            ):

                self.bias = float(bias)

                result = super().act(
                    pattern,
                    explore=explore,
                    noise_std=noise_std
                )

                if result["decision_spiked"]:

                    result["motor_bias"] = self.bias

                    return result

            result["motor_bias"] = self.bias

            return result

        finally:

            self.bias = original_bias