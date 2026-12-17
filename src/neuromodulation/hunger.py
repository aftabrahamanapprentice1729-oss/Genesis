
import math


class HungerSignal:

    VERSION = "1.0"

    def __init__(
        self,
        energy,
        max_energy=100.0,
        tau=10.0,
        min_temperature=0.05,
        max_temperature=0.15
    ):

        if max_energy <= 0 or tau <= 0:
            raise ValueError("Invalid physiological parameters")

        if not 0 < min_temperature < max_temperature:
            raise ValueError("Invalid temperature bounds")

        self.max_energy = float(max_energy)
        self.tau = float(tau)

        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)

        self.hunger = self.target(energy)

    def target(self, energy):

        energy = float(energy)

        if not math.isfinite(energy):
            raise ValueError("Non-finite energy")

        return min(
            1.0,
            max(0.0, 1.0 - energy / self.max_energy)
        )

    def update(self, energy, dt=1.0):

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid time step")

        target = self.target(energy)

        rate = -math.expm1(-dt / self.tau)

        self.hunger += rate * (
            target - self.hunger
        )

        self.hunger = min(
            1.0,
            max(0.0, self.hunger)
        )

        return self.hunger

    def temperature(self, reverse=False):

        signal = (
            1.0 - self.hunger
            if reverse
            else self.hunger
        )

        return (
            self.min_temperature
            + (
                self.max_temperature
                - self.min_temperature
            ) * signal
        )
