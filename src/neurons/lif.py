
class LIFNeuron:

    def __init__(
        self,
        v_rest=-70.0,
        v_reset=-70.0,
        v_threshold=-55.0,
        resistance=100.0,
        tau=20.0
    ):
        self.v_rest = v_rest
        self.v_reset = v_reset
        self.v_threshold = v_threshold
        self.resistance = resistance
        self.tau = tau

        self.v = v_rest
        self.spike = 0
        self.time = 0.0

    def step(self, current, dt=0.1):

        # Governing differential equation
        dv_dt = (
            -(self.v - self.v_rest)
            + self.resistance * current
        ) / self.tau

        # Forward Euler integration
        self.v += dt * dv_dt
        self.time += dt

        # Threshold detection
        self.spike = 0

        if self.v >= self.v_threshold:
            self.spike = 1
            self.v = self.v_reset

        return self.v, self.spike

    def reset(self):
        self.v = self.v_rest
        self.spike = 0
        self.time = 0.0
