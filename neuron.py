import numpy as np


class Neuron:
    def __init__(self, tau_rc=0.2, voltage_init=0, threshold=1, refractory_period=0.002, shape=()):
        self.tau_rc = tau_rc
        self.threshold = threshold
        self.refractory_period = refractory_period

        self.voltage = np.full(shape, voltage_init, dtype=float)
        self.refractory_time_left = np.zeros(shape)
        self.output = np.zeros(shape)

    def step(self, I, time_step):
        self.refractory_time_left = self.refractory_time_left - time_step

        active = self.refractory_time_left < 0
        self.voltage = np.where(
            active,
            self.voltage * (1 - time_step / self.tau_rc) + I * time_step / self.tau_rc,
            self.voltage,
        )

        spiked = self.voltage > self.threshold
        self.refractory_time_left = np.where(spiked, self.refractory_period, self.refractory_time_left)
        self.voltage = np.where(spiked, 0.0, self.voltage)
        self.output = spiked / time_step

        return self.output
