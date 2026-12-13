class Neuron:
    def __init__(self, tau_rc=0.2, voltage_init=0, threshold=1, refractory_period=0.002):
        self.tau_rc = tau_rc
        self.voltage = voltage_init
        self.threshold = threshold
        self.refractory_period = refractory_period

        self.output = 0
        self.refractory_time_left = 0

    def step(self, I, time_step):
        self.refractory_time_left -= time_step

        if self.refractory_time_left < 0:
            self.voltage = self.voltage * (1 - time_step / self.tau_rc) + I * time_step / self.tau_rc

        if self.voltage > self.threshold:
            self.refractory_time_left = self.refractory_period
            self.output = 1 / time_step
            self.voltage = 0
        else:
            self.output = 0

        return self.output