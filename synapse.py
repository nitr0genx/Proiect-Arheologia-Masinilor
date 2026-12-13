class Synapse:
    def __init__(self, tau_s=0.01):
        self.tau_s = tau_s
        self.output = 0

    def step(self, I, time_step):
        self.output = self.output * (1 - time_step / self.tau_s) + I * time_step / self.tau_s

        return self.output