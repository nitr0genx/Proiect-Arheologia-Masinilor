import numpy as np

from neuron import Neuron


class LIFLayer:
    """
    Each neuron i receives the current  J_i = gain_i * (e_i . x) + bias_i,
    where e_i is its encoder (preferred input direction). gain and bias are
    set so that neuron i starts firing when e_i . x = intercept_i and fires
    at max_rate_i when e_i . x = 1.
    """

    def __init__(self, n_neurons, input_dim, tau_rc=0.02, tau_ref=0.002,
                 max_rates=(200, 400), intercepts=(-0.1, 0.1),
                 encoders=None, seed=0):
        rng = np.random.default_rng(seed)
        self.n_neurons = n_neurons
        self.input_dim = input_dim
        self.tau_rc = tau_rc
        self.tau_ref = tau_ref

        if encoders is None:
            encoders = rng.standard_normal((n_neurons, input_dim))
        encoders = np.asarray(encoders, dtype=float)
        assert encoders.shape == (n_neurons, input_dim)
        self.encoders = encoders / np.linalg.norm(encoders, axis=1, keepdims=True)

        max_r = rng.uniform(*max_rates, size=n_neurons)
        x_int = rng.uniform(*intercepts, size=n_neurons)
        # Current needed to fire at max_r (threshold 1, reset 0):
        # max_r = 1 / (tau_ref - tau_rc * ln(1 - 1/J))  =>  solve for J
        j_max = 1.0 / (1.0 - np.exp((tau_ref - 1.0 / max_r) / tau_rc))
        self.gain = (j_max - 1.0) / (1.0 - x_int)
        self.bias = 1.0 - self.gain * x_int

        self.neurons = None

    def current(self, X):
        """Input current for a batch of inputs X: (batch, input_dim) -> (batch, n_neurons)."""
        
        """J = np.zeros((n_images, n_neurons))
            for b in range(n_images):            # each image
                for i in range(n_neurons):       # each neuron
                    J[b, i] = gain[i] * np.dot(X[b], encoders[i]) + bias[i]"""
        return self.gain * (X @ self.encoders.T) + self.bias

    def rates_from_current(self, J):
        """Steady-state LIF firing rate (Hz) for input current J."""
        rates = np.zeros_like(J, dtype=float)
        above = J > 1
        rates[above] = 1.0 / (self.tau_ref - self.tau_rc * np.log1p(-1.0 / J[above]))
        return rates

    def rates(self, X):
        return self.rates_from_current(self.current(X))

    def reset(self, batch_size, rng=None):
        """Create fresh neuron state for a batch. Initial voltages are random
        so that neurons do not all fire in lockstep at the start."""
        rng = np.random.default_rng() if rng is None else rng
        v0 = rng.uniform(0, 1, size=(batch_size, self.n_neurons))
        self.neurons = Neuron(shape=(batch_size, self.n_neurons), tau_rc=self.tau_rc,
                              voltage_init=v0, refractory_period=self.tau_ref)

    def step(self, J, dt):
        """Advance all neurons one time step given current J; returns spikes (1/dt or 0)."""
        return self.neurons.step(J, dt)
