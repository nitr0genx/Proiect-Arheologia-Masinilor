import numpy as np


class Dense:
    """Fully connected layer with optional ReLU, trained with Adam."""

    def __init__(self, n_in, n_out, activation="relu", rng=None):
        rng = np.random.default_rng(0) if rng is None else rng
        scale = np.sqrt(2.0 / n_in) if activation == "relu" else np.sqrt(1.0 / n_in)
        self.W = rng.standard_normal((n_in, n_out)) * scale
        self.b = np.zeros(n_out)
        self.activation = activation

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        # Adam moment estimates
        self.mW, self.vW = np.zeros_like(self.W), np.zeros_like(self.W)
        self.mb, self.vb = np.zeros_like(self.b), np.zeros_like(self.b)

    def forward(self, X):
        self.X = X
        self.Z = X @ self.W + self.b
        if self.activation == "relu":
            return np.maximum(self.Z, 0)
        return self.Z

    def backward(self, grad_out):
        if self.activation == "relu":
            grad_out = grad_out * (self.Z > 0)
        self.dW = self.X.T @ grad_out
        self.db = grad_out.sum(axis=0)
        return grad_out @ self.W.T

    def update(self, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
        for p, g, m, v in ((self.W, self.dW, self.mW, self.vW), (self.b, self.db, self.mb, self.vb)):
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g * g
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
