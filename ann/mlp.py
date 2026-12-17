import numpy as np

from ann.layers import Dense


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class MLP:
    """Classic feedforward network trained with backpropagation.

    sizes=(784, 10) gives softmax (logistic) regression;
    sizes=(784, 1000, 10) gives one ReLU hidden layer of 1000 units.
    """

    def __init__(self, sizes=(784, 1000, 10), seed=0):
        rng = np.random.default_rng(seed)
        self.layers = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = i == len(sizes) - 2
            self.layers.append(Dense(n_in, n_out, activation=None if last else "relu", rng=rng))
        self.seed = seed
        self.history = []

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def fit(self, X, y, epochs=10, batch_size=128, lr=1e-3, verbose=True):
        rng = np.random.default_rng(self.seed)
        n_classes = self.layers[-1].b.shape[0]
        t = 0
        for epoch in range(epochs):
            order = rng.permutation(len(X))
            total_loss = 0.0
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                Xb, yb = X[idx], y[idx]
                probs = softmax(self.forward(Xb))
                total_loss += -np.log(probs[np.arange(len(yb)), yb] + 1e-12).sum()
                # gradient of mean cross-entropy w.r.t. logits
                grad = probs
                grad[np.arange(len(yb)), yb] -= 1
                grad /= len(yb)
                for layer in reversed(self.layers):
                    grad = layer.backward(grad)
                t += 1
                for layer in self.layers:
                    layer.update(lr, t)
            self.history.append(total_loss / len(X))
            if verbose:
                print(f"  epoch {epoch + 1}/{epochs}  loss {self.history[-1]:.4f}")
        return self

    def decision_function(self, X):
        return self.forward(X)

    def predict(self, X):
        return self.forward(X).argmax(axis=1)
