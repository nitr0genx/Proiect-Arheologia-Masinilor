import numpy as np

from synapse import Synapse


def one_hot(y, n_classes):
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1.0
    return Y


class SpikingNetwork:
    """input -> LIFLayer -> Synapse -> linear decoders -> class scores.

    Decoders are solved by regularized least squares on the neurons'
    steady-state firing rates (NEF), so training needs no simulation.
    The same decoders are then used on filtered spike trains.
    """

    def __init__(self, layer, n_classes=10, tau_s=0.01, reg=0.1):
        self.layer = layer
        self.n_classes = n_classes
        self.tau_s = tau_s
        self.reg = reg
        self.decoders = None

    def fit(self, X, y, chunk=5000):
        n = self.layer.n_neurons
        gram = np.zeros((n, n))
        target = np.zeros((n, self.n_classes))
        max_rate = 0.0
        # Accumulate A^T A and A^T Y in chunks to keep memory bounded.
        for start in range(0, len(X), chunk):
            A = self.layer.rates(X[start:start + chunk])
            Y = one_hot(y[start:start + chunk], self.n_classes)
            gram += A.T @ A
            target += A.T @ Y
            max_rate = max(max_rate, A.max())
        # Ridge penalty scaled like noise of std reg * max_rate on every rate.
        sigma = self.reg * max_rate
        gram += len(X) * sigma ** 2 * np.eye(n)
        self.decoders = np.linalg.solve(gram, target)
        return self

    def decision_rates(self, X):
        """Class scores of the non-spiking (rate) twin."""
        return self.layer.rates(X) @ self.decoders

    def predict_rates(self, X):
        return self.decision_rates(X).argmax(axis=1)

    def run_spiking(self, X, t_sim=0.2, dt=0.001, batch_size=1000, record_every=10, seed=0):
        """Simulate the spiking network on X.

        Returns a dict with
          scores:       (n, n_classes) decoded output averaged over the second half of the run
          trace_times:  times (s) at which the output was recorded
          trace_preds:  (len(trace_times), n) argmax of the decoded output at those times
          spike_counts: (n,) total spikes per input
        """
        rng = np.random.default_rng(seed)
        n_steps = int(round(t_sim / dt))
        avg_from = n_steps // 2
        record_steps = list(range(record_every - 1, n_steps, record_every))

        scores = np.zeros((len(X), self.n_classes))
        trace_preds = np.zeros((len(record_steps), len(X)), dtype=int)
        spike_counts = np.zeros(len(X), dtype=int)

        for start in range(0, len(X), batch_size):
            Xb = X[start:start + batch_size]
            sl = slice(start, start + len(Xb))
            J = self.layer.current(Xb)          # input is constant while an image is shown
            self.layer.reset(len(Xb), rng)
            synapse = Synapse(self.tau_s)
            k = 0
            for step in range(n_steps):
                spikes = self.layer.step(J, dt)
                spike_counts[sl] += (spikes > 0).sum(axis=1)
                filtered = synapse.step(spikes, dt)
                if step >= avg_from or step in record_steps[k:k + 1]:
                    out = filtered @ self.decoders
                    if step >= avg_from:
                        scores[sl] += out
                    if k < len(record_steps) and step == record_steps[k]:
                        trace_preds[k, sl] = out.argmax(axis=1)
                        k += 1

        scores /= n_steps - avg_from
        return {
            "scores": scores,
            "trace_times": (np.array(record_steps) + 1) * dt,
            "trace_preds": trace_preds,
            "spike_counts": spike_counts,
        }

    def predict(self, X, **kwargs):
        return self.run_spiking(X, **kwargs)["scores"].argmax(axis=1)
