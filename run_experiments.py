"""Train and compare four models on MNIST.

  1. logistic   softmax regression (MLP with no hidden layer)
  2. mlp        classic ANN, one ReLU hidden layer, backpropagation
  3. snn_rate   LIF network, steady-state firing rates (no spikes)
  4. snn_spike  the same LIF network simulated with spikes

Usage:
  python run_experiments.py

Settings are the constants below.
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ann.mlp import MLP
from data.mnist import load_mnist
from evaluate import accuracy, confusion_matrix, per_class_metrics
from snn.layer import LIFLayer
from snn.network import SpikingNetwork


N_NEURONS = 1000       # hidden units of the MLP = LIF neurons of the spiking network
ENCODERS = "samples"   # "samples": random training images, "random": random directions
T_SIM = 0.2            # simulated time per test image (s)
DT = 0.001             # simulation time step (s)
EPOCHS = 10            # training epochs for logistic regression and MLP
SEED = 0
QUICK = False          # True: 10k train / 1k test images, 3 epochs
OUT_DIR = "results"


def preprocess(X, mean):
    """Center on the training mean and scale every image to unit length,
    so that encoder . x lies in [-1, 1] for the LIF neurons."""
    Z = X - mean
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def main():
    epochs = 3 if QUICK else EPOCHS
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    X_train, y_train, X_test, y_test = load_mnist()
    if QUICK:
        X_train, y_train = X_train[:10000], y_train[:10000]
        X_test, y_test = X_test[:1000], y_test[:1000]
    mean = X_train.mean(axis=0)
    P_train, P_test = preprocess(X_train, mean), preprocess(X_test, mean)
    print(f"train {X_train.shape}, test {X_test.shape}")

    preds, timing, extra = {}, {}, {}

    # 1 + 2: classic ANNs
    for name, sizes in [("logistic", (784, 10)), ("mlp", (784, N_NEURONS, 10))]:
        print(f"Training {name} {sizes}")
        t0 = time.perf_counter()
        model = MLP(sizes, seed=SEED).fit(P_train, y_train, epochs=epochs)
        timing[name + "_train_s"] = time.perf_counter() - t0
        preds[name] = model.predict(P_test)

    # 3 + 4: LIF network (NEF)
    encoders = None
    if ENCODERS == "samples":
        encoders = P_train[rng.choice(len(P_train), N_NEURONS, replace=False)]
    layer = LIFLayer(N_NEURONS, 784, encoders=encoders, seed=SEED)
    net = SpikingNetwork(layer)
    print("Solving LIF decoders")
    t0 = time.perf_counter()
    net.fit(P_train, y_train)
    timing["snn_train_s"] = time.perf_counter() - t0
    preds["snn_rate"] = net.predict_rates(P_test)

    print(f"Simulating spiking network ({T_SIM} s per image, dt={DT})")
    t0 = time.perf_counter()
    run = net.run_spiking(P_test, t_sim=T_SIM, dt=DT, seed=SEED)
    timing["snn_spike_test_s"] = time.perf_counter() - t0
    preds["snn_spike"] = run["scores"].argmax(axis=1)
    # TODO (later stage): accuracy over simulation time, from run["trace_preds"] / run["trace_times"]
    extra["spikes_per_image_mean"] = float(run["spike_counts"].mean())
    extra["spikes_per_neuron_per_s"] = float(run["spike_counts"].mean() / N_NEURONS / T_SIM)

    # Metrics
    results = {"config": {"n_neurons": N_NEURONS, "encoders": ENCODERS, "t_sim": T_SIM, "dt": DT,
                          "epochs": epochs, "seed": SEED, "quick": QUICK},
               "timing_s": timing, "snn_activity": extra, "models": {}}
    for name, p in preds.items():
        results["models"][name] = {
            "accuracy": accuracy(y_test, p),
            **per_class_metrics(y_test, p),
            "confusion_matrix": confusion_matrix(y_test, p).tolist(),
        }
    # TODO (later stage): bootstrap 95% CI for accuracy and McNemar tests between models

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Summary table
    print("\nModel        accuracy  macro F1")
    for name, m in results["models"].items():
        print(f"{name:12s} {m['accuracy']:.4f}    {m['macro_f1']:.4f}")
    print(f"\nSpiking: {extra['spikes_per_image_mean']:.0f} spikes per image, "
          f"{extra['spikes_per_neuron_per_s']:.1f} Hz mean rate")

    # Plots
    fig, axes = plt.subplots(1, len(preds), figsize=(4 * len(preds), 4))
    for ax, name in zip(axes, preds):
        cm = np.array(results["models"][name]["confusion_matrix"])
        ax.imshow(np.log1p(cm), cmap="Blues")
        ax.set_title(f"{name} ({results['models'][name]['accuracy']:.3f})")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "confusion_matrices.pdf"))

    # TODO (later stage): plot SNN accuracy over simulation time (snn_accuracy_over_time.pdf)
    print(f"\nSaved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
