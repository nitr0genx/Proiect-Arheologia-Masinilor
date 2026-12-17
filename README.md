# Proiect-Arheologia-Masinilor

Comparison of a spiking neural network (leaky integrate-and-fire neurons,
Neural Engineering Framework) with classic artificial neural networks on
the MNIST handwritten digit dataset.

## Structure

| Path | Contents |
| --- | --- |
| `neuron.py` | LIF neuron; works on a single neuron or on NumPy arrays of neurons |
| `synapse.py` | First-order low-pass synaptic filter |
| `snn/layer.py` | `LIFLayer`: N LIF neurons with encoders, gains and biases |
| `snn/network.py` | `SpikingNetwork`: LIF layer → synapse → linear decoders (least squares) |
| `ann/layers.py`, `ann/mlp.py` | `Dense` layer and `MLP` trained with backpropagation (Adam) |
| `data/mnist.py` | Downloads, verifies and parses the four MNIST IDX files |
| `evaluate.py` | Accuracy, bootstrap CI, confusion matrix, per-class F1, McNemar's test |
| `run_experiments.py` | Trains and compares the four models, writes `results/` |
| `plots/` | Single-neuron voltage and spike plots |

## Models

1. `logistic` – softmax regression
2. `mlp` – one ReLU hidden layer, same size as the LIF layer
3. `snn_rate` – the LIF network using steady-state firing rates
4. `snn_spike` – the same LIF network simulated with spikes

## Usage

```bash
pip install -r requirements.txt
python run_experiments.py
```

Settings (number of neurons, encoders, simulated time, epochs, a quick
subset mode) are constants at the top of `run_experiments.py`.

MNIST is downloaded on first use into `data/cache/` (not tracked by git).
Results go to `results/metrics.json`, `results/confusion_matrices.pdf`
and `results/snn_accuracy_over_time.pdf`.
