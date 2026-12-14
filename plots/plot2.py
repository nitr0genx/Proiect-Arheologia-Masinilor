from neuron import Neuron
import numpy as np
import matplotlib.pyplot as plt

def impulse(t):
    x = np.ceil(t)

    if x % 2 == 0:
        return 0
    return 1.03

neuron1 = Neuron(refractory_period=0.15)

time = np.arange(0, 7, 0.001)
voltages = []
impulses = []
outputs = []
threshold = [1 for t in time]

for t in time:
    I = impulse(t)
    neuron1.step(I, 0.001)

    voltages.append(neuron1.voltage)
    impulses.append(I)
    outputs.append(neuron1.output * 0.0001)


plt.plot(time, impulses, linestyle='--', color='grey')
plt.plot(time, voltages, color='blue')
plt.plot(time, outputs, color='red', linewidth=3.5)
plt.plot(time, threshold, color='green', linestyle='--')
plt.xlabel('Time (s)')
plt.legend(['Input impulses', 'Neuron voltage', 'Output spikes', 'Threshold'])
plt.show()