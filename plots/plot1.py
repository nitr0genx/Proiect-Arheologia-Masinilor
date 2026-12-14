from neuron import Neuron
import numpy as np
import matplotlib.pyplot as plt

def impulse(t):
    x = np.ceil(t)

    if x % 2 == 0:
        return 0
    return 1


neuron1 = Neuron()

time = np.arange(0, 6, 0.001)
voltages = []
impulses = []

for t in time:
    I = impulse(t)
    neuron1.step(I, 0.001)

    voltages.append(neuron1.voltage)
    impulses.append(I)

plt.plot(time, voltages, color='blue')
plt.plot(time, impulses, linestyle='--', color='red')
plt.xlabel('Time (s)')
plt.ylabel('Neuron voltage')
plt.legend(['Neuron voltage', 'Input impulse'])
plt.show()
