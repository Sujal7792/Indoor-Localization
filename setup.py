import sys
import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt

print("Python    :", sys.version.split()[0])
print("NumPy     :", np.__version__)
print("SciPy     :", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)

c = 3e8          # speed of light (m/s)
d = 5.0          # distance (m)
tau = d / c      # travel time (s)
print(f"A radio signal takes {tau*1e9:.2f} ns to travel {d} m")

t = np.linspace(0, 1e-6, 1000)
plt.plot(t * 1e6, np.sin(2 * np.pi * 5e6 * t))
plt.xlabel("Time (µs)")
plt.ylabel("Amplitude")
plt.title("Setup check: 5 MHz sine wave")
plt.grid(True)
plt.show()