import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random 

random.seed(100)
rng = np.random.default_rng(100)

dt = 0.01     # time step
T = 1.0       # total time
var = 0.2
vol = np.sqrt(var)  # volatility 



n = int(round(T / dt))

t = np.linspace(0, T, n + 1)
dW = rng.normal(0, np.sqrt(dt), n)
S = np.concatenate(([0], np.cumsum(vol * dW)))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t, S, label="Basic Stock price")
ax.set_xlabel("Time")
ax.set_ylabel("$S_t$")
ax.legend()
ax.grid(alpha=0.5)
fig.tight_layout()
plt.show()