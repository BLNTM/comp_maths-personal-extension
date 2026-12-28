import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random 
from dataclasses import dataclass

random.seed(100)
rng = np.random.default_rng(100)

@dataclass
class HestonParams:
    kappa: float #reversion speed for varience
    theta: float #long term mean of variance
    sigma: float #volatility of variance (vol of vol)
    rho: float #correlation between the two Brownian motions


dt = 0.01     # time step
T = 1.0       # total time
n = int(round(T / dt))
t = np.linspace(0, T, n + 1)

mu = 0.05      # drift of the stock price
S, var = np.zeros(n + 1), np.zeros(n + 1) #Initialize arrays for stock price and variance
S[0] = 100.0    # initial stock price
var[0] = 0.2      # initial variance

#Initial Heston parameters
hp = HestonParams(kappa=1.5, theta=0.04, sigma=0.3, rho=-0.7)

Z_1 = rng.normal(0, 1, n+1)
Z_2 = rng.normal(0, 1, n+1)


Delta_W_1 = np.sqrt(dt) * Z_1
Delta_W_2 = np.sqrt(dt) * (hp.rho * Z_1 + np.sqrt(1 - hp.rho**2) * Z_2)

for j in range(1, n + 1):
    var[j] = var[j-1] + hp.kappa * (hp.theta - var[j-1]) * dt + hp.sigma * np.sqrt(var[j-1]) * Delta_W_2[j]
    S[j] = S[j-1] + mu * S[j-1] * dt + np.sqrt(var[j-1]) * S[j-1] * Delta_W_1[j]




def plot_heston_paths(t, S, var):

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.plot(t, S, color="tab:blue", label="EM Heston")
    left.set(title="EM Heston", xlabel="Time", ylabel="EM Heston")
    left.legend()
    left.grid(alpha=0.5)

    right.plot(t, var, color="tab:orange", linestyle="--", label="Variance")
    right.set(title="Variance", xlabel="Time", ylabel="Variance")
    right.legend()
    right.grid(alpha=0.5)

    fig.tight_layout()
    plt.show()


plot_heston_paths(t, S, var)
