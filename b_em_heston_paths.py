import time
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

RED, GREEN, YELLOW, BLUE, BOLD, RESET = "\033[31m", "\033[32m", "\033[33m", "\033[34m", "\033[1m", "\033[0m"


@dataclass
class HestonParams:
    kappa: float #reversion speed for varience
    theta: float #long term mean of variance
    sigma: float #volatility of variance (vol of vol)
    rho: float #correlation between the two Brownian motions


def em_heston_paths(S0, mu, hp, dt, n, num_paths, init_var, Delta_W_1, Delta_W_2):
    #print(f"{BLUE} Running EM Heston simulation with {num_paths} paths...")
    start = time.perf_counter()

    # Initialize matrices for stock prices and variances
    S = np.zeros((n + 1, num_paths))
    var = np.zeros((n + 1, num_paths))
    S[0, :] = S0
    var[0, :] = init_var

    #Delta_W_1, Delta_W_2 = make_the_shocks(num_paths, n, dt, hp)

    for j in range(1, n + 1):
        floored_var = np.maximum(var[j-1, :], 0)  # Full truncation to ensure var >= 0.
        var[j, :] = var[j-1, :] + hp.kappa * (hp.theta - floored_var) * dt + hp.sigma * np.sqrt(floored_var) * Delta_W_2[j-1]
        S[j, :] = S[j-1, :] + mu * S[j-1, :] * dt + np.sqrt(floored_var) * S[j-1, :] * Delta_W_1[j-1]

    var = np.maximum(var, 0)  # var >= 0 after the loop

    print(f"{BLUE}EM Heston Paths Simulation completed in {time.perf_counter() - start:.2f} seconds for {num_paths} paths and current n = {n} {RESET}")

    return S, var

def make_the_shocks(num_paths, n, dt, hp):
    Z_1, Z_2, Delta_W_1, Delta_W_2 = np.zeros((n + 1, num_paths)), np.zeros((n + 1, num_paths)), np.zeros((n + 1, num_paths)), np.zeros((n + 1, num_paths))
    for i in range(num_paths):
        rng = np.random.default_rng(100+i*i)
        Z_1[:, i] = rng.normal(0, 1, n+1)
        Z_2[:, i] = rng.normal(0, 1, n+1)

        Delta_W_1[:, i] = np.sqrt(dt) * Z_1[:, i]
        Delta_W_2[:, i] = np.sqrt(dt) * (hp.rho * Z_1[:, i] + np.sqrt(1 - hp.rho**2) * Z_2[:, i])
    return Delta_W_1[1:], Delta_W_2[1:]

def block_sum(shock_table, block_size):
    """Summarises the shock into blocks of bigger size. For using different dt"""

    num_old_rows = shock_table.shape[0]
    num_new_rows = num_old_rows // block_size
    num_cols = shock_table.shape[1]

    new_table = np.zeros((num_new_rows, num_cols))

    for k in range(num_new_rows):
        start_row = k * block_size
        end_row = (k + 1) * block_size
        new_table[k, :] = np.sum(shock_table[start_row:end_row, :], axis=0)

    return new_table




def plot_heston_paths(t, S, var):

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.plot(t, S)
    left.set(title="EM Heston", xlabel="Time", ylabel="Price $S_t$")
    #left.legend()
    left.grid(alpha=0.5)

    right.plot(t, var)
    right.set(title="Variance", xlabel="Time", ylabel="Variance")
    #right.legend()
    right.grid(alpha=0.5)

    fig.tight_layout()
    plt.show()


def main(): 
    dt = 0.001     # time step
    T = 1.0       # total time
    n = int(round(T / dt))
    t = np.linspace(0, T, n + 1)

    mu = 0.05      # drift of the stock price

    num_paths = 10  # number of paths 

    #Initial Heston parameters 
    #Normal values: kappa=1.5, theta=0.04, sigma=0.8, rho=-0.7
    hp = HestonParams(kappa=1.5, theta=0.04, sigma=0.8, rho=-0.7)


    Delta_W_1, Delta_W_2 = make_the_shocks(num_paths, n, dt, hp)
    S, var = em_heston_paths(100, mu, hp, dt, n, num_paths, 0.04, Delta_W_1, Delta_W_2)
    plot_heston_paths(t, S, var)



    long_term_mean = np.mean(var[-1, :])
    print(f"Long-term mean of variance (last time step): {long_term_mean:.4f}")

    feller_ratio = 2 * hp.kappa * hp.theta / (hp.sigma ** 2)
    print(f"Feller ratio: {feller_ratio:.4f}")

if __name__ == "__main__":
    main()





