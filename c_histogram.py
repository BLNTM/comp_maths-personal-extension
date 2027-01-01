from b_em_heston_paths import HestonParams, em_heston_paths, make_the_shocks
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats


dt = 0.001     # time step
T = 1.0       # total time
n = int(round(T / dt))

mu = 0.2      # drift of the stock price

num_paths = 200_000  # number of paths 

#Initial Heston parameters 
#Normal values: kappa=1.5, theta=0.04, sigma=0.8, rho=-0.7
hp = HestonParams(kappa=1.5, theta=0.04, sigma=0.8, rho=-0.7)

Delta_W_1, Delta_W_2 = make_the_shocks(num_paths, n, dt, hp)
S, var = em_heston_paths(100, mu, hp, dt, n, num_paths,  0.04, Delta_W_1, Delta_W_2)


log_returns = np.log(S[-1, :] / S[0, :])


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

left.hist(log_returns, bins=100, density=True)

x = np.linspace(log_returns.min(), log_returns.max(), 1000)
left.plot(x, scipy.stats.norm.pdf(x, log_returns.mean(), log_returns.std()), 'r-', linewidth=2)
left.set(title = "Histogram of Log Returns", xlabel="Log Return", ylabel="Density")


right.hist(log_returns, bins=100, density=True)
right.plot(x, scipy.stats.norm.pdf(x, log_returns.mean(), log_returns.std()), 'r-', linewidth=2)
right.set(title = "Log Density of Log Returns", yscale='log', ylim=(1e-4, 1e2), xlabel="Log Return", ylabel="Density (log scale)")

"I NEED TO PUT IN MY KERTOSIS OR WHATEVER HERE"

skew = scipy.stats.skew(log_returns)
kurtosis = scipy.stats.kurtosis(log_returns)
print(f"Skewness: {skew:.4f}, Kurtosis: {kurtosis:.4f}")

plt.savefig(f'figures/histograms_{num_paths}.png', bbox_inches='tight')

plt.show()