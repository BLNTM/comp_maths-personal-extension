import numpy as np
import matplotlib.pyplot as plt

def heat_map(strikes, maturities, table):

    plt.pcolormesh(strikes, maturities, table, cmap="viridis")
    plt.colorbar(label="Impl. Volatility (%)")
    plt.title("Implied Volatility")
    plt.ylabel("Maturity in years")
    plt.xlabel("Strike")
    plt.savefig(f'figures/heat_maps.png', bbox_inches='tight')
    plt.show()