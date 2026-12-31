import numpy as np
from b_em_heston_paths import HestonParams
import matplotlib.pyplot as plt


def phi(u, T, moneyness, r, hp: HestonParams, init_var): 
    """CHARACTERISTIC FUNCTION
    This is just calculating phi_2 as seen in The Little Heston Trap paper with q = 0 (no dividends). u is the frequency variable, T is the time to maturity, moneyness is S0/K, r is the risk-free rate, hp is the Heston parameters, and init_var is the initial variance."""

    i = 1j
    log_moneyness = np.log(moneyness)

    d = np.sqrt((hp.kappa - hp.rho * hp.sigma * i * u)**2 + (hp.sigma**2) * (i * u + u**2)) #As seen in Little Heston 

    g_2 = (hp.kappa - hp.rho * hp.sigma * i * u - d) / (hp.kappa - hp.rho * hp.sigma * i * u + d) #As seen in Little Heston

    A = np.exp(i*u*(log_moneyness + r*T))
    B = np.exp((hp.kappa * hp.theta / (hp.sigma**2)) * ((hp.kappa - hp.rho * hp.sigma * i * u - d) * T - 2.0 * np.log((1 - g_2 * np.exp(-d*T)) / (1 - g_2))))
    C = np.exp((init_var / (hp.sigma**2)) * (hp.kappa - hp.rho * hp.sigma * i * u - d) * ((1 - np.exp(-d*T)) / (1 - g_2 * np.exp(-d*T))))

    phi_2 = A * B * C
    return phi_2

#Moneyness = S0/K
def cos_intervals(T, moneyness, r, hp: HestonParams, init_var, L):
    "Calculate c1 and c2 as seen in 'Cosine Expansions for Option Pricing' paper by Fang and Oosterlee, p847 Table 11 Heston."

    x = 1 - np.exp(-hp.kappa * T) #temp variable bc this is used in multiple places
    c_1 = r * T + x * (hp.theta - init_var) / (2 * hp.kappa) - 0.5 * hp.theta * T

    c_2_1 = hp.sigma * T * hp.kappa * np.exp(-hp.kappa * T) * (init_var - hp.theta) * (8 * hp.kappa *hp.rho - 4 * hp.sigma)
    c_2_2 = (hp.kappa * hp.rho * hp.sigma * x * (16 * hp.theta - 8 * init_var))
    c_2_3 = 2 * hp.theta * hp.kappa * T * (-4 * hp.kappa * hp.rho * hp.sigma + hp.sigma**2 + 4 * hp.kappa**2)
    c_2_4 = hp.sigma**2 * ( (hp.theta - 2 * init_var) * np.exp(-2 * hp.kappa * T) + hp.theta * (6 * np.exp(-hp.kappa * T) - 7) + 2 * init_var)
    c_2_5 = 8 * hp.kappa**2 * (init_var - hp.theta) * x

    c_2 = (1 / (8 * hp.kappa**3)) * (c_2_1 + c_2_2 + c_2_3 + c_2_4 + c_2_5)

    centre = np.log(moneyness) + c_1
    a = centre - L * np.sqrt(np.abs(c_2))
    b = centre + L * np.sqrt(np.abs(c_2))

    #0 MUST BE CONTAINED BETWEEN A AND B ACCORDING TO THE PAPER SO RAISE ERROR IF NOT
    tol = 1e-12
    if not (a - tol <= 0 <= b + tol):
        raise ValueError(f'0 has to be included in the COS interval to avoid pricing errors. Relevant info: \n T = {T}, hp = {hp}, moneyness = {moneyness}. \n a = {a}, b = {b}, L = {L} \n Good luck.')

    return a, b

def plot_cos_densities(T, moneyness, r, hp: HestonParams, init_var, L, N):
    """Calculate and plot the density function of the final log moneyness at expiry under a risk-neutral (pricing) model.
    T - time to maturity
    moneyness - S0/K
    r - risk-free rate
    hp - Heston parameters
    init_var - initial variance
    L - number of standard deviations to include in the interval [a,b]
    N - number of cosine expansion terms to use 

    It takes these and uses the method described in Fang and Oosterlee (2008).
    Basically the 'analytical' approach to histogram.py.
    """
    a,b = cos_intervals(T, moneyness, r, hp, init_var, L)
    y = np.linspace(a, b, 1_000)
    F = np.zeros((N,))
    u = np.zeros((N,))
    densities = np.zeros(len(y))
    
    #Now calculate all of the density coffiecient F_k.
    for k in range(N):
        u[k] = k * np.pi / (b - a)
        phi_k = phi(u[k], T, moneyness, r, hp, init_var)
        F_k = (2 / (b - a)) * np.real(phi_k * np.exp(-1j * u[k] * a))
        F[k] = F_k
    
    F[0] = F[0] / 2 #F_0 is halved as seen in Fang and Oosterlee p829

    for k in range(N):
        densities += F[k] * np.cos(u[k] * (y - a)) #This is the sum of F_k * cos(k * pi * (y-a)/(b-a)) as seen in Fang and Oosterlee p830 eq 11.


    plt.plot(y, densities, label='Density')
    plt.ylabel('Density')
    plt.xlabel('ln(S_T/K)')
    plt.legend()
    plt.show()

def chi_k(k, a, b, c, d):
    """Calculate the chi_k(c,d) term as seen in Fang and Oosterlee (2008) p832 eq 22."""
    #Make the calculation look neater by simplifying a few variables that appear multiple times.
    pi = np.pi
    x = (k * pi * (d - a)) / (b - a)
    y = (k * pi * (c - a)) / (b - a)

    chi = (1 / (1 + (k * pi / (b - a))**2)) * (np.cos(x) * np.exp(d) - np.cos(y) * np.exp(c) + (k * pi / (b - a)) * (np.sin(x) * np.exp(d) - np.sin(y) * np.exp(c)))
    return chi

def psi_k(k, a, b, c, d):
    """Calculate the psi_k(c,d) term as seen in Fang and Oosterlee (2008) p832 eq 23."""
    if k == 0:
        return d-c
    
    #Make the calculation look neater by simplifying a few variables that appear multiple times.
    x = (k * np.pi * (d - a)) / (b - a)
    y = (k * np.pi * (c - a)) / (b - a)

    psi = (np.sin(x) - np.sin(y)) * ((b - a) / (k * np.pi))
    return psi

def cos_call_price(S0, K, T, r, hp:HestonParams, init_var, L, N):
    """
    COS CALL PRICES
     Works out the 'analytical' call price through the COS method.
      It works out the interval on which to work this out. L is how many standard devs the interval is on both sides.
      Then works out the payoff coefficients using the method outlined in Fang and Oosterlee (2008), using phi_2 from the Little Heston Trap. 
      For a call price c = 0 and d = b. """

    moneyness = S0/K
    a,b = cos_intervals(T, moneyness, r, hp, init_var, L)
    
    #Init the payoff coefficients V_k and the u_k's
    u, V = np.zeros(N), np.zeros(N)

    for k in range(N):
        u[k] = k * np.pi / (b - a)

        V[k] = 2 / (b - a) * K * ( chi_k(k, a, b, 0, b) - psi_k(k, a, b, 0, b) )
        V[k] = V[k] *  np.real(phi(u[k], T, moneyness, r, hp, init_var) * np.exp(-1j * u[k] * a))
    V[0] = V[0] / 2 #Standard rule.
    
    call_price = np.sum(V) * np.exp(-r*T)
    return call_price

def cos_put_price(S0, K, T, r, hp:HestonParams, init_var, L, N):
    """
    COS PUT PRICES
     Works out the 'analytical' put price through the COS method.
      It works out the interval on which to work this out. L is how many standard devs the interval is on both sides.
      Then works out the payoff coefficients using the method outlined in Fang and Oosterlee (2008), using phi_2 from the Little Heston Trap. 
      For a put price c = a and d = 0."""

    moneyness = S0/K
    a,b = cos_intervals(T, moneyness, r, hp, init_var, L)
    
    #Init the payoff coefficients V_k and the u_k's
    u, V = np.zeros(N), np.zeros(N)

    for k in range(N):
        u[k] = k * np.pi / (b - a)

        V[k] = 2 / (b - a) * K * ( - chi_k(k, a, b, a, 0) + psi_k(k, a, b, a, 0) )
        V[k] = V[k] *  np.real(phi(u[k], T, moneyness, r, hp, init_var) * np.exp(-1j * u[k] * a))
    V[0] = V[0] / 2 #Standard rule.
    
    put_price = np.sum(V) * np.exp(-r*T)
    return put_price

def main():
    #These are the parameters used in the paper by Fang and Oosterlee (2008) - the one I have a reference value for.
    #plot_cos_densities(T=10.0, moneyness=1.0, r=0.00, hp=HestonParams(kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711), init_var=0.0175, L=12, N=256)

    #Same parameters just laid out in a more useful way
    T = 1.0
    S0, K = 100, 100
    r = 0.00
    hp=HestonParams(kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
    init_var=0.0175
    L=12
    N=256

    call_price = cos_call_price(S0, K, T, r, hp, init_var, L, N)
    print(f'Calculating the call price for the following parameters. \n S0 = {S0}, K={K}, T={T}, r={r}, init_var = {init_var} \n HestonParams = {hp}\n L = {L} N={N} \n COS CALCULATED PRICE = {call_price}')

#Modular programming is usefuL!!    
if __name__ == "__main__":
    main()
