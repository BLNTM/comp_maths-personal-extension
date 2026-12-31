from b_em_heston_paths import HestonParams
from d_cos_pricer import cos_call_price, cos_put_price
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import time
from plot import heat_map



def black_scholes_price(spot, strike, T, r, sigma, option_type = 'call'):
    """Computes Black-Scholes option price (vectorised across arrays)."""
    # Compute d1 and d2
    sqrt_t = np.sqrt(T)
    d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    # Discount factors
    df_r = np.exp(-r * T)
    df_q = 1.0

    # Price calculation using scipy.stats.norm.cdf
    if option_type.lower() == 'call':
        return spot * df_q * norm.cdf(d1) - strike * df_r * norm.cdf(d2)
    else:
        return strike * df_r * norm.cdf(-d2) - spot * df_q * norm.cdf(-d1)


def implied_volatility(target_price, spot, strike, T, r, option_type='call'):
    """IMPLIED VOLATILITY
        Calculates the impl vol given the heston price given using brentq :)"""
    def objective(sigma):
        return black_scholes_price(spot, strike, T, r, sigma, option_type) - target_price

    #GUARDING 
    if option_type == 'call':
        lower_bound = max(spot - strike * np.exp(-r * T), 0)
        upper_bound = spot 
    else:  # put
        lower_bound = max(strike * np.exp(-r * T) - spot, 0)
        upper_bound = strike * np.exp(-r * T)

    if target_price <= lower_bound or target_price >= upper_bound:
        return np.nan

    try:
        return brentq(objective, 1e-6, 3.0)
    except ValueError:
        return np.nan  # just in case of numerical edge cases


def build_impl_vol_table(S0, r, hp: HestonParams, init_var, L, N,
                         strike_beg=80, strike_end=120, strike_no=17, mat_beg=1/12, mat_end=2, mat_no=24):
    """ Builds the table of impl vol """
    strikes = np.linspace(strike_beg, strike_end, strike_no)
    maturities = np.linspace(mat_beg, mat_end, mat_no)
    table = np.empty((mat_no, strike_no))
    table.fill(np.nan)

    for i, T in enumerate(maturities):
        for j, strike in enumerate(strikes):
            price = cos_call_price(S0, strike, T, r, hp, init_var, L, N)
            impl_vol = implied_volatility(price, S0, strike, T, r, option_type='call')
            table[i,j] = impl_vol 
            #print(f'i = {i}, T = {T} AAND j = {j}, strike = {strike}')
    return strikes, maturities, table


def black_scholes_vega(S0, strike, T, r, impl_vol):

    #d₁ = [ln(S0/K) + (r + σ²/2)T] / (σ√T),
    d_1 = ( np.log(S0/strike) + (r + impl_vol ** 2 / 2) * T) / (impl_vol * np.sqrt(T))
    vega = S0 * np.sqrt(T) * norm.pdf(d_1)
    return vega


def main()  :

    T = 1.0
    S0, K = 100, 100
    r = 0.00
    hp=HestonParams(kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
    init_var=0.0175
    L=12
    N=256

    start = time.perf_counter()
    print('Starting to build up the implied volatilities...')
    strikes, maturities, table = build_impl_vol_table(S0 = S0, r = r, hp = hp, init_var = init_var, L = L, N = N, 
                                                      mat_no= 240, strike_no = 170)
    print(f'Done with the impl vols in {time.perf_counter() - start:.2f} seconds. Now plotting...')
    heat_map(strikes, maturities,table)



#Modular programming is usefuL!!    
if __name__ == "__main__":
    main()
