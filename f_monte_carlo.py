from b_em_heston_paths import HestonParams, em_heston_paths
from d_cos_pricer import cos_call_price, cos_put_price
from e_imlied_volatility import black_scholes_vega, implied_volatility
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import time
from typing import Literal
RED, GREEN, YELLOW, BLUE, BOLD, RESET = "\033[31m", "\033[32m", "\033[33m", "\033[34m", "\033[1m", "\033[0m"

def call_or_put(S0, strike) -> Literal['put'] | Literal['call']:
    """Decides whether an option would have a smaller error under call or put pricing."""
    if S0>strike:
        return 'put'
    else:
        return 'call'

def monte_carlo_prices(S, strikes, mu, dt, n, num_paths):
    """Calculates the price of an option using a Monte Carlo Method!
        Takes in multiple strikes and outputs the price and confidence interval half-width as an array corresponding to those strikes.
        Averages the payoffs = max( S_T - K, 0)."""
    

    #Initialise np arrays
    payoffs = np.empty((num_paths, len(strikes)))
    payoffs.fill(np.nan)
    price, standard_error = np.zeros(len(strikes)), np.zeros(len(strikes))

    #Calculate the payoffs = S_T -K or 0 if that is negative!
    for i,K in enumerate(strikes):
        if call_or_put(S[0,0], K) == 'put':
            #If option has less error being priced as a put -> price it as a put.
            payoffs[:, i] = np.maximum(K - S[-1, :], 0)
        else:
            #Option is a call.
            payoffs[:, i] = np.maximum(S[-1, :] - K, 0)

        price[i] = np.mean(payoffs[:, i]) * np.exp(-mu*n*dt)
        standard_error[i] = np.std(payoffs[:, i], ddof=1) / np.sqrt(num_paths) * np.exp(-mu*n*dt)
    
    #95% confidence interval is 1.96 stds
    confidence_interval = 1.96*standard_error
    return price, confidence_interval, standard_error


def mc_and_cos_impl_vols(simulated_S, S0, strikes, mu, hp, dt, n, num_paths, init_var, L, N):
    """Calculates the MC and COS implied volatilities, as well as the error on that impl vol. 
        Takes in all the parameters and strikes as np.array and returns mc_impl_vol, cos_impl_vol, impl_vol_error as np arrays as well."""
    mc_impl_vol, cos_impl_vol, impl_vol_err = np.zeros(len(strikes)), np.zeros(len(strikes)), np.zeros(len(strikes))
    mc_prices, _, mc_error = monte_carlo_prices(simulated_S, strikes, mu, dt, n, num_paths)

    for i, K in enumerate(strikes):
        'Calculate the MC and COS implied volatility using the MC and COS prices.'
        if call_or_put(S0, K) == 'call':
            #IT IS A CALL PRICE IT AS A CALL
            mc_impl_vol[i] = implied_volatility(mc_prices[i], S0, K, n*dt, mu)
            cos_price = cos_call_price(S0, K, n*dt, mu, hp, init_var, L, N)
            cos_impl_vol[i] = implied_volatility(cos_price, S0, K, n*dt, mu)

        elif call_or_put(S0, K) == 'put':
            #IT IS A PUT PRICE IT IS A PUT
            mc_impl_vol[i] = implied_volatility(mc_prices[i], S0, K, n*dt, mu, 'put')
            cos_price = cos_put_price(S0, K, n*dt, mu, hp, init_var, L, N)
            cos_impl_vol[i] = implied_volatility(cos_price, S0, K, n*dt, mu, 'put')

        'Get the error on the impl vol by using BS vega and the standard error on the price.'
        vega = black_scholes_vega(S0, K, n*dt, mu, mc_impl_vol[i])
        impl_vol_err[i] = mc_error[i] / vega

    return mc_impl_vol, cos_impl_vol, impl_vol_err

def main():

    #My default parameters
    S0 = 100
    r = 0.00
    hp=HestonParams(kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
    init_var=0.0175
    mu = 0.00
    L=12
    N=256

    'Monte Carlo Additional Parameters - the time step matters and num_paths.'
    #IF YOU WANT TO CHOOSE DT AND HAVE N 
    #dt = 0.001     # time step
    #n = int(round(T / dt))

    #IF YOU WANT TO CHOOSE N AND HAVE DT
    
    'THINGS THAT I ACTUALLY WILL CHANGE'
    maturities = np.linspace(1/12, 1, 12)
    max_T = np.max(maturities)
    num_paths = 10_000
    strikes = np.linspace(80, 120, 5)

    n = int(round(384 * max_T)) # THIS IS SAYING THAT THERE ARE 384 STEPS IN A YEAR.
    dt = max_T / n

    #SIMULATE THE PRICES NOW JUST ONCE
    S, var = em_heston_paths(S0, mu, hp, dt, n, num_paths, init_var)


    #Use mu = r here.
    'Initialise all of the empty matrices and arrays'
    cos_price = np.empty((len(maturities), len(strikes)))
    cos_price.fill(np.nan)
    mc_price, confidence_interval, _, mc_impl_vol, cos_impl_vol, impl_vol_err = np.empty((len(maturities), len(strikes))), np.empty((len(maturities), len(strikes))), np.empty((len(maturities), len(strikes))), np.empty((len(maturities), len(strikes))), np.empty((len(maturities), len(strikes))), np.empty((len(maturities), len(strikes))) 
    mc_price.fill(np.nan)
    confidence_interval.fill(np.nan)
    mc_impl_vol.fill(np.nan)
    cos_impl_vol.fill(np.nan)
    impl_vol_err.fill(np.nan)

    start = time.perf_counter()
    'Loop over maturities first and then strikes - just for cos prices bc you  pass strikes as a vector into monte_carlo_prices and mc_and_cos_impl_vols.'
    for i, T in enumerate(maturities):
        row = int(round(n * T / max_T )) #Which row does this T go up to in terms of our full simulation? 
        #CALCULATE COS PRICES
        for j, K in enumerate(strikes):
            if call_or_put(S[0,0], K) == 'call':
                cos_price[i,j] = cos_call_price(S0, K, T, r, hp, init_var, L, N)
            else:
                cos_price[i,j] = cos_put_price(S0, K, T, r, hp, init_var, L, N)

        #CALCULATE MONTE CARLO PRICES TOO
        mc_price[i, :], confidence_interval[i, :], _ = monte_carlo_prices(S[:row+1], strikes, r, dt, row, num_paths)

        #CALCULATE ALL IMPLIED VOLATILITIES
        mc_impl_vol[i, :], cos_impl_vol[i, :], impl_vol_err[i, :] = mc_and_cos_impl_vols(S[:row+1], S0, strikes, mu, hp, dt, row, num_paths, init_var, L, N)

    print(f'Looping and calculating everything except for the simulation took: {time.perf_counter() - start} seconds.')

    'PRINT EVERYTHING'
    print(f'Parameters: S0 = {S0}, , r={r}, init_var = {init_var} HestonParams = {hp}, L = {L} N = {N} \n {YELLOW} strikes={strikes}, maturities={maturities} {RESET}')
    print(f'MC Params: dt = {dt}, T = {T} so that n = {n}')
    print(f" {BOLD} COMPARISON OF PRICE ".center(50, "-"))
    print(f'{GREEN} MC Price = {mc_price} +- {confidence_interval}')
    print(f'{RED} COS Price = {cos_price} {RESET} ')
    print(f" {BOLD} COMPARISON OF IMPLIED VOLATILITY ".center(50, "-"))
    print(f'{GREEN} MC IMPL VOLS = {mc_impl_vol} +- {impl_vol_err}')
    print(f'{RED} COS IMP VOLS = {cos_impl_vol} {RESET} ')
    









#Modular programming is usefuL!!    
if __name__ == "__main__":
    main()

