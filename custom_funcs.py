from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def calc_pv_rev(
        price_profile : list | float | int,
        pv_profile : list,
        pv_capacity : float | int
        ) -> any:
    """
    Calculates PV revenue
    INPUT:
    price_profile: electricity price profile, scalar or array
    pv_profile: PV production profile (real energy output / nominal power), array
    pv_capacity: nominal aggregated capacity of PV production, scalar or array
    OUTPUT:
    rev_tot: total revenue, scalar
    rev_profile: PV revenue profile, array
    """
    rev_profile = price_profile * pv_profile * pv_capacity
    rev_tot = np.sum(rev_profile)
    return rev_tot, rev_profile


def count_r2(
        real_values : list | pd.DataFrame,
        sim_values : list | pd.DataFrame
        ) -> float:
    """
    Calculates R2-value for the given datasets
    INPUT_
    real_values: real observations
    sim_values: modelled values corresponding to real observations
    OUTPUT:
    r2: the R2 parameter between the datasets
    """
    ss_res = np.sum((real_values - sim_values)**2)
    ss_tot = np.sum((real_values - np.mean(real_values))**2)
    r2 = 1 - ss_res/ss_tot
    return r2


def lagged_price_profs(
        price : pd.DataFrame,
        prev_week : pd.DataFrame
        ) -> any:
    """
    Creates the profiles for lagged prices
    INPUT:
    price: price profile for the analyzed period
    prev_week: price profile for the week before the analyzed period
    OUTPUT:
    price24: price 24 h ago
    price168: price 168 h (one week) ago
    price_avg_lag: average price for the previous 24 h
    price_vol: standard deviation of the price for the 5 previous days during same hour
    """
    price24 = price.copy()
    price168 = price.copy()
    price_avg_lag = price.copy()
    price_vol = price.copy()

    price_all = pd.concat([prev_week, price])

    for i in range(len(price)):
        price24.iloc[i] = price_all.values[144+i]
        price168.iloc[i] = price_all.values[i]  
        price_avg_lag.iloc[i] = np.average(price_all.values[144+i:168+i])
        price_vol.iloc[i] = np.std(np.array([price_all.values[i+48], price_all.values[i+72], price_all.values[i+96], price_all.values[i+120], price_all.values[i+144]]))

    return price24, price168, price_avg_lag, price_vol    


def create_holidays(
        year_name : int
        ) -> list:
    """
    Creates a boolean indicating holidays
    INPUT:
    year_name : year
    OUTPUT
    holiday: 1 if holiday, 0 otherwise
    """
    holiday = np.zeros(8760)
    if year_name == 2023:
        sat = [int(i*7+7) for i in range(52)] # Day numbers of Saturdays
        sun = [int(i*7+1) for i in range(53)] # Day numbers of Sundays
        pub = [6, 97, 100, 121, 138, 174, 340, 359, 360] # Day numbers of public holidays

    else:
        if year_name == 2024: # Currently for Jan - Jun 2024
            sat = [int(i*7+6) for i in range(26)] # Day numbers of Saturdays
            sun = [int(i*7+7) for i in range(26)] # Day numbers of Sundays
            pub = [89, 92, 122, 130, 173] # Day numbers of public holidays
        else:
            print('Invalid year name!')
            return 0
    
    for day in sat:
        holiday[(day-1)*24:day*24] = 1
    for day in sun:
        holiday[(day-1)*24:day*24] = 1
    for day in pub:
        holiday[(day-1)*24:day*24] = 1

    return holiday