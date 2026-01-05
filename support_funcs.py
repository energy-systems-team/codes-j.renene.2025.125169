import pandas as pd
import numpy as np
import time
from datetime import datetime


def calc_multifit_dynamic(
        coeffs : list,
        XX : pd.DataFrame,
        previous_week : pd.DataFrame | list,
        lag_price_list : list,
        ) -> any:
    """
    INPUT:
    coeffs: fitted parameters for multi regression fit
    XX: dataset corresponding to coeffs
    prev_week: price data for the previous week
    lag_price_list: indexes of the lagged price parameters in coeffs and columns in X
    OUTPUT:
    calc_price_multi: calculated price (€/MWh)
    """
    # Calculates the price profile - lagged price from calculated data
    calc_price_multi = pd.DataFrame(index=XX.index)
    calc_price_multi_work = pd.concat([previous_week, calc_price_multi], axis=0)

    # Goes through the analyzed period step-by-step
    for i in range(168, len(calc_price_multi_work.index)):
        price24_curr = calc_price_multi_work.values[i-24] # 1-day lag
        price168_curr = calc_price_multi_work.values[i-168] # 1-week lag
        price_avg_lag_curr = np.average(calc_price_multi_work.values[i-24:i]) # Floating avg for 1 day

        # Price volatility: standard deviation for the same hour-of-day for the last 5 days
        price_vol_curr = np.std(np.array([calc_price_multi_work.values[i-24], calc_price_multi_work.values[i-48], calc_price_multi_work.values[i-72], calc_price_multi_work.values[i-96], calc_price_multi_work.values[i-120]]))
        lag_prices_curr = [price24_curr, price168_curr, price_avg_lag_curr, price_vol_curr]
        price_single_val = 0

        # Goes through all coefficients
        for k in range(len(coeffs)):
            if k in lag_price_list: # If current coefficient is a legged price
                price_single_val += coeffs[k]*lag_prices_curr[lag_price_list.index(k)]
            else: # No lagged price
                price_single_val += coeffs[k]*XX.iloc[i-168, k]
    
        calc_price_multi_work.iloc[i] = price_single_val # Save datapoint

    calc_price_multi = calc_price_multi_work.iloc[168:len(calc_price_multi_work.index)] # Cut off the week used for initializing the lagged price 
    return calc_price_multi


def create_period_filter_by_month(
        ind : list,
        months_inc : list,
        var_name : str = 'Default'
        ) -> any:
    """
    Creates a filter based on the month in index
    INPUT:
    ind: datetime index
    months_inc: months to be included
    var_name: name of the dataset
    OUTPUT:
    period_filter: array containing 1 for given months
    """
    period_filter = np.zeros(len(ind))

    # For the given months, set value to 1
    for month_act in months_inc:
        period_filter[ind.month==month_act] = 1
    
    # Export as pd.DataFrame
    period_frame = pd.DataFrame(index=ind)
    period_frame.loc[:, var_name] = period_filter

    return period_frame


def create_period_filter_by_hour(
        ind : list,
        hours_inc : list,
        var_name : str = 'Default'
        ) -> any:
    """
    Creates a filter based on the month in index
    INPUT:
    ind: datetime index
    hour_inc: hours to be included
    var_name: name of the dataset
    OUTPUT:
    period_filter: array containing 1 for given hours
    """
    period_filter = np.zeros(len(ind))

    # For the given months, set value to 1
    for hour_act in hours_inc:
        period_filter[ind.hour==hour_act] = 1
    
    # Export as pd.DataFrame
    period_frame = pd.DataFrame(index=ind)
    period_frame.loc[:, var_name] = period_filter

    return period_frame

