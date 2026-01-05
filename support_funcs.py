import pandas as pd
import numpy as np
import time
from datetime import datetime


def process_est_link(
        el_name : str,
        full_crit : float
        ) -> any:
    """
    Processes EstLink-realted data
    INPUT:
    el_name: file name (or file path) to the excel containing the data
    full_crit: criteria telling when Estlink is full
    OUTPUT:
    est_cap: current maximum export capacity (MWh/h)
    est_exp: electricity export FI -> EE (MWh/h)
    est_frac: relative export FI -> EE
    est_full: 1 if EstLink is full (FI -> EE), 0 if not
    """
    data_estlink = pd.read_excel(el_name, index_col=0)  # Excel file containing the raw data
    est_col = data_estlink.columns
    est_cap = data_estlink.loc[:, est_col[0]] # Capacity
    est_exp = data_estlink.loc[:, est_col[1]] # Export FI -> EE
    est_frac = data_estlink.loc[:, est_col[2]] # Export / capacity (1 if cable full)
    est_full = est_frac.copy()
    est_full[est_frac >= full_crit] = 1
    est_full[est_frac < full_crit] = 0

    return est_cap, est_exp, est_frac, est_full


def process_combined_data(
        data_name : str,
        data_sheet : str = 'Sheet1'
        ) -> any:
    """
    Processes the combined Excel file containing relevant data sets
    INPUT:
    data_name: file name (or file path) of the data file
    data_sheet: sheet name of the data (if not Sheet1)
    OUTPUT:
    data_filtered: pd.DataFrame containing downloaded data, NaN:s replaced with the previous valid value
    price_profiles: empty pd.DataFrame with same indexes than in the downloaded file
    """
    data_raw = pd.read_excel(data_name, sheet_name=data_sheet, index_col=0)  # Excel file containing the raw data
    price_profiles = pd.DataFrame(index=data_raw.index)
    ind_missing = len(data_raw) - len(data_raw.dropna()) # How many datapoints are missing?
    print('Missing data (to be filled):', ind_missing)
    data_filtered = data_raw.ffill() # Fill NaN:s with the last valid value
    data_filtered = data_filtered.apply(pd.to_numeric) # Make sure that python understands that the data is numeric

    return data_filtered, price_profiles


def extract_data_ver2(
        data_in : pd.DataFrame,
        ) -> any:
    """
    Extracts the data from dataframe to single variables
    INPUT:
    data_in: the raw data as dataframe
    OUTPUT:
    prod0, ..., price0: corresponding data as numeric array
    """
    names0 = data_in.columns
    prod0 = data_in.loc[:, names0[0]]  # Electricity production in Finland (MWh/h)
    cons0 = data_in.loc[:, names0[1]]  # Electricity consumption in Finland (MWh/h)
    wind0 = data_in.loc[:, names0[2]]  # Wind power production in Finland (MWh/h)
    wind_c0 = data_in.loc[:, names0[3]]  # Wind power capacity in Finland (Fingrid) (MW)
    solar0 = data_in.loc[:, names0[4]]  # Solar power production in Finland (MWh/h)
    solar_c0 = data_in.loc[:, names0[5]]  # Solar power capacity in Finland (Fingrid's estimation) (MW)
    price0 = data_in.loc[:, names0[6]]  # Electricity spot price in Finland (€/MWh), excluding taxes

    return prod0, cons0, wind0, wind_c0, solar0, solar_c0, price0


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

