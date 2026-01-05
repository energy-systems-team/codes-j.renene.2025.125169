from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def extract_data(
        data_in : pd.DataFrame,
        names0 : list
        ) -> any:
    """
    Extracts the data from dataframe to single variables
    INPUT:
    data_in: the raw data as dataframe
    names0: names of the variables
    OUTPUT:
    prod0, ..., price0: corresponding data as numeric array
    """

    prod0 = data_in.loc[:, names0[0]]  # Electricity production in Finland (MWh/h)
    cons0 = data_in.loc[:, names0[1]]  # Electricity consumption in Finland (MWh/h)
    wind0 = data_in.loc[:, names0[2]]  # Wind power production in Finland (MWh/h)
    wind_c0 = data_in.loc[:, names0[3]]  # Wind power capacity in Finland (Fingrid) (MW)
    solar0 = data_in.loc[:, names0[4]]  # Solar power production in Finland (MWh/h)
    solar_c0 = data_in.loc[:, names0[5]]  # Solar power capacity in Finland (Fingrid's estimation) (MW)
    price0 = data_in.loc[:, names0[6]]  # Electricity spot price in Finland (€/MWh), excluding taxes
    solar_frac0 = solar0 / solar_c0
    wind_frac0 = wind0 / wind_c0
    net_load0 = cons0 - wind0 - solar0
    return prod0, cons0, wind0, wind_c0, solar0, solar_c0, price0, solar_frac0, wind_frac0, net_load0


def filter_data(
        data_in : pd.DataFrame,
        criteria : bool
        ) -> pd.DataFrame:
    """
    Filters given data based on given criteria. Filtering is done on row basis, i.e., "criteria" defines which rows
    are accepted and which are removed.
    INPUT:
    data_in: data to be filtered
    criteria: condition defining the rows to be included
    OUTPUT:
    data_out: filtered dataset
    """

    data_out = data_in.loc[criteria, :]
    return data_out


def filter_period(
        full_data : pd.DataFrame,
        s_time : str,
        e_time : str,
        form_date : str
        ) -> pd.DataFrame:
    """
    Filters given dataset based on timestamps (assumed to be the index of the dataset)
    INPUT:
    full_data: original dataset
    s_time: start time of the period of interest
    e_time: end time of the period of interest
    form_date: format of s_time and e_time, e.g., '%Y-%m-%d %H:%M:%S'
    OUTPUT:
    inc_data: dataset including all datapoints during the period of interest
    """

    time_start = datetime.strptime(s_time, form_date)
    time_end = datetime.strptime(e_time, form_date)
    index_all = full_data.index
    inc_data = full_data.loc[((index_all >= time_start) & (index_all < time_end))]
    return inc_data


def scale_solar(
        pv_profile : list,
        pv_capacity : list | float | int,
        pv_capacity_new : list
        ) -> list:
    """
    Scales PV production profile
    INPUT:
    pv_profile: PV production profile (real energy output), array
    pv_capacity: nominal aggregated capacity of PV production, scalar or array
    pv_capacity_new: new PV capacity, scalar or array
    OUTPUT:
    pv_new: new PV production profile, array
    """
    scaler = pv_capacity_new / pv_capacity
    pv_new = pv_profile*scaler
    return pv_new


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


def period_analysis(
        data_in : pd.DataFrame,
        n_fig : int | float
        ) -> int:
    """
    Data analysis for given period, outputs figures and prints the key values
    INPUT:
    data_in: input data, DataFrame (timestamp as index, consumption in column 'Kulutus')
    n_fig: running numbering of figures
    OUTPUT:
    n_fig: new running numbering for figures
    """
    # Define analysed period, check that format matches to indexing of data_in
    start_period = '2023-05-01 00:00:00'
    end_period = '2023-09-01 00:00:00'
    form = '%Y-%m-%d %H:%M:%S'

    period_data = filter_period(data_in, start_period, end_period, form)  # Extract period data

    # Show period data and max. consumption
    plot_fig_cf = False
    if plot_fig_cf:
        plt.figure(n_fig, figsize=(6.5, 6))
        n_fig += 1
        plt.xlabel('Date')
        plt.ylabel('Load (MWh/h)')
        plt.xlim([datetime.strptime(start_period, form), datetime.strptime(end_period, form)])
        plt.ylim([5000, 10000])
        plt.plot(period_data.index, period_data.Kulutus)

    print('Maximum consumption', np.round(max(period_data.Kulutus), 0), 'MW')  # Max. consumption during period
    print('Average consumption', np.round(np.average(period_data.Kulutus), 0), 'MW')  # Max. consumption during period

    noon_data = period_data.loc[((period_data.index.hour >= 11) & (period_data.index.hour < 15))]  # Noontime = 11-15 (assumes solar noon around 13)
    # print(noon_data)
    print('Maximum noon consumption', np.round(max(noon_data.Kulutus),0), 'MW')  # Max. consumption during noontime in period
    print('Average noon consumption', np.round(np.average(noon_data.Kulutus),0), 'MW')  # Max. consumption during noontime in period

    # Plot noontime data
    plot_fig_cf = False
    if plot_fig_cf:
        plt.figure(n_fig, figsize=(6.5, 6))
        n_fig += 1
        plt.xlabel('Date')
        plt.ylabel('Load (MWh/h)')
        plt.xlim([datetime.strptime(start_period, form), datetime.strptime(end_period, form)])
        # plt.xlim([datetime.strptime('2023-06-01 00:00:00', form), datetime.strptime('2023-06-11 00:00:00', form)])
        plt.ylim([6000, 10000])
        plt.plot(noon_data.index, noon_data.Kulutus, 'bo')

    return n_fig


def correlation_coeffs(
        data_in : pd.DataFrame
        ) -> list:
    """
    Calculates the Pearson correlation coefficients between the columns of given data
    INPUT:
    data_in: input data, DataFrame
    OUTPUT:
    coeffs: correlation coefficient matrix
    """
    n_vars = len(data_in.columns)
    var_names = data_in.columns
    coeffs = np.zeros((n_vars, n_vars))  # Initialize

    # Looping through all cases
    for i in np.arange(0, n_vars, 1):
        for j in np.arange(0, n_vars, 1):
            coeffs[i, j] = np.corrcoef(data_in.loc[:, var_names[i]], data_in.loc[:, var_names[j]])

    return coeffs


def ave_data_monthly(
        data_in : pd.DataFrame
        ) -> pd.DataFrame:
    """
    Calculates average monthly profiles with hourly resolution
    INPUT:
    data_in: input data, e.g., annual data set, DataFrame
    OUTPUT:
    data_out: monthly average profiles, DataFrame
    """
    ind = data_in.index  # Datetimes
    col = data_in.columns  # Variable names

    data_out = pd.DataFrame(index=np.arange(0, 12*24), columns=col)
    month_array = np.arange(1, 13, 1)
    hour_array = np.arange(0, 23, 1)
    # Goes through each month
    for j in month_array:
        data_month = data_in.loc[ind.month == j, :]
        
        for i in hour_array:
            data_hour = data_month.loc[data_month.index.hour == i, :]
            ind_out = (j - 1)*24 + i

            for k in col:
                data_out.loc[ind_out, k] = np.mean(data_hour.loc[:,k])

    return data_out


def find_percentage_limits(
        data_in : pd.DataFrame | list,
        percentage_limits : list
        ) -> list:
    """
    Finds the correct limits to filter data_in based on percentage limtis
    INPUT:
    data_in: input data, e.g., annual data et, DataFrame or list
    Percentage limits: lower limits for different pieces of data
    OUTPUT:
    value_limits: the exact values corresponding to percentage limits in ascendily sorted data
    """
    value_limits = percentage_limits.copy()

    if isinstance(data_in, pd.DataFrame):
        data_processed = data_in.loc[:, 0]
    else:
        data_processed = data_in
    
    value_limits = [np.quantile(data_processed, val/ 100) for val in percentage_limits]
    return value_limits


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


def find_ref_index(
        reference_value : float,
        data_in : pd.DataFrame | list
        ) -> any:
    """
    Finds reference index, i.e., the index in data_in with value closest to reference_value
    INPUT:
    reference_value: value targeted for
    data_in: the input data
    OUTPUT:
    ind_out: Index which has the closest match to reference_value in data_in
    """
    diff = np.abs(reference_value - data_in)
    min_diff = np.min(diff)
    ind_out = diff[diff == min_diff].index
    return ind_out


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