import pandas as pd
import numpy as np
import time
from datetime import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
# from datetime import datetime
import custom_funcs as cf


def find_m0(
        price : list,
        net_load : list
        ) -> any:
    """
    Linear fit for given data
    INPUT: arrays
    price: electricity price profile
    net_load: net load profile
    OUTPUT: scalars
    m0: slope
    const: constant
    """
    m0, const = np.polyfit(net_load, price, 1)
    return m0, const


def price_calc_monthly(
        price : pd.DataFrame,
        net_load_price : pd.DataFrame,
        net_load_new : pd.DataFrame
        ) -> any:
    """
    Linear fit for each month separately
    INPUT: DataFrames, must be indexed with datetime
    price: electricity price
    net_load_price: net load profile corresponding to the price
    net_load_new: net load profile for the calculated price
    OUTPUT: DataFrames
    calc_price_monthly: calculated spot price, indexed with datetime
    parameters: m0:s and const:s for each month, indexed with month names
    """
    ind = price.index  # Datetimes
    calc_price_monthly = price.copy()
    m0, const = find_m0(price, net_load_price)  # For the whole dataset
    limit = 20  # How many datapoints for overriding the default value
    parameters = pd.DataFrame(index=['Full year', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct',
                                     'Nov', 'Dec'],
                              columns=['m0', 'const', 'n_data'])  # Initialize DataFrame
    parameters.loc[parameters.index[0]] = [m0, const, len(price)]  # Full year parameters
    month_array = np.arange(1, 13, 1)

    # Goes through each month
    for j in month_array:
        n_data = len(price[ind.month == j])  # Amount of datapoints in month
        if n_data >= limit:
            m0_m, const_m = find_m0(price[ind.month == j], net_load_price[ind.month == j])  # New fit
        else:
            m0_m = m0
            const_m = const
        parameters.loc[parameters.index[j]] = [m0_m, const_m, len(price[ind.month == j])]  # Use default values

        calc_price_monthly[ind.month == j] = m0_m * net_load_new[ind.month == j] + const_m  # Calculate price profile

    return calc_price_monthly, parameters


def price_calc_filter(
        price : pd.DataFrame,
        net_load_price : pd.DataFrame,
        net_load_new : pd.DataFrame,
        filters : pd.DataFrame,
        limits : list | np.ndarray,
        combine_limits : float | int | list = 0,
        loc_net_load : float | int = -1
        ) -> any:
    """
    Calculates the price profiles with piecewise linear regression
    INPUT:
    price: electricity price, DataFrame indexed with datetimes
    net_load_price: net load profile corresponding to the price, DataFrame indexed with datetimes
    net_load_new: net load profile for the calculated price, DataFrame indexed with datetimes
    filter(s): datasets used for piecing the initial data, DataFrame(s) indexed with datetimes
    limit(s): criteria for piecing, numpy ndarrays (if multiple), any array (if only one)
    combine_limits: if two pieces are combined, give the location of the first piece here, array
    loc_net_load: location of net_load in filters, -1 if net_load not in filters, scalar
    OUTPUT: DataFrames
    parameters_filter: m0 and C for each piece, indexed with piece #
    calc_price_filtered: calculated spot price, indexed with datetime
    filter_n: amount of datapoints with each filter, indexed with datetime
    """

    filter_n = price.copy()  # Which filter is used

    if isinstance(limits[0], np.ndarray):  # If more than one filters for filtering
        calc_price_filtered = price.copy()
        ind_act = np.zeros(len(limits))  # Active index for limits
        ind_max = np.zeros(len(limits))  # Maximum index for limits, initialize
        ind_act = np.array([int(i) for i in ind_act])  # Make sure index is type int

        for k in np.arange(0, len(limits), 1):  # Real active index
            ind_max[k] = len(limits[k])

        n = np.prod(ind_max)  # Amount of pieces
        index_df = np.array([int(i) for i in np.arange(1, n+1, 1)])  # Make sure index is type int
        parameters_filter = pd.DataFrame(index=index_df, columns=['m0', 'const', 'n_data'])
        # print(parameters_filter)

        k = 1
        while k <= n:  # Go through all cases
            # Separate function for filter (boolean) and whether one index is skipped
            data_filter, ind_jump = create_data_filter(k, limits, filters, ind_act, ind_max, combine_limits)

            # plt.plot(data_filter, label={'Filter #:', k})

            price_f = price[data_filter]  # Price with active filter
            net_load_f = net_load_price[data_filter]  # Net load with active filter
            m0_f, const_f = find_m0(price_f, net_load_f)  # Fitting
            # print('Data filter\n', data_filter)

            # Case: data not filtered based on net_load
            if loc_net_load == -1:
                net_load_new_f = net_load_new[data_filter]
                calc_price_filtered[data_filter] = m0_f * net_load_new_f + const_f
                filter_n[data_filter] = k

            # Case: data filtered based on net load
            else:
                filters_2 = filters.copy()
                filters_2[loc_net_load] = net_load_new
                # print('Filter 1:\n', filters, 'Filter 2:\n', filters_2)
                # Create new data filter for calculating the price
                data_filter_2, ind_jump_2 = create_data_filter(k, limits, filters_2, ind_act, ind_max, combine_limits)
                # print('Data filter 2\n', data_filter_2)
                net_load_new_f = net_load_new[data_filter_2]
                calc_price_filtered[data_filter_2] = m0_f * net_load_new_f + const_f
                filter_n[data_filter_2] = k

            parameters_filter.loc[parameters_filter.index[k-1], :] = [m0_f, const_f, np.sum(data_filter)]
            k += 1
            # Skip one index
            if ind_jump:
                ind_act[len(ind_act) - 1] += 1
                k += 1

            #  Update indices for next case
            for ii in np.arange(len(filters) - 1, -1, -1):
                ind_act[ii] += 1
                if ind_act[ii] == ind_max[ii]:
                    ind_act[ii] = 0
                else:
                    break

    # Case: only one filtering criteria
    else:
        calc_price_filtered = price.copy()
        parameters_filter = pd.DataFrame(index=limits, columns=['m0', 'const', 'n_data'])

        i = 0
        # plt.figure(100)

        while i < len(limits):
            if i == len(limits) - 1:
                data_filter = (filters >= limits[i])
            else:
                data_filter = ((filters >= limits[i]) & (filters < limits[i + 1]))

            # plt.plot(data_filter, label={'Lower limit:', limits[i]})

            price_f = price[data_filter]
            net_load_f = net_load_price[data_filter]
            m0_f, const_f = find_m0(price_f, net_load_f)
            filter_n[data_filter] = i + 1

            if loc_net_load == -1:
                net_load_new_f = net_load_new[data_filter]
                calc_price_filtered[data_filter] = m0_f * net_load_new_f + const_f
            else:
                if i == len(limits) - 1:
                    data_filter = (net_load_new >= limits[i])
                else:
                    data_filter = ((net_load_new >= limits[i]) & (net_load_new < limits[i + 1]))
                net_load_new_f = net_load_new[data_filter]
                calc_price_filtered[data_filter] = m0_f * net_load_new_f + const_f

            parameters_filter.loc[limits[i]] = [m0_f, const_f, np.sum(data_filter)]
            i += 1
        # print([ind5.month == 4])
    #plt.legend()

    return parameters_filter, calc_price_filtered, filter_n


def create_data_filter(
        k : float | int,
        limits : list | np.ndarray,
        filters : pd.DataFrame,
        ind_act : int,
        ind_max : int,
        combine_limits : list | int | float = 0
        ) -> any:
    """
    Creates the data filter if multiple criteria
    INPUT:
    k: number of cases, scalar
    limit(s): criteria for piecing, numpy ndarrays (if multiple), any array (if only one)
    filter(s): datasets used for piecing the initial data, DataFrame(s) indexed with datetimes
    combine_limits: if two pieces are combined, give the location of the first piece here, array
    Active index for limits, array
    Maximum index for limits, array
    OUTPUT:
    data_filter: active data filter (boolean), length matches filters
    ind_jump: skipping next case, boolean
    """
    data_filter = True
    ind_jump = False
    for i in np.arange(0, len(limits), 1):  # Goes through all filtering criteria

        if np.isin(k, combine_limits) & (i == len(limits) - 1):  # If next index is skipped
            if ind_act[i] == ind_max[i] - 2:  # Only lower limit
                data_filter = (data_filter & (filters[i] >= limits[i][ind_act[i]]))
            else:
                data_filter = (data_filter & (filters[i] >= limits[i][ind_act[i]]) &
                                   (filters[i] < limits[i][ind_act[i] + 2]))
            ind_jump = True

        else:  # Otherwise
            if ind_act[i] == ind_max[i] - 1:  # Only lower limit
                data_filter = (data_filter & (filters[i] >= limits[i][ind_act[i]]))
            else:
                data_filter = (data_filter & (filters[i] >= limits[i][ind_act[i]]) &
                                   (filters[i] < limits[i][ind_act[i] + 1]))
    return data_filter, ind_jump


def price_calc_parameters(
        parameters : pd.DataFrame,
        net_load : pd.DataFrame,
        filters : pd.DataFrame,
        limits : list | np.ndarray,
        combine_limits : list | int | float = 0
        ) -> any:
    """
    Calculates the price profiles with piecewise linear regression
    INPUT:
    paramters: parameters m0 and const for each case, DataFrame
    net_load = net load for price calculation
    price: electricity price, DataFrame indexed with datetimes
    filter(s): datasets used for piecing the initial data, DataFrame(s) indexed with datetimes
    limit(s): criteria for piecing, numpy ndarrays (if multiple), any array (if only one)
    combine_limits: if two pieces are combined, give the location of the first piece here, array
    OUTPUT: DataFrames
    calc_price: calculated spot price, indexed with datetime
    filter_n: datapoints with each filter, indexed with datetime
    """
    if isinstance(limits[0], np.ndarray):  # If more than one filters for filtering
        calc_price = net_load.copy()
        filter_n = calc_price.copy()
        ind_act = np.zeros(len(limits))  # Active index for limits
        ind_max = np.zeros(len(limits))  # Maximum index for limits, initialize
        ind_act = np.array([int(i) for i in ind_act])  # Make sure index is type int

        for k in np.arange(0, len(limits), 1):  # Real active index
            ind_max[k] = len(limits[k])

        n = np.prod(ind_max)  # Amount of pieces
        index_df = np.array([int(i) for i in np.arange(1, n+1, 1)])  # Make sure index is type int

        k = 1
        while k <= n:  # Go through all cases
            # Separate function for filter (boolean) and whether one index is skipped
            data_filter, ind_jump = create_data_filter(k, limits, filters, ind_act, ind_max, combine_limits)

            #plt.plot(data_filter, label={'Filter #:', k})

            m0 = parameters.loc[k, 'm0']
            const = parameters.loc[k, 'const']

            calc_price[data_filter] = m0*net_load[data_filter] + const
            filter_n[data_filter] = k                 

            k += 1
            # Skip one index
            if ind_jump:
                ind_act[len(ind_act) - 1] += 1
                k += 1

            #  Update indices for next case
            for ii in np.arange(len(filters) - 1, -1, -1):
                ind_act[ii] += 1
                if ind_act[ii] == ind_max[ii]:
                    ind_act[ii] = 0
                else:
                    break

    # Case: only one filtering criteria
    else:
        calc_price = net_load.copy()
        filter_n = calc_price.copy()
        i = 0
        #plt.figure(100)

        while i < len(limits):
            if i == len(limits) - 1:
                data_filter = (filters >= limits[i])
            else:
                data_filter = ((filters >= limits[i]) & (filters < limits[i + 1]))

            #plt.plot(data_filter, label={'Lower limit:', limits[i]})

            m0 = parameters.loc[limits[i], 'm0']
            const = parameters.loc[limits[i], 'const']

            filter_n[data_filter] = i + 1
            calc_price[data_filter] = m0 * net_load + const
            i += 1
        # print([ind5.month == 4])
    #plt.legend()

    return calc_price, filter_n