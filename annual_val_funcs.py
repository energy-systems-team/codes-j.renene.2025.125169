import pandas as pd
import numpy as np
import plot_funcs as pf
import itertools

def calculate_annual_revenue(
        price_profile : pd.DataFrame,
        pv_profs : pd.DataFrame,
        kWps : np.array,
        inv_loss : float,
        cons : list | pd.DataFrame,
        vat_price : pd.Series,
        margin : float,
        transfer_fee : float,
        n_fig : int | float = 0,
        print_info : bool = False,
        plot_data : bool = False
        ) -> any:
    """
    Calculates the annual PV production value: savings for self-consumption + revenue for surplus
    INPUT:
    price_profile: the electricity spot price (no VAT) profile (c/kWh)
    pv_profs: PV profiles (kWh/(h kWp))
    kWps: PV system sizes
    inv_loss: inverter loss
    cons: electricity consumption of the house (kWh/h)
    vat: value-added tax, e.g., 1.24 if VAT is 24%
    margin: margin charged by the electricity company (c/kWh)
    transfer_fee: fixed cost, inc. transfer fee, electricity tax and supply security fee (c/kWh)
    n_fig: number of figure
    print_info: information printed to workspace
    plot_data: plot for a single day
    OUTPUT:
    sum_prod: total annual production for given systems, total, SC and surplus, (kWh)
    sum_val: total annual value for given systems, total, SC and surplus, (€)
    """

    # Time series
    pv_val_sc = pd.DataFrame(index=price_profile.index, columns=pv_profs.columns)
    pv_val_surplus = pv_val_sc.copy()

    # Annual sums, initialize dataframes
    pv_sc_sums = pd.DataFrame(index=kWps, columns=pv_profs.columns)
    pv_surplus_sums = pv_sc_sums.copy()
    pv_val_sc_sums = pv_sc_sums.copy()
    pv_val_surplus_sums = pv_sc_sums.copy()

    el_bill = np.sum(cons * (vat_price + margin + transfer_fee)) * 0.01 # Annual electricity bill, assuming no PV

    for pv_size in kWps: # Loops throug all PV size cases
        pv_prod = pv_profs * pv_size * (1 - inv_loss) # PV production with this system size
        # Initialize dataframes
        pv_sc = pv_prod.copy()
        pv_surplus = pv_prod.copy()
        pv_val_sc = pv_prod.copy()
        pv_val_surplus = pv_prod.copy()

        for p in pv_sc.columns: # Loops through all PV profiles
            filter = (pv_prod.loc[:, p] > cons) # If PV production higher than consumption 22.10.2024: NoElHeat removed / SJ
            pv_sc.loc[filter, p] = cons.loc[filter] # Self-consumption set to consumption
            pv_surplus.loc[:, p] = pv_prod.loc[:, p] - pv_sc.loc[:, p] # Calculates the surplus production

            pv_val_sc.loc[:, p] = pv_sc.loc[:, p] * (vat_price + margin + transfer_fee) * 0.01 # Savings (not buying electricity) *0.01 converts c -> €
            pv_val_surplus.loc[:, p] = pv_surplus.loc[:, p] * (price_profile - margin) * 0.01 # Revenue (selling electricity)
            
            # Collect annual sums
            pv_sc_sums.loc[pv_size, p] = np.sum(pv_sc.loc[:, p])
            pv_surplus_sums.loc[pv_size, p] = np.sum(pv_surplus.loc[:, p])
            pv_val_sc_sums.loc[pv_size, p] = np.sum(pv_val_sc.loc[:, p])
            pv_val_surplus_sums.loc[pv_size, p] = np.sum(pv_val_surplus.loc[:, p])

    # Total = sc + surplus
    pv_prod_sums = pv_sc_sums + pv_surplus_sums
    pv_val_sums = pv_val_sc_sums + pv_val_surplus_sums

    if print_info: # Prints the given information is chosen
        print('PV production (T45S):', np.round(pv_prod_sums.loc[kWps[10], pv_prod_sums.columns[0]], 0), '\nPV value (T45S):', np.round(pv_val_sums.loc[kWps[10], pv_val_sums.columns[0]], 0), '\n')
        print('PV production (VBPV):', np.round(pv_prod_sums.loc[kWps[10], pv_prod_sums.columns[4]], 0), '\nPV value (VBPV):', np.round(pv_val_sums.loc[kWps[10], pv_val_sums.columns[4]], 0), '\n')

    # Combine out data
    sum_prod = pd.concat([pv_prod_sums, pv_sc_sums, pv_surplus_sums], axis=1)
    sum_val = pd.concat([pv_val_sums, pv_val_sc_sums, pv_val_surplus_sums], axis=1)

    if plot_data: # Makes one-day plot if chosen
        data_plotted = pd.concat([pv_prod, pv_sc, pv_surplus], axis=1)
        n_fig = pf.plot_data_general(data_plotted.loc['2023-06-06 00:00:00':'2023-06-06 23:00:00', :], n_fig)

    return sum_prod, sum_val, el_bill, n_fig


def calculate_annual_revenue_profiles(
        price_profile : pd.DataFrame,
        pv_profs : pd.DataFrame,
        kWp : float,
        inv_loss : float,
        cons : list | pd.DataFrame,
        vat : float,
        margin : float,
        transfer_fee : float,
        n_fig : int | float = 0,
        print_info : bool = False,
        plot_data : bool = False
        ) -> any:
    """
    Calculates the annual PV production value: savings for self-consumption + revenue for surplus
    INPUT:
    price_profile: the electricity spot price (no VAT) profile (c/kWh)
    pv_profs: PV profiles (kWh/(h kWp))
    kWp: PV system size
    inv_loss: inverter loss
    cons: electricity consumption of the house (kWh/h)
    vat: value-added tax, e.g., 1.24 if VAT is 24%
    margin: margin charged by the electricity company (c/kWh)
    transfer_fee: fixed cost, inc. transfer fee, electricity tax and supply security fee (c/kWh)
    n_fig: number of figure
    print_info: information printed to workspace
    plot_data: plot for a single day
    OUTPUT:
    prof_prod: the production profile for given systems, total, SC and surplus, (kWh/h)
    prof_val: the value profile for given systems, total, SC and surplus, (€/h)
    """

    vat_price = price_profile.copy()
    vat_price[price_profile > 0] = price_profile[price_profile > 0] * vat # Implement VAT if price > 0

    pv_prod = pv_profs * kWp * (1 - inv_loss) # PV production with this system size
    # Initialize dataframes
    pv_sc = pv_prod.copy()
    pv_surplus = pv_prod.copy()
    pv_val_sc = pv_prod.copy()
    pv_val_surplus = pv_prod.copy()

    for p in pv_sc.columns: # Loops through all PV profiles
        filter = (pv_prod.loc[:, p] > cons.loc[:, 'NoElHeat']) # If PV production higher than consumption
        pv_sc.loc[filter, p] = cons.loc[filter, 'NoElHeat'] # Self-consumption set to consumption
        pv_surplus.loc[:, p] = pv_prod.loc[:, p] - pv_sc.loc[:, p] # Calculates the surplus production

        pv_val_sc.loc[:, p] = pv_sc.loc[:, p] * (vat_price + margin + transfer_fee) * 0.01 # Savings (not buying electricity) *0.01 converts c -> €
        pv_val_surplus.loc[:, p] = pv_surplus.loc[:, p] * (price_profile - margin) * 0.01 # Revenue (selling electricity)
            
    # Combine out data
    pv_val = pv_val_sc + pv_val_surplus
    prod_prof = pd.concat([pv_prod, pv_sc, pv_surplus], axis=1)
    val_prof = pd.concat([pv_val, pv_val_sc, pv_val_surplus], axis=1)
    column_names = []
    column_names.extend([[p + '_Tot'] for p in pv_sc.columns])
    column_names.extend([[p + '_SC'] for p in pv_sc.columns])
    column_names.extend([[p + '_Sur'] for p in pv_sc.columns])
    column_names = list(itertools.chain(*column_names))
    prod_prof.columns = column_names
    val_prof.columns = column_names

    if plot_data: # Makes one-day plot if chosen
        data_plotted = pd.concat([pv_prod, pv_sc, pv_surplus], axis=1)
        n_fig = pf.plot_data_general(data_plotted.loc['2023-06-06 00:00:00':'2023-06-06 23:00:00', :], n_fig)

    return prod_prof, val_prof, n_fig