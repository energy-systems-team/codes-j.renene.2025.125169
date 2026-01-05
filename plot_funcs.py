import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# This .py file contains a set of functions used for plotting data

def plot_histograms(
        wind_frac : list,
        solar_frac: list,
        net_load : list,
        price : list,
        n_fig : int | float,
        fig_size : list = 'Auto',
        font_size : int | float = 12
        ) -> int:
    """
    Function for plotting histograms with certain configuration
    INPUT:
    wind_frac: x-data for histogram #1, array
    solar_frac: y-data for histogram #1, array
    net_load: x-data for histogram #2, array
    price: y-data for histogram #2, array
    n_fig: running numbering of figures, scalar
    OUTPUT:
    n_fig: running numbering of figures, scalar
    """
    # Some color options for plotting
    plt.rcParams.update({'font.size': font_size})
    plt.rcParams.update({'mathtext.default': 'regular'})

    if fig_size != 'Auto':
        fig = plt.figure(n_fig, figsize=(fig_size[0], fig_size[1]))
    else:
        fig = plt.figure(n_fig)
    n_fig += 1

    v_min = 1
    v_max = 300
    bar_colors = 'Spectral_r'

    # Wind vs. solar
    ax1 = fig.add_subplot(131)
    ax1.hist2d(wind_frac, solar_frac, bins=(np.arange(0, 1.025, 0.025), np.arange(0, 1.025, 0.025)),
                    norm='log', cmap=bar_colors, cmin=v_min, cmax=v_max)
    ax1.set_xlabel('$Wind_{REL} (MW/MWp)$')
    ax1.set_ylabel('$PV_{REL} (MW/MWp)$')
    #fig.colorbar(cm.ScalarMappable(norm='log', cmap=bar_colors), ax=ax1)
    ax1.grid()
    ax1.set_aspect(1)
    #plt.colorbar()

    # Net load vs. price
    ax2 = fig.add_subplot(132)
    ax2.hist2d(net_load / 1000, price, bins=(np.arange(-1.4, 9.2, 0.2), np.arange(-50, 260, 10)), norm='log',
                   cmap=bar_colors, cmin=v_min, cmax=v_max)
    ax2.set_xlabel('$NL_{NUC} (GWh/h)$')
    ax2.set_ylabel('$Price (€/MWh)$')
    ax2.grid()
    ax2.set_aspect(10.4/300)
    #plt.colorbar()

    # Net load vs. price with filtered data
    ax3 = fig.add_subplot(133)
    ax3.hist2d(net_load[solar_frac >= 0.1284] / 1000, price[solar_frac >= 0.1284],
                    bins=(np.arange(-1.4, 9.2, 0.2), np.arange(-50, 260, 10)), norm='log',
                    cmap=bar_colors, cmin=v_min, cmax=v_max)
    ax3.set_xlabel('$NL_{NUC} (GWh/h)$')
    ax3.set_ylabel('$Price (€/MWh)$')
    ax3.grid()
    ax3.set_aspect(10.4/300)
    #plt.colorbar()

    cmap = mpl.cm.Spectral_r
    norm = mpl.colors.LogNorm(vmin=v_min, vmax=v_max)
    fig.colorbar(mappable=mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax1, location='right')

    #max_value = np.max([np.max(h4[0]), np.max(h5[0]), np.max(h6[0])])
    #print('Maximum count is:', max_value)

    plt.subplots_adjust(bottom=0.15, left=0.05, right=0.95, top=0.95)
    # plt.savefig("Fig_new.jpeg", dpi=300)
    return n_fig


def plot_nl_pv(
        ind_f : list,
        net_load : list,
        net_load_more_pv : list,
        solar : list,
        solar_more_pv : list,
        n_fig : int | float
        ) -> int:
    """
    Plots net load and PV production for real case and modified case
    INPUT:
    ind_f: datetime index
    net_load: original net load
    net_load_more_pv: net load with increased PV production
    solar: original PV production profile
    solar_more_pv: new PV production profile
    n_fig: running figure numbering
    OUTPUT:
    n_fig: running figure numbering
    """
    fig = plt.figure(n_fig, figsize=(15, 5))
    n_fig += 1
    ax = fig.add_subplot()
    ax.plot(ind_f, net_load, c='k', label='Real 2023')
    ax.plot(ind_f, net_load_more_pv, c='r', label='PV capacity 3 GWp')
    plt.ylabel('Net load (MWh/h)')
    ax.legend()
    ax2 = ax.twinx()
    ax2.plot(ind_f, solar, c='b', label='PV 2023')
    ax2.plot(ind_f, solar_more_pv, c='g', label='PV 3 GW')
    ax2.legend()
    return n_fig


def plot_data_fig_setup(
        data_plotted : pd.DataFrame,
        n_fig : int | float
        ) -> int:
    """
    Plots content given in data_plotted
    INPUT:
    data_plotted: data to be plotted, DataFrame
    n_fig: running figure numbering
    OUTPUT:
    n_fig: running figure numbering
    """
    fig = plt.figure(n_fig, figsize=(15, 5))
    n_fig += 1
    ax = fig.add_subplot()
    ind = data_plotted.index # Extract index
    names = data_plotted.columns

    # Goes through all columns in data_plotted
    for i in names:
        ax.plot(ind, data_plotted.loc[:, i], label=i)

    # Figure modification
    plt.ylabel('Price (€/MWh)')
    plt.ylim([-50, 250])
    ax.legend()
    return n_fig

def plot_data_general(
        data_plotted : pd.DataFrame,
        n_fig : int | float = 0,
        labels : list = 'No',
        fig_size : list = [15, 5],
        font_size : int | float = 12,
        xlimits : list = 'Auto',
        ylimits : list = 'Auto',
        leg_place : list = 'Auto'
        ) -> int:
    """
    Plots content given in data_plotted, no figure setup
    INPUT:
    data_plotted: data to be plotted, DataFrame
    n_fig: running figure numbering
    labels: labels for x- and y-axis
    fig_size: figure size in inches
    font_size: self-explanatory
    xlimits: limits for x-axis
    ylimits: limits for y-axis
    leg_place: coordinates for anchoring the legend box
    OUTPUT:
    n_fig: running figure numbering
    """
    plt.rcParams.update({'font.size': font_size})
    plt.rcParams.update({'mathtext.default': 'regular'})

    fig = plt.figure(n_fig, figsize=(fig_size[0], fig_size[1]))
    n_fig += 1
    ax = fig.add_subplot()
    ind = data_plotted.index
    names = data_plotted.columns

    for i in names:
        ax.plot(ind, data_plotted.loc[:, i], label=i)

    if labels != 'No':
        plt.xlabel(labels[0])
        plt.ylabel(labels[1])
    if xlimits != 'Auto':
        plt.xlim(xlimits)
    if ylimits != 'Auto':
        plt.ylim(ylimits)
        
    if leg_place == 'Auto':
        ax.legend()
    else:
        ax.legend(bbox_to_anchor=(leg_place[0], leg_place[1]))
    
    return n_fig


def plot_data_general_separate_ind(
        ind : list,
        data_plotted : pd.DataFrame | list,
        n_fig : int | float = 0,
        labels : list = 'No',
        fig_size : list = [15, 5],
        font_size : int | float = 12,
        limits : list = 'Auto',
        leg_place : list = 'Auto'
        ) -> int:
    """
    Plots content given in data_plotted with index given in ind
    INPUT:
    ind: index
    data_plotted: data to be plotted, DataFrame
    n_fig: running figure numbering
    labels: labels for x- and y-axis
    fig_size: figure size in inches
    font_size: self-explanatory
    leg_place: coordinates for anchoring the legend box
    OUTPUT:
    n_fig: running figure numbering
    """
    plt.rcParams.update({'font.size': font_size})
    plt.rcParams.update({'mathtext.default': 'regular'})

    fig = plt.figure(n_fig, figsize=(fig_size[0], fig_size[1]))
    n_fig += 1
    ax = fig.add_subplot()
    if len(ind) != len(data_plotted):
        n = np.array([int(i) for i in np.arange(0,len(data_plotted))])
        for i in n:
            ax.plot(ind, data_plotted[i], label={'Data', i+1})
    else:
        ax.plot(ind, data_plotted, label='Data')

    if labels != 'No':
        plt.xlabel(labels[0])
        plt.ylabel(labels[1])
    if limits != 'Auto':
        plt.xlim(limits[0])
        plt.ylim(limits[1])

    if leg_place == 'Auto':
        ax.legend()
    else:
        ax.legend(bbox_to_anchor=(leg_place[0], leg_place[1]))
    
    return n_fig


def plot_data_general_full(
        data_plotted : pd.DataFrame,
        colors: list = 'Auto',
        linestyles : list = 'Auto',
        grid: str = 'No',
        n_fig : int | float = 0,
        labels : list = 'No',
        fig_size : list = [15, 5],
        font_size : int | float = 12,
        xlimits : list = 'Auto',
        ylimits : list = 'Auto',
        leg_place : list = 'Auto',
        save_info : list = 'Auto'
        ) -> int:
    """
    Plots content given in data_plotted, no figure setup
    INPUT:
    data_plotted: data to be plotted, DataFrame
    n_fig: running figure numbering
    labels: labels for x- and y-axis
    fig_size: figure size in inches
    font_size: self-explanatory
    xlimits: limits for x-axis
    ylimits: limits for y-axis
    leg_place: coordinates for anchoring the legend box
    save_info: [file_name, resolution [dpi]]
    OUTPUT:
    n_fig: running figure numbering
    """
    plt.rcParams.update({'font.size': font_size})
    plt.rcParams.update({'mathtext.default': 'regular'})

    fig = plt.figure(n_fig, figsize=(fig_size[0], fig_size[1]))
    n_fig += 1
    ax = fig.add_subplot()
    ind = data_plotted.index
    names = data_plotted.columns
    j = 0
    for i in names:
        if colors != 'Auto':
            color = colors[j]
            ls = linestyles[j]
            ax.plot(ind, data_plotted.loc[:, i], color=color, ls=ls, label=i)
        else:
            ax.plot(ind, data_plotted.loc[:, i], label=i)
        j+=1

    if labels != 'No':
        plt.xlabel(labels[0])
        plt.ylabel(labels[1])
    if xlimits != 'Auto':
        plt.xlim(xlimits)
    if ylimits != 'Auto':
        plt.ylim(ylimits)

    if leg_place == 'Auto':
        ax.legend()
    else:
        ax.legend(bbox_to_anchor=(leg_place[0], leg_place[1]))

    if grid != 'No':
        ax.grid()

    if save_info != 'Auto':
        fig.savefig(save_info[0], dpi=save_info[1], bbox_inches='tight')

    return n_fig


def avg_hours(data_in):
    dt = data_in.index
    data_out = np.zeros(24)
    for i in range(24):
        data_out[i] = np.mean(data_in.loc[dt.hour==i])
    return data_out
