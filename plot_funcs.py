import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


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
