"""Shared utilities for cooperative agent demos."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
import seaborn as sns
import shutil


def configure_plt(fontsize=10, poster=True):
    """Configure matplotlib with TeX and seaborn."""
    rc('font', **{'family': 'sans-serif',
                  'sans-serif': ['Computer Modern Roman']})
    usetex = True if shutil.which('latex') else False
    params = {'axes.labelsize': fontsize,
              'font.size': fontsize,
              'legend.fontsize': fontsize,
              'xtick.labelsize': fontsize - 2,
              'ytick.labelsize': fontsize - 2,
              'text.usetex': usetex,
              'figure.figsize': (8, 6)}
    plt.rcParams.update(params)

    sns.set_palette('colorblind')
    sns.set_style("ticks")
    if poster:
        sns.set_context("poster")


def _plot_legend_apart(ax, figname, ncol=None):
    """Plot legend apart from figure."""
    if ncol is None:
        ncol = len(ax.lines)
    fig = plt.figure(figsize=(30, 4), constrained_layout=True)
    fig.legend(ax.lines, [line.get_label() for line in ax.lines], ncol=ncol,
               loc="upper center")
    fig.tight_layout()
    fig.savefig(figname, bbox_inches="tight")
    os.system("pdfcrop %s %s" % (figname, figname))
    return fig


def export_legend(legend, filename="legend.pdf"):
    fig = legend.figure
    fig.canvas.draw()
    bbox = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(filename, dpi="figure", bbox_inches=bbox)


def create_reward_structure(g=1.8):
    """Create IPD reward structure.
    
    Args:
        g: Incentive to cooperate
        
    Returns:
        rewards: 2x2 reward matrix where rewards[action1, action2] is player 1's reward
    """
    rewards = np.zeros((2, 2))
    rewards[0, 0] = 2  # Both defect
    rewards[1, 0] = g  # I cooperate, they defect
    rewards[0, 1] = 2 + g  # I defect, they cooperate
    rewards[1, 1] = 2 * g  # Both cooperate
    return rewards


def initialize_Q(rewards, gamma, bad_init=False):
    """Initialize Q-values at Nash equilibrium (always defect).
    
    Args:
        rewards: Reward matrix
        gamma: Discount factor
        bad_init: If True, scale Q-values by 0.5
        
    Returns:
        Q0: Initial Q-values of shape (2, 2, 2) for [state1, state2, action]
    """
    Q0 = np.zeros((2, 2, 2))
    for i in range(2):
        for j in range(2):
            Q0[i, j, 0] = (rewards[0, 0] + rewards[0, 1]) / (2 * (1 - gamma))
            Q0[i, j, 1] = (rewards[1, 0] + rewards[1, 1]) / 2
            Q0[i, j, 1] += gamma / (1 - gamma) * (rewards[0, 0] + rewards[0, 1]) / 2
    if bad_init:
        Q0 /= 2
    # Verify this is an always defect policy
    np.testing.assert_array_less(Q0[:, :, 1], Q0[:, :, 0])
    return Q0


def plot_q_learning_results(dict_res, list_epsilon, max_iter, title_suffix=""):
    """Plot Q-learning results showing evolution of Q-value differences.
    
    Args:
        dict_res: Dictionary mapping epsilon -> results array
        list_epsilon: List of epsilon values
        max_iter: Number of iterations
        title_suffix: Optional suffix for plot title
    """
    palette = sns.color_palette('colorblind')
    dict_color = {
        (0, 0): palette[0],
        (1, 1): palette[2],
        (0, 1): palette[1],
        (1, 0): palette[3]
    }
    
    dict_label = {
        (0, 0): r"$s= (\mathrm{D}, \mathrm{D})$",
        (1, 1): r"$s= (\mathrm{C}, \mathrm{C})$",
        (0, 1): r"$s= (\mathrm{D}, \mathrm{C})$",
        (1, 0): r"$s= (\mathrm{C}, \mathrm{D})$"
    }
    
    plt.close('all')
    configure_plt()
    
    # Use 2x2 grid for 4 epsilon values
    n_eps = len(list_epsilon)
    if n_eps == 4:
        nrows, ncols = 2, 2
        figsize = (12, 10)
    elif n_eps <= 2:
        nrows, ncols = 1, n_eps
        figsize = (12, 5)
    else:
        # Fallback for other numbers
        nrows = (n_eps + 1) // 2
        ncols = 2
        figsize = (9, 5 * nrows)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, sharex=True)
    
    # Flatten axes array for easy indexing
    if n_eps == 1:
        ax_flat = [axes]
    else:
        ax_flat = axes.flatten() if n_eps > 1 else [axes]
    
    x = np.arange(max_iter)
    for idx_epsilon, epsilon in enumerate(list_epsilon):
        ax = ax_flat[idx_epsilon]
        
        for (a1, a2) in [[0, 0], [1, 1], [0, 1], [1, 0]]:
            color = dict_color[a1, a2]
            label = dict_label[a1, a2]
            mean_ = dict_res[epsilon][:, :, a1, a2].mean(axis=0)
            std_ = dict_res[epsilon][:, :, a1, a2].std(axis=0)
            ax.plot(x, mean_, label=label, color=color)
            ax.fill_between(
                x, (mean_ - 1.96 * std_), (mean_ + 1.96 * std_),
                color=color, alpha=.3)
        
        ax.hlines(0, 0, max_iter, colors="black", linestyles="--")
        ax.set_title(r"$\epsilon = %.3f$" % epsilon)
        ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
        ax.set_xlabel("Iterations")
        
        # Add y-label to leftmost plots
        if idx_epsilon % ncols == 0:
            ax.set_ylabel(r"$Q_{s, \mathrm{C}} - Q_{s, \mathrm{D}}$")
        
        # Only add legend to first plot
        if idx_epsilon == 0:
            ax.legend(fontsize=13, frameon=False)
    
    plt.tight_layout()
    plt.show(block=False)
    return fig


def plot_selfplay_results(dict_res, list_epsilon, max_iter):
    """Plot self-play Q-learning results (only 3 unique states due to symmetry).
    
    Args:
        dict_res: Dictionary mapping epsilon -> results array
        list_epsilon: List of epsilon values
        max_iter: Number of iterations
    """
    palette = sns.color_palette('colorblind')
    dict_color = {
        (0, 0): palette[0],
        (1, 1): palette[2],
        (0, 1): palette[1]
    }
    
    dict_label = {
        (0, 0): r"$s= (\mathrm{D}, \mathrm{D})$",
        (1, 1): r"$s= (\mathrm{C}, \mathrm{C})$",
        (0, 1): r"$s= (\mathrm{D}, \mathrm{C})$"
    }
    
    plt.close('all')
    configure_plt()
    
    # Use similar layout to decentralized
    n_eps = len(list_epsilon)
    if n_eps == 3:
        nrows, ncols = 1, 3
        figsize = (14, 5)
    elif n_eps <= 2:
        nrows, ncols = 1, n_eps
        figsize = (12, 5)
    else:
        nrows = (n_eps + 1) // 2
        ncols = 2
        figsize = (9, 5 * nrows)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, sharex=True)
    
    # Flatten axes array for easy indexing
    if n_eps == 1:
        ax_flat = [axes]
    else:
        ax_flat = axes.flatten() if n_eps > 1 else [axes]
    
    x = np.arange(max_iter)
    for idx_epsilon, epsilon in enumerate(list_epsilon):
        ax = ax_flat[idx_epsilon]
        
        for (a1, a2) in [[0, 0], [1, 1], [0, 1]]:
            color = dict_color[a1, a2]
            label = dict_label[a1, a2]
            mean_ = dict_res[epsilon][:, :, a1, a2].mean(axis=0)
            std_ = dict_res[epsilon][:, :, a1, a2].std(axis=0)
            ax.plot(x, mean_, label=label, color=color)
            ax.fill_between(
                x, (mean_ - 1.96 * std_), (mean_ + 1.96 * std_),
                color=color, alpha=.3)
        
        ax.hlines(0, 0, max_iter, colors="black", linestyles="--")
        ax.set_title(r"$\epsilon = %.2f$" % epsilon)
        ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
        ax.set_xlabel("Iterations")
        
        # Add y-label to leftmost plots
        if idx_epsilon % ncols == 0:
            ax.set_ylabel(r"$Q_{s, \mathrm{C}} - Q_{s, \mathrm{D}}$")
        
        # Add legend to first plot
        if idx_epsilon == 0:
            ax.legend(fontsize=10, frameon=False)
    
    plt.tight_layout()
    plt.show(block=False)
    return fig

