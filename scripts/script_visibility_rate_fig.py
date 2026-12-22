"""Per-landmark visibility rate (area and line only) computed from the dataset loaders."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dataset.MyDataset import get_test_dl, get_train_val_dl
from scripts.script_landmark_errors_fig import apply_plot_style, save_figure

# Subsets that the rate can be computed from. 'all' is train, val and test together.
SUBSETS = ('train', 'val', 'test', 'all')


# -----------------------------------------------------------------------------
# Data from the loaders
# -----------------------------------------------------------------------------
def drop_missing_loaders(loaders):
    """Helper for get_subset_loaders: keep the loaders that exist (empty subsets give None)."""
    return [loader for loader in loaders if loader is not None]


def get_subset_loaders(scans_df, params, transformations, subset):
    """
    Return the dataloaders that cover the requested subset.

    Args:
        scans_df (pd.DataFrame): Dataframe with the 'set' column (0 train, 1 val, 2 test).
        params (Namespace): Config object.
        transformations (Callable): Transformations of the dataset.
        subset (str): One of 'train', 'val', 'test', 'all'.

    Returns:
        list: One or more dataloaders.
    """
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got '{subset}'.")

    train_dl, val_dl = get_train_val_dl(scans_df, params, transformations=transformations)
    test_dl = get_test_dl(scans_df, params, transformations=transformations)
    loaders_by_subset = {
        'train': [train_dl],
        'val': [val_dl],
        'test': [test_dl],
        'all': [train_dl, val_dl, test_dl],
    }
    loaders = drop_missing_loaders(loaders_by_subset[subset])
    if len(loaders) == 0:
        raise ValueError(f"No scans found for the subset '{subset}'.")
    return loaders


def accumulate_batch_visibility(vis_t, visible_counts):
    """Helper for count_visible_scans: add one batch of vis_t with shape (B, L) to the per-landmark counts."""
    return visible_counts + vis_t.sum(dim=0).cpu()


def count_visible_scans(loaders, num_lmks, progress_bar=True):
    """
    Count in how many scans each landmark is visible, using vis_t of every batch.

    vis_t is ordered like lmks of the config, so entry i is landmark i.

    Returns:
        tuple: (visible_counts of shape (L,), number of scans).
    """
    visible_counts = torch.zeros(num_lmks)
    n_scans = 0
    for loader in loaders:
        for batch in tqdm(loader, disable=not progress_bar):
            vis_t = batch['vis_t']
            if vis_t.shape[1] != num_lmks:
                raise ValueError(f"vis_t has {vis_t.shape[1]} landmarks, the config has {num_lmks}.")
            visible_counts = accumulate_batch_visibility(vis_t, visible_counts)
            n_scans += vis_t.shape[0]
    return visible_counts.numpy(), n_scans


def compute_visibility_rate(visible_counts, n_scans):
    """Visibility rate in percent per landmark."""
    if n_scans == 0:
        raise ValueError("No scans were counted.")
    return 100.0 * visible_counts / n_scans


def save_rate_table(lmks, visible_counts, n_scans, rates, save_dir, stem):
    """Helper for create_visibility_rate_plot: write the numbers behind the figure to a CSV."""
    table = pd.DataFrame({
        'landmark': lmks,
        'n_scans': n_scans,
        'n_visible': visible_counts.astype(int),
        'visibility_rate': rates,
    })
    table.to_csv(os.path.join(save_dir, f'{stem}.csv'), index=False)
    return table


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------
def draw_visibility_area(axis, x_positions, rates, label):
    """Helper for create_visibility_rate_plot: filled area and line of the visibility rate."""
    axis.fill_between(x_positions, 0, rates, color='0.35', alpha=0.25, zorder=1)
    axis.plot(
        x_positions, rates, color='0.35', linewidth=1.8, marker='o',
        markersize=5, label=label, zorder=2
    )


def format_visibility_axis(axis, x_positions, lmks):
    """Helper for create_visibility_rate_plot: labels, limits and appearance of the axis."""
    axis.set_xticks(x_positions)
    axis.set_xticklabels(lmks, rotation=45, ha='right')
    axis.set_xlabel('Facial landmark')
    axis.set_ylabel('Visibility (%)')
    axis.set_ylim(0, 105)
    axis.margins(x=0.01)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.legend(loc='best', frameon=True, framealpha=0.95)


# -----------------------------------------------------------------------------
# Main figure
# -----------------------------------------------------------------------------
def create_visibility_rate_plot(save_dir, scans_df, params, transformations, subset='train', progress_bar=True):
    """
    Compute the visibility rate per landmark from the loaders and save the figure and a CSV.

    Args:
        save_dir (str): Output directory.
        scans_df (pd.DataFrame): Dataframe with the 'set' column.
        params (Namespace): Config object, params.lmks gives the landmark order.
        transformations (Callable): Transformations of the dataset.
        subset (str): 'train', 'val', 'test' or 'all'.
        progress_bar (bool): Show a progress bar while the loaders run.

    Returns:
        np.ndarray: Visibility rate in percent, ordered like params.lmks.
    """
    os.makedirs(save_dir, exist_ok=True)
    lmks = list(params.lmks)

    # Count visible landmarks over all batches of the chosen subset.
    loaders = get_subset_loaders(scans_df, params, transformations, subset)
    visible_counts, n_scans = count_visible_scans(loaders, len(lmks), progress_bar)
    rates = compute_visibility_rate(visible_counts, n_scans)

    stem = f'visibility_rate_{subset}'
    save_rate_table(lmks, visible_counts, n_scans, rates, save_dir, stem)

    # Same style and size as the landmark errors figure, without the bars.
    apply_plot_style()
    x_positions = np.arange(len(lmks))
    figure, axis = plt.subplots(figsize=(19, 8.5), constrained_layout=True)
    draw_visibility_area(axis, x_positions, rates, label=f'Visibility rate ({subset}, n={n_scans})')
    format_visibility_axis(axis, x_positions, lmks)
    save_figure(figure, save_dir, stem)
    plt.close(figure)
    return rates
