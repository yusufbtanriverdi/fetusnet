#!/usr/bin/env python3
"""Per-landmark d-mean bars (inter-observer vs ours) with a low-opacity visibility area."""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
LANDMARKS = [
    'prn', 'enL', 'enR', 'pg', 'n', 'sn', 'sl', 'li', 'ls', 'acL',
    'acR', 'cphL', 'cphR', 'chR', 'chL', 'aR', 'aL', 'exL', 'exR'
]
OURS_ERRORS = np.array([
    1.35, 1.77, 1.59, 2.25, 1.49, 1.24, 1.89, 2.03, 1.35, 1.81,
    1.64, 2.07, 1.71, 2.64, 2.46, 1.67, 1.83, 3.45, 4.32
])
VISIBILITY = np.array([
    90.37, 82.96, 82.22, 62.22, 97.78, 91.11, 58.15, 62.50, 84.44,
    80.00, 83.33, 60.37, 57.40, 41.48, 45.56, 84.82, 80.74, 8.55, 7.27
])

# Approximate landmark-wise values digitised from Fig. 3b of Gonzalez-Aranceta
# et al. (2024), reordered to match the model-results table.
INTER_OBSERVER_ERRORS = np.array([
    0.93, 2.05, 1.95, 2.60, 1.06, 0.98, 1.28, 0.91, 0.94, 1.55,
    1.58, 1.29, 1.25, 1.45, 1.50, 1.12, 1.18, 2.55, 2.52
])


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------
def apply_plot_style():
    """Helper for create_landmark_errors_plot: set the project seaborn theme."""
    sns.set_style(
        'whitegrid',
        {'font.family': 'sans-serif', 'font.sans-serif': 'Verdana'}
    )
    sns.set_theme(
        'paper',
        'whitegrid',
        font_scale=2,
        palette='husl'
    )


def get_bar_colors():
    """Helper for create_landmark_errors_plot: return (inter_observer_color, ours_color)."""
    colors = sns.color_palette('husl', 2)
    return colors[1], colors[0]


def get_bar_positions(num_landmarks, bar_width):
    """Helper for create_landmark_errors_plot: landmark centres and the two adjacent bar positions."""
    centers = np.arange(num_landmarks)
    return centers, centers - bar_width / 2, centers + bar_width / 2


def format_error_axis(axis, x_positions):
    """Helper for create_landmark_errors_plot: set the primary error-axis labels and appearance."""
    axis.set_xticks(x_positions)
    axis.set_xticklabels(LANDMARKS, rotation=45, ha='right')
    axis.set_xlabel('Facial landmark')
    axis.set_ylabel('d-mean (mm)')
    axis.set_ylim(0, 5.25)
    axis.margins(x=0.01)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)


def add_visibility_area(axis, x_positions):
    """Helper for create_landmark_errors_plot: very low-opacity visibility area behind the bars."""
    visibility_axis = axis.twinx()
    visibility_axis.fill_between(
        x_positions, 0, VISIBILITY, color='0.35', alpha=0.09,
        label='Visibility rate', zorder=0
    )
    visibility_axis.plot(
        x_positions, VISIBILITY, color='0.35', linewidth=1.2,
        alpha=0.40, zorder=1
    )
    visibility_axis.set_ylabel('Visibility (%)', color='0.35')
    visibility_axis.set_ylim(0, 105)
    visibility_axis.tick_params(axis='y', colors='0.35')
    visibility_axis.grid(False)
    visibility_axis.set_zorder(0)
    visibility_axis.patch.set_visible(False)
    return visibility_axis


def compose_legend(axis, visibility_axis):
    """Helper for create_landmark_errors_plot: one legend from the error and visibility axes."""
    handles, labels = axis.get_legend_handles_labels()
    vis_handles, vis_labels = visibility_axis.get_legend_handles_labels()
    axis.legend(
        handles + vis_handles, labels + vis_labels,
        loc='best', frameon=True, framealpha=0.95, ncol=2
    )


def save_figure(figure, save_dir, stem):
    """Helper for create_landmark_errors_plot: save the figure as PNG and SVG into save_dir."""
    os.makedirs(save_dir, exist_ok=True)
    figure.savefig(os.path.join(save_dir, f'{stem}.png'), dpi=600, bbox_inches='tight')
    figure.savefig(os.path.join(save_dir, f'{stem}.svg'), bbox_inches='tight')


# -----------------------------------------------------------------------------
# Main figure
# -----------------------------------------------------------------------------
def create_landmark_errors_plot(save_dir, **kwargs):
    """Draw adjacent inter-observer and proposed-method bars and save them into save_dir."""
    apply_plot_style()
    bar_width = 0.30
    inter_observer_color, ours_color = get_bar_colors()
    x_positions, inter_x, ours_x = get_bar_positions(len(LANDMARKS), bar_width)

    figure, axis = plt.subplots(figsize=(19, 8.5), constrained_layout=True)
    visibility_axis = add_visibility_area(axis, x_positions)

    # Both bars are centred symmetrically around each landmark tick.
    axis.bar(
        inter_x, INTER_OBSERVER_ERRORS, width=bar_width,
        color=inter_observer_color, alpha=0.60, edgecolor='white',
        linewidth=0.7, label='Inter-observer error', zorder=3
    )
    axis.bar(
        ours_x, OURS_ERRORS, width=bar_width,
        color=ours_color, edgecolor='white', linewidth=0.7,
        label='Ours', zorder=5
    )

    format_error_axis(axis, x_positions)
    compose_legend(axis, visibility_axis)
    save_figure(figure, save_dir, 'landmark_errors')
    plt.close(figure)


if __name__ == '__main__':
    create_landmark_errors_plot(save_dir='assets')
