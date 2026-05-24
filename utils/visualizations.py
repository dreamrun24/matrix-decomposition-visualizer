"""Visualization utilities for matrix heatmaps."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_heatmap(matrix: np.ndarray, title: str):
    """Create a heatmap figure for a matrix.

    Complex-valued matrices can appear in eigen decomposition. Heatmaps need
    real numbers, so we plot magnitudes when complex values are present.
    """
    display_matrix = np.abs(matrix) if np.iscomplexobj(matrix) else matrix

    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        display_matrix,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        cbar=True,
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("Columns")
    axis.set_ylabel("Rows")
    figure.tight_layout()
    return figure

