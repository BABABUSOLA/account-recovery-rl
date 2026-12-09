"""Saving figures for the report."""
import os

import matplotlib.pyplot as plt
import numpy as np


def save_figure(name, fig_dir="figures", dpi=200):
    """Save the current figure as a PNG (for slides and the notebook) and a PDF (for LaTeX)."""
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=dpi, bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, f"{name}.pdf"), bbox_inches="tight")


def heatmap(ax, values, row_labels, col_labels, cmap="viridis", vmin=None, vmax=None, fmt="{:.2f}"):
    """Draw an annotated heat map; NaN cells are left blank, so two calls can share one axis (e.g. two colormaps)."""
    values = np.asarray(values, dtype=float)
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=8)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isnan(values[i, j]):
                continue
            r, g, b, _ = im.cmap(im.norm(values[i, j]))
            ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=7,
                    color="black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white")
    return im
