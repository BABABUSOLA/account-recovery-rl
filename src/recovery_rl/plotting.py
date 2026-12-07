"""Saving figures for the report."""
import os

import matplotlib.pyplot as plt


def save_figure(name, fig_dir="figures", dpi=200):
    """Save the current figure as a PNG (for slides and the notebook) and a PDF (for LaTeX)."""
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=dpi, bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, f"{name}.pdf"), bbox_inches="tight")
