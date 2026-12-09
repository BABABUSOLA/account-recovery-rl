"""Saving figures for the report, with one consistent style.

Every figure goes through `save_figure`, which applies the same style just before saving:
readable font sizes, one color per policy across all figures, and no figure-level title
(the report's caption carries the message). Notebook cells need no changes.
"""
import os
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.offsetbox import DrawingArea, HPacker, TextArea
from matplotlib.patches import Patch
from matplotlib.text import Text

# Font sizes chosen so that labels stay readable when a figure is scaled to the page width.
REPORT_RC = {
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "legend.title_fontsize": 10,
    "figure.titlesize": 12,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
}
MIN_FONT_SIZE = 9  # no text in a saved figure is smaller than this
# Figures are drawn wider than they print. Text is enlarged in proportion to the drawing width
# (up to MAX_TEXT_SCALE), so that it prints at a readable size once the figure fits the page.
PRINT_WIDTH_IN = 6.5
MAX_TEXT_SCALE = 1.8

# One color per policy, used in every figure. Each pattern is matched against a plot's label
# (case-insensitive); a policy is recolored only if exactly one curve in that panel matches,
# so panels that compare several variants of the same policy keep their own colors.
POLICY_COLORS = [
    (r"^(ppo|ppo \(ours.*\)|ppo \(normal training\)|usual ppo|ppo, trained at the (measured share|published values)"
     r"|ppo, trained with everything on file|ppo trained at the data.*)$", "#1f4e9c"),  # PPO: dark blue
    (r"^(exact planner.*|planner\*?( \(.*\))?|best possible trade-off \(planner\))$", "#2e8b57"),  # the planner: green
    (r"^one-step planner.*$", "#8fbc8f"),  # one-step planner: light green
    (r"^fixed script.*$", "#e07b00"),  # fixed script: orange
    (r"^risk tiers.*$", "#b03a2e"),  # risk tiers: red
    (r"^naive.*$", "#7f7f7f"),  # Instagram-flaw flow: gray
    (r"^(masked )?double dqn.*$", "#7d3c98"),  # Double DQN: purple
    (r"^ppo-lagrangian.*$", "#17a2b8"),  # PPO-Lagrangian: teal
    (r"^triple-q.*$", "#c71585"),  # Triple-Q: magenta
]

# Several PPO seeds in one panel get shades of PPO's blue instead of unrelated colors.
PPO_SEED_PATTERN = r"^ppo seed (\d+)$"
PPO_SEED_SHADES = ["#1f4e9c", "#4a7fd0", "#8fb3e8", "#0b2a5c", "#6f97d8"]

# Legend names that should match the report's wording.
LABEL_RENAMES = {"PPO (ours)": "PPO"}


def apply_report_style():
    """Use the report's font sizes for every figure drawn from now on."""
    mpl.rcParams.update(REPORT_RC)


apply_report_style()


def _role_color(label):
    text = (label or "").strip().lower()
    if not text or text.startswith("_"):
        return None
    for pattern, color in POLICY_COLORS:
        if re.match(pattern, text):
            return color
    return None


def _paint(artist, color):
    """Recolor a line, a set of bars, or a set of points, keeping hollow markers hollow."""
    if isinstance(artist, Line2D):
        artist.set_color(color)
        if str(artist.get_markerfacecolor()).lower() != "none":
            artist.set_markerfacecolor(color)
        artist.set_markeredgecolor(color)
    elif isinstance(artist, ErrorbarContainer):
        data_line, caplines, barlinecols = artist.lines
        if data_line is not None:
            _paint(data_line, color)
        for line in caplines:
            line.set_color(color)
        for collection in barlinecols:
            collection.set_color(color)
    elif isinstance(artist, BarContainer):
        for patch in artist.patches:
            patch.set_facecolor(color)
    elif isinstance(artist, LineCollection):
        artist.set_color(color)
    elif isinstance(artist, Patch):
        artist.set_facecolor(color)
    elif isinstance(artist, PathCollection):
        if len(artist.get_facecolors()):
            artist.set_facecolor(color)
        if len(artist.get_edgecolors()):
            artist.set_edgecolor(color)


def _labeled_artists(ax):
    artists = [a for a in ax.get_lines() if not a.get_label().startswith("_")]
    artists += [c for c in ax.containers if isinstance(c, (BarContainer, ErrorbarContainer)) and not str(c.get_label()).startswith("_")]
    artists += [c for c in ax.collections if isinstance(c, PathCollection) and not c.get_label().startswith("_")]
    return artists


def _legend_entries(legend):
    """Yield (text, drawn artists) for each legend entry, whatever kind of marker it uses."""
    for packer in legend.findobj(match=HPacker):
        children = packer.get_children()
        if len(children) == 2 and isinstance(children[0], DrawingArea) and isinstance(children[1], TextArea):
            yield children[1].get_text(), children[0].get_children()


def _restyle(fig):
    for ax in fig.axes:
        artists = _labeled_artists(ax)
        colors = {}
        # 1. One color per policy, only where a policy appears once in a panel.
        by_color = {}
        for artist in artists:
            color = _role_color(artist.get_label())
            if color:
                by_color.setdefault(color, []).append(artist)
        for color, group in by_color.items():
            if len(group) == 1:
                colors[group[0].get_label()] = color
        # 2. Several PPO seeds: shades of PPO's blue.
        seeds = [a for a in artists if re.match(PPO_SEED_PATTERN, a.get_label().strip().lower())]
        seeds.sort(key=lambda a: int(re.match(PPO_SEED_PATTERN, a.get_label().strip().lower()).group(1)))
        for k, artist in enumerate(seeds):
            colors[artist.get_label()] = PPO_SEED_SHADES[k % len(PPO_SEED_SHADES)]
        for artist in artists:
            if artist.get_label() in colors:
                _paint(artist, colors[artist.get_label()])
        legend = ax.get_legend()
        if legend is not None:
            for text, drawn in _legend_entries(legend):
                if text in colors:
                    for artist in drawn:
                        _paint(artist, colors[text])
    # 3. Legend names that match the report.
    for legend in [ax.get_legend() for ax in fig.axes] + list(fig.legends):
        if legend is None:
            continue
        for text in legend.get_texts():
            if text.get_text() in LABEL_RENAMES:
                text.set_text(LABEL_RENAMES[text.get_text()])
    # 4. No figure title: the caption in the report says what the figure shows. A single-panel
    #    figure's panel title is its figure title; multi-panel figures keep their panel titles.
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    panels = [ax for ax in fig.axes if getattr(ax, "_colorbar", None) is None and ax.get_label() != "<colorbar>"]
    if len(panels) == 1:
        for loc in ("center", "left", "right"):
            panels[0].set_title("", loc=loc)
    # 5. No text smaller than the minimum.
    for text in fig.findobj(Text):
        if text.get_text() and text.get_fontsize() < MIN_FONT_SIZE:
            text.set_fontsize(MIN_FONT_SIZE)


def _wrap_long_labels(fig):
    """Wrap axis labels and panel titles that are wider than their panel; return True if any changed."""
    import textwrap
    renderer = fig.canvas.get_renderer()
    changed = False
    for ax in fig.axes:
        box = ax.get_window_extent(renderer)
        for label, room, size in [(ax.xaxis.label, box.width, "width"), (ax.title, box.width, "width"),
                                  (ax.yaxis.label, box.height, "height")]:
            text = label.get_text()
            if not text or "\n" in text:
                continue
            extent = getattr(label.get_window_extent(renderer), size)
            if extent > 1.02 * room:
                chars = max(10, int(len(text) * room / extent))
                label.set_text(textwrap.fill(text, chars))
                changed = True
    return changed


def _scale_for_print(fig):
    """Enlarge text, lines and markers of a wide figure, then re-lay out its panels."""
    scale = min(max(fig.get_figwidth() / PRINT_WIDTH_IN, 1.0), MAX_TEXT_SCALE)
    if scale <= 1.0:
        return
    for text in fig.findobj(Text):
        if text.get_text():
            text.set_fontsize(text.get_fontsize() * scale)
    thicker = scale ** 0.5
    for line in fig.findobj(Line2D):
        line.set_linewidth(line.get_linewidth() * thicker)
        line.set_markersize(line.get_markersize() * thicker)
    for ax in fig.axes:
        ax.tick_params(width=0.8 * thicker, length=3.5 * thicker)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.set_layout_engine("constrained")
            fig.canvas.draw()
            if _wrap_long_labels(fig):
                fig.canvas.draw()
    except Exception:
        try:
            fig.set_layout_engine(None)
            fig.tight_layout()
        except Exception:
            pass


def save_figure(name, fig_dir="figures", dpi=200, style=True):
    """Save the current figure as a PNG (for slides and the notebook) and a PDF (for LaTeX).

    With style=True (the default), the report style is applied first: readable fonts that are
    enlarged for wide figures, one color per policy, and no figure-level title.
    """
    os.makedirs(fig_dir, exist_ok=True)
    fig = plt.gcf()
    if style:
        _restyle(fig)
        _scale_for_print(fig)
    fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, f"{name}.pdf"), bbox_inches="tight")


def heatmap(ax, values, row_labels, col_labels, cmap="viridis", vmin=None, vmax=None, fmt="{:.2f}"):
    """Draw an annotated heat map; NaN cells are left blank, so two calls can share one axis (e.g. two colormaps)."""
    values = np.asarray(values, dtype=float)
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=10)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isnan(values[i, j]):
                continue
            r, g, b, _ = im.cmap(im.norm(values[i, j]))
            ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=9,
                    color="black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white")
    return im
