"""Anchoring raster of one session, laid out like the unit heatmap."""

import matplotlib.pyplot as plt
import numpy as np
import pynapple as nap
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from nwr.metadata import Task_Info
from nwr.units.plot import (
    _legend_handles, _plot_interval_spans, _style_behaviour_axis,
    reward_display_names, reward_keys,
)

anchoring_colours = ["#ffeda0", "#a21612", "#fe9b18"]
anchoring_names = ["non-anchored", "track-anchored", "distance-anchored"]


def plot_session(output_dir, session):
    """<session>_anchoring.npz -> <session>_anchoring.png: behaviour rows above a cells x time
    raster in which each trial is one column coloured by its anchoring class."""
    results = np.load(output_dir / f"{session}_anchoring.npz")
    interval = lambda name: nap.IntervalSet(start=results[f"{name}_start"], end=results[f"{name}_end"])
    test_blocks = interval("test_block")
    session_start, session_end = test_blocks[0].start[0], test_blocks[2].end[-1]

    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(4, 1, height_ratios=[0.4, 0.4, 0.45, 10], hspace=0.03)
    stationary_ax = fig.add_subplot(grid[0])
    reward_ax = fig.add_subplot(grid[1], sharex=stationary_ax)
    block_ax = fig.add_subplot(grid[2], sharex=stationary_ax)
    ax = fig.add_subplot(grid[3], sharex=stationary_ax)

    # ---- behaviour rows: movement and trial outcome ----
    stationary_items = [("stationary", interval("stationary"))]
    stationary_colours = {"stationary": "black"}
    reward_items = [(key, interval(key)) for key in reward_keys]
    reward_colours = Task_Info.reward_label_colour_palette_dict

    _plot_interval_spans(stationary_ax, stationary_items, stationary_colours, session_start, session_end)
    _plot_interval_spans(reward_ax, reward_items, reward_colours, session_start, session_end)
    _style_behaviour_axis(stationary_ax, "movement",
                          _legend_handles(stationary_items, stationary_colours))
    _style_behaviour_axis(reward_ax, "trial\\noutcome",
                          _legend_handles(reward_items, reward_colours, reward_display_names))

    # ---- test blocks ----
    for block, block_style in Task_Info.test_block_colour_palette_dict.items():
        start = test_blocks[block].start[0] - session_start
        end = test_blocks[block].end[0] - session_start
        block_ax.axvspan(start, end, color=block_style["colour"])
        block_ax.text((start + end) / 2, 0.5, block_style["label"], ha="center", va="center", color="black")
    block_ax.set_ylim(0, 1)
    block_ax.axis("off")

    # ---- cell order: track-anchoring PC1 loading (high first), distance cells at the bottom ----
    state, distance_cells = results["anchoring_state"], results["distance_cells"]
    n_cells = len(state)
    loading = np.full(n_cells, -np.inf)
    loading[results["position_cells"]] = results["position_loadings"]
    order = np.lexsort((-loading, distance_cells))

    # ---- raster: one column per trial, from trial start to trial end ----
    edges = np.r_[results["trial_start"], results["trial_end"][-1]] - session_start
    cmap = ListedColormap(anchoring_colours)
    cmap.set_bad("white")                                   # unclassified trials
    ax.pcolormesh(edges, np.arange(n_cells + 1), np.ma.masked_invalid(state[order]),
                  cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N), rasterized=True)
    if distance_cells.any():
        ax.axhline(n_cells - distance_cells.sum(), color="black", linewidth=0.8)
    ax.set_ylim(n_cells, 0)
    ax.set_xlim(0, session_end - session_start)
    ax.set(xlabel="time (s)",
           ylabel="units sorted by track-anchoring PC1 loading\\n(distance cells below the line)")

    # ---- legend instead of a colour bar ----
    ax.legend(
        handles=[Patch(facecolor=c, edgecolor="grey", linewidth=0.5, label=l)
                 for c, l in zip(anchoring_colours, anchoring_names)],
        loc="upper left", bbox_to_anchor=(1.005, 1), frameon=False, fontsize=8,
        handlelength=1.2, handleheight=0.8, borderaxespad=0,
    )

    fig.savefig(output_dir / f"{session}_anchoring.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
