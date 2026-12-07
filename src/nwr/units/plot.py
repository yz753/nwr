import matplotlib.pyplot as plt
import numpy as np
from nwr.metadata import Task_Info
import pynapple as nap
from pathlib import Path
from nwr.plots.fill_intervals import fill_intervals
from matplotlib.patches import Patch


reward_keys = ("reward_received", "reward_failed", "none")

reward_display_names = {
    "reward_received": "stopping in RZ",
    "reward_failed": "not stopping in RZ",
    "none": "unclassified",
}

def _style_behaviour_axis(ax, label, handles, ncol=1, fontsize=8):
    """Add a horizontal row label on the left and a legend on the right of a behaviour axis."""
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Row label, right-aligned against the left edge of the axis
    ax.text(
        -0.005, 0.5, label,
        transform=ax.transAxes,
        ha="right", va="center",
        fontsize=fontsize + 1,
    )

    # Legend just outside the right edge of the axis
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.005, 0.5),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=1.2,
        handleheight=0.8,
        labelspacing=0.2, 
        borderaxespad=0,
        columnspacing=1.0,
    )


def _is_non_empty(intervals) -> bool:
    """True if an IntervalSet exists and contains at least one interval."""
    return intervals is not None and len(intervals) > 0


def _legend_handles(items, colours, display_names=None, skip_empty=True):
    """Build legend patches for a behaviour row.

    items:         iterable of (key, IntervalSet) pairs
    colours:       dict mapping key -> colour
    display_names: dict mapping key -> legend text (defaults to the key)
    skip_empty:    leave out entries whose IntervalSet is empty
    """
    display_names = display_names or {}
    return [
        Patch(
            facecolor=colours[key],
            label=display_names.get(key, key.replace("_", " ")),
        )
        for key, intervals in items
        if not skip_empty or _is_non_empty(intervals)
    ]


def _plot_interval_spans(ax, items, colours, session_start, session_end, y_range=(0, 1)):
    """Draw each non-empty IntervalSet as a horizontal bar on ax."""
    for key, intervals in items:
        if not _is_non_empty(intervals):
            continue
        spans = fill_intervals(intervals, session_start, session_end)
        if spans:
            ax.broken_barh(
                spans,
                y_range,
                facecolors=colours[key],
                edgecolors="none",
            )


def plot_heatmap(
    activity,
    times,
    test_blocks: nap.IntervalSet,
    reward_intervals: tuple[nap.IntervalSet, nap.IntervalSet, nap.IntervalSet], # reward_received_blocks, reward_failed_blocks, none_blocks
    output: str | Path,
    sorting_method: str,
    stationary_interval: nap.IntervalSet,
) -> None:
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(
        4,
        2,
        height_ratios=[0.4, 0.4, 0.45, 10],
        width_ratios=[1, 0.025],
        hspace=0.03,
        wspace=0.02,
    )
    stationary_ax = fig.add_subplot(grid[0, 0])
    reward_ax = fig.add_subplot(grid[1, 0], sharex=stationary_ax)
    block_ax = fig.add_subplot(grid[2, 0], sharex=stationary_ax)
    ax = fig.add_subplot(grid[3, 0], sharex=stationary_ax)
    cbar_ax = fig.add_subplot(grid[3, 1])

    session_start = test_blocks[0].start[0]
    session_end = test_blocks[2].end[-1]
    relative_times = np.asarray(times) - session_start
    
    # plot 2 behavioural traces: stationary and stops in RZ
    stationary_items = [("stationary", stationary_interval)]
    stationary_colours = {"stationary": "black"}

    reward_items = list(zip(reward_keys, reward_intervals))
    reward_colours = Task_Info.reward_label_colour_palette_dict

    _plot_interval_spans(stationary_ax, stationary_items, stationary_colours,
                         session_start, session_end)
    _plot_interval_spans(reward_ax, reward_items, reward_colours,
                         session_start, session_end)

    _style_behaviour_axis(
        stationary_ax,
        "movement",
        _legend_handles(stationary_items, stationary_colours),
    )
    _style_behaviour_axis(
        reward_ax,
        "trial\noutcome",
        _legend_handles(reward_items, reward_colours, reward_display_names),
    )
    
    # plot test block segregation
    for block, block_style in Task_Info.test_block_colour_palette_dict.items():
        start = test_blocks[block].start[0] - session_start
        end = test_blocks[block].end[0] - session_start

        block_ax.axvspan(
            start,
            end,
            color=block_style["colour"],
        )

        block_ax.text(
            (start + end) / 2,
            0.5,
            block_style["label"],
            ha="center",
            va="center",
            color="black",
        )

    block_ax.set_ylim(0, 1)
    block_ax.axis("off")

    # plot z scored neural activity heatmap
    limit = np.nanpercentile(
        np.abs(activity),
        90,
    )

    if not np.isfinite(limit) or limit == 0:
        limit = 1.0

    image = ax.imshow(
        activity,
        aspect="auto",
        # interpolation="nearest",
        cmap="magma",
        vmin=-limit,
        vmax=limit,
        extent=(
            relative_times[0],
            relative_times[-1],
            len(activity),
            0,
        ),
    )

    # shared x axis
    ax.set_xlim(relative_times[0], relative_times[-1])
    ax.set(
        xlabel="time (s)",
        ylabel=f"sorted units by {sorting_method} in block 0",
    )

    fig.colorbar(
        image,
        cax=cbar_ax,
        label="z-scored firing rate",
    )

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)
