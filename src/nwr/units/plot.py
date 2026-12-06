import matplotlib.pyplot as plt
import numpy as np
from nwr.metadata import Task_Info


def plot_heatmap(
    activity,
    times,
    test_blocks,
    reward_data,
    output,
):
    fig = plt.figure(figsize=(14, 7))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.6, 0.45, 10],
        width_ratios=[1, 0.025],
        hspace=0.03,
        wspace=0.02,
    )
    reward_ax = fig.add_subplot(grid[0, 0])
    block_ax = fig.add_subplot(
        grid[1, 0],
        sharex=reward_ax,
    )
    ax = fig.add_subplot(
        grid[2, 0],
        sharex=reward_ax,
    )
    cbar_ax = fig.add_subplot(grid[2, 1])

    session_start = test_blocks[0].start[0]
    relative_times = times - session_start
    
    session_end = test_blocks[2].end[-1]

    reward_colours = {
        "reward_received": "black",
        "reward_failed": "red",
    }

    for key, (reward_times, reward_values) in reward_data.items():
        within_session = (
            (reward_times >= session_start)
            & (reward_times <= session_end)
        )

        reward_ax.plot(
            reward_times[within_session] - session_start,
            reward_values[within_session],
            label=key,
            color=reward_colours[key],
            linewidth=0.35,
            drawstyle="steps-post",
        )

    reward_ax.set_xlim(
        relative_times[0],
        relative_times[-1],
    )

    reward_ax.set_ylim(-0.05, 1.05)

    # Remove all four borders.
    for spine in reward_ax.spines.values():
        spine.set_visible(False)

    # Remove x-axis and y-axis ticks, values and labels.
    reward_ax.set_xticks([])
    reward_ax.set_yticks([])
    reward_ax.set_xlabel("")
    reward_ax.set_ylabel("")

    # Remove tick marks completely.
    reward_ax.tick_params(
        axis="both",
        which="both",
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False,
    )

    # Remove the legend if one was previously created.
    legend = reward_ax.get_legend()
    if legend is not None:
        legend.remove()

    for block, block_style in Task_Info.test_block_colour_palette_dict.items():
        start = test_blocks[block].start[0]
        end = test_blocks[block].end[0]
        start -= session_start
        end -= session_start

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

    block_ax.set_xlim(
        relative_times[0],
        relative_times[-1],
    )
    block_ax.set_ylim(0, 1)
    block_ax.axis("off")

    limit = np.nanpercentile(
        np.abs(activity),
        99,
    )

    if not np.isfinite(limit) or limit == 0:
        limit = 1.0

    image = ax.imshow(
        activity,
        aspect="auto",
        interpolation="nearest",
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

    ax.set(
        xlabel="time (s)",
        ylabel="sorted units by tc in block 0",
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
