"""
because many tasks are devided on eddie to process individual cells & iterations, convert necessary components in nwb to npz first.
"""

import numpy as np
import pynapple as nap
from pynwb import NWBHDF5IO

from spatial_manifolds.data.session import clip_trials
from nwr.io.nwb import get_units_input
from .params import (track_length, num_position_bins, num_phase_bins,
                     num_trials_to_compare_phase, min_rate, candidate_periods)
from .folding import fold
from nwr.plots.trials import label_trials

# intervals kept for the figures, each saved as <name>_start / <name>_end
plot_intervals = ("trial", "stationary", "test_block", "reward_received", "reward_failed", "none")


def spike_samples(prepared, spike_times):
    """Index of the occupancy sample each spike falls on.
    Spikes outside the moving, within-trial epochs are dropped."""
    epoch = np.searchsorted(prepared["epoch_start"], spike_times, side="right") - 1
    inside = (epoch >= 0) & (spike_times < prepared["epoch_end"][epoch])
    sample = np.searchsorted(prepared["occupancy_time"], spike_times[inside], side="right") - 1
    return np.maximum(sample, 0)


def prepare_session(nwb_path, output_path):
    """Clip trials to the ephys, keep movement within trials, apply the firing-rate floor."""
    with NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True) as io:
        nwb = nap.NWBFile(io.read())
        spikes = nwb["units"]
        position, travel, moving = nwb["P"], nwb["travel"], nwb["moving"]
        # if 'travel' is absent: travel = (trial_number - 1) * track_length + P
        behaviour = get_units_input(nwb, next(iter(spikes.keys())))

        # drop trials that have behaviour data but no ephys data
        trials, original_trial_idx = clip_trials(nwb["trials"].as_dataframe(), spikes)

        # movement within the kept trials; every map and spike is restricted to these epochs
        epochs = nap.IntervalSet(start=trials.start.values, end=trials.end.values).intersect(moving)
        position_moving = position.restrict(epochs)

        prepared = {
            "occupancy_time": position_moving.t,
            "occupancy_position": position_moving.d,
            "occupancy_travel": position_moving.value_from(travel).d,
            "occupancy_trial": np.searchsorted(trials.start.values, position_moving.t, side="right") - 1,
            "epoch_start": epochs.start,
            "epoch_end": epochs.end,
        }

        # ---- intervals for the figures (same rows as the unit heatmap) ----
        reward_received_blocks, reward_failed_blocks, none_blocks = label_trials(nwb)
        intervals = {
            "trial": nap.IntervalSet(start=trials.start.values, end=trials.end.values),
            "stationary": position.time_support.set_diff(moving),
            "test_block": behaviour["test_block"],
            "reward_received": reward_received_blocks,
            "reward_failed": reward_failed_blocks,
            "none": none_blocks,
        }
        for name in plot_intervals:
            prepared[f"{name}_start"] = intervals[name].start
            prepared[f"{name}_end"] = intervals[name].end

        dt = float(np.median(np.diff(position.t)))
        unit_ids = np.array(list(spikes.keys()))
        spike_times = [spikes[unit].t for unit in unit_ids]

    n_trials = len(trials)

    # ---- firing-rate floor: mean of each cell's trial x position rate map ----
    occupancy = fold(prepared["occupancy_position"], prepared["occupancy_trial"],
                     n_trials, track_length, num_position_bins) * dt
    mean_rates = []
    for times in spike_times:
        samples = spike_samples(prepared, times)
        counts = fold(prepared["occupancy_position"][samples], prepared["occupancy_trial"][samples],
                      n_trials, track_length, num_position_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_rates.append(np.nanmean(np.where(occupancy > 0, counts / occupancy, np.nan)))
    keep = np.where(np.array(mean_rates) >= min_rate)[0]

    # ---- spike times of kept cells, concatenated; cell c is spike_times[pointer[c]:pointer[c + 1]] ----
    kept_times = [spike_times[i] for i in keep]
    all_times = np.concatenate(spike_times)
    np.savez(
        output_path,
        **prepared,
        n_trials=n_trials,
        dt=dt,
        original_trial_idx=np.asarray(original_trial_idx),
        session_start=all_times.min(),
        session_end=all_times.max(),
        unit_ids=unit_ids[keep],
        spike_times=np.concatenate(kept_times + [np.empty(0)]),
        spike_pointer=np.r_[0, np.cumsum([len(t) for t in kept_times])],
        n_cells=len(keep),
    )


def load_prepared(path):
    """prepared.npz, plus trial blocks and occupancy maps for the track and every candidate period."""
    prepared = dict(np.load(path))
    n_trials = prepared["n_trials"] = int(prepared["n_trials"])
    dt = prepared["dt"] = float(prepared["dt"])
    travel, trial = prepared["occupancy_travel"], prepared["occupancy_trial"]

    # blocks of trials within which distance phase is compared; the remainder joins the last block
    prepared["context"] = np.minimum(np.arange(n_trials) // num_trials_to_compare_phase,
                                     max(n_trials // num_trials_to_compare_phase - 1, 0))

    # occupancy (s) per trial x bin: on the track, and folded on every candidate period
    prepared["position_occupancy"] = fold(prepared["occupancy_position"], trial,
                                          n_trials, track_length, num_position_bins) * dt
    prepared["phase_occupancies"] = [fold(travel, trial, n_trials, period, num_phase_bins) * dt
                                     for period in candidate_periods]
    return prepared
