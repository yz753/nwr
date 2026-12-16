"""Cell-level nulls for distance tuning.

Each function returns, for num_nulls_per_task iterations, the best non-harmonic period
score of surrogate spikes. Taking the maximum over periods in every iteration means the
null includes the period search, so selecting each cell's best period does not bias p.

time-shift null:         is there any spike-distance relationship beyond chance?
position-surrogate null: is it more than a by-product of the cell's position code?
"""

import numpy as np

from .params import track_length, num_position_bins, num_nulls_per_task, null_shift, \
    candidate_periods, track_length_harmonic_periods
from .folding import fold, period_scores
from .prepare import spike_samples


def time_shift_null(prepared, cell, chunk):
    """The whole spike train circularly shifted in time (>= null_shift s; spikes past the
    session end wrap to the start). Preserves bursting, rate drift and behaviour."""
    rng = np.random.default_rng([cell, 0, chunk])
    pointer = prepared["spike_pointer"]
    times = prepared["spike_times"][pointer[cell]:pointer[cell + 1]]
    start, duration = prepared["session_start"], prepared["session_end"] - prepared["session_start"]

    maxima = np.empty(num_nulls_per_task)
    for i in range(num_nulls_per_task):
        shifted = start + (times - start + rng.uniform(null_shift, duration - null_shift)) % duration
        samples = spike_samples(prepared, shifted)
        scores = period_scores(prepared["occupancy_travel"][samples], prepared["occupancy_trial"][samples],
                               prepared["phase_occupancies"], candidate_periods, prepared["context"])
        maxima[i] = np.nanmax(np.where(track_length_harmonic_periods, np.nan, scores))
    return maxima


def position_surrogate_null(prepared, cell, chunk):
    """Poisson spikes generated from the cell's position code alone (mean position tuning
    x per-trial rate), along the animal's real trajectory."""
    rng = np.random.default_rng([cell, 1, chunk])
    n_trials, dt = prepared["n_trials"], prepared["dt"]
    occupancy_position, occupancy_trial = prepared["occupancy_position"], prepared["occupancy_trial"]

    # ---- the cell's position model ----
    pointer = prepared["spike_pointer"]
    samples = spike_samples(prepared, prepared["spike_times"][pointer[cell]:pointer[cell + 1]])
    counts = fold(occupancy_position[samples], occupancy_trial[samples], n_trials, track_length, num_position_bins)
    occupancy = prepared["position_occupancy"]
    with np.errstate(invalid="ignore", divide="ignore"):
        position_map = np.where(occupancy > 0, counts / occupancy, np.nan)
    mean_tuning = np.nan_to_num(np.nanmean(position_map, axis=0))
    trial_gain = np.nan_to_num(np.nanmean(position_map, axis=1) / np.nanmean(position_map))

    # expected spikes on every occupancy sample
    position_bin = np.minimum((occupancy_position / track_length * num_position_bins).astype(int),
                              num_position_bins - 1)
    expected = mean_tuning[position_bin] * trial_gain[occupancy_trial] * dt

    # ---- surrogate spike trains ----
    maxima = np.empty(num_nulls_per_task)
    for i in range(num_nulls_per_task):
        samples = np.repeat(np.arange(len(expected)), rng.poisson(expected))
        scores = period_scores(prepared["occupancy_travel"][samples], occupancy_trial[samples],
                               prepared["phase_occupancies"], candidate_periods, prepared["context"])
        maxima[i] = np.nanmax(np.where(track_length_harmonic_periods, np.nan, scores))
    return maxima
