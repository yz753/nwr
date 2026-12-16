"""
folding by periods/phases
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from spatial_manifolds.anchoring.classifier import _mean_corr, SMOOTH_SIGMA, MIN_ACTIVITY


def fold(values, trial, n_trials, period, n_bins):
    """trials x bins count of samples, with values folded on period.
    Multiply by dt for occupancy (s); divide spike counts by occupancy for rate."""
    bins = np.minimum((np.mod(values, period) / period * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(trial * n_bins + bins, minlength=n_trials * n_bins)
    return counts.reshape(n_trials, n_bins).astype(float)


def period_scores(spike_travel, spike_trial, occupancies, periods, context):
    """Label-free consistency score of one cell's spikes folded on each period.

    occupancies: one trials x phase-bin occupancy map (s) per period.
    context: block index of each trial; trials are only compared within their block,
             so slow phase drift across the session is tolerated.
    score = median over trials of each trial's mean correlation with the others in its block.
    """
    scores = np.full(len(periods), np.nan)

    for i, (period, occupancy) in enumerate(zip(periods, occupancies)):
        n_trials, n_bins = occupancy.shape

        # rate map: spikes / time per phase bin, NaN where the bin was never visited
        counts = fold(spike_travel, spike_trial, n_trials, period, n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(occupancy > 0, counts / occupancy, np.nan)

        # Harry's NaN-aware gaussian smoothing, but circular because phase wraps around
        visited = np.isfinite(rate).astype(float)
        smoothed_rate = gaussian_filter1d(np.nan_to_num(rate), SMOOTH_SIGMA, axis=1, mode="wrap")
        smoothed_visited = gaussian_filter1d(visited, SMOOTH_SIGMA, axis=1, mode="wrap")
        with np.errstate(invalid="ignore", divide="ignore"):
            smoothed = np.where(smoothed_visited > 1e-8, smoothed_rate / smoothed_visited, 0.0)

        # within-block consistency of the active trials
        active = smoothed.sum(axis=1) > MIN_ACTIVITY
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation = np.corrcoef(smoothed[active])
            scores[i] = np.nanmedian(_mean_corr(correlation, context[active]))

    return scores
