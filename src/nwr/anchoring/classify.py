"""Position- and distance-anchored classification of one cell's trials."""

import numpy as np
from scipy.optimize import minimize_scalar

from spatial_manifolds.anchoring.classifier import trial_cluster_labels
from .params import (track_length, num_position_bins, num_phase_bins, num_trials_to_compare_phase,
                     oversample, candidate_periods, track_length_harmonic_periods)
from .folding import fold, period_scores
from .prepare import spike_samples


def classify_cell(prepared, cell):
    """Position labels, period scan, best and refined period, and distance labels for one cell.

    labels: 1 anchored, 0 non-anchored, NaN unclassifiable (Harry's convention).
    """
    n_trials, dt, context = prepared["n_trials"], prepared["dt"], prepared["context"]
    occupancy_travel, occupancy_trial = prepared["occupancy_travel"], prepared["occupancy_trial"]

    # ---- this cell's spikes, as occupancy samples ----
    pointer = prepared["spike_pointer"]
    samples = spike_samples(prepared, prepared["spike_times"][pointer[cell]:pointer[cell + 1]])
    spike_position = prepared["occupancy_position"][samples]
    spike_travel = occupancy_travel[samples]
    spike_trial = occupancy_trial[samples]

    # ---- 1. position-anchored labels: Harry's classifier on 2 cm track maps ----
    counts = fold(spike_position, spike_trial, n_trials, track_length, num_position_bins)
    occupancy = prepared["position_occupancy"]
    with np.errstate(invalid="ignore", divide="ignore"):
        position_map = np.where(occupancy > 0, counts / occupancy, np.nan)
    position_labels = trial_cluster_labels(position_map)[0]

    # ---- 2. period scan; best period outside the track-harmonic bands ----
    scores = period_scores(spike_travel, spike_trial, prepared["phase_occupancies"],
                           candidate_periods, context)
    allowed = np.where(track_length_harmonic_periods, np.nan, scores)
    best = np.nanargmax(allowed)
    best_score, best_period = allowed[best], candidate_periods[best]

    # ---- 3. refine the period continuously between its two grid neighbours ----
    # the grid is even in frequency, so its step in period is period^2 * frequency step
    step = best_period ** 2 / (oversample * num_trials_to_compare_phase * track_length)
    negative_score = lambda period: -period_scores(
        spike_travel, spike_trial,
        [fold(occupancy_travel, occupancy_trial, n_trials, period, num_phase_bins) * dt],
        [period], context)[0]
    refined_period = minimize_scalar(
        negative_score,
        bounds=(max(best_period - step, candidate_periods[0]), min(best_period + step, track_length)),
        method="bounded",
    ).x
    cycles_per_track = track_length / refined_period
    if abs(cycles_per_track - round(cycles_per_track)) < 0.5 / num_trials_to_compare_phase:
        refined_period = best_period  # refinement slid into a harmonic band: keep the grid value

    # ---- 4. distance-anchored labels: classifier on phase maps, null and gate within blocks ----
    occupancy = fold(occupancy_travel, occupancy_trial, n_trials, refined_period, num_phase_bins) * dt
    counts = fold(spike_travel, spike_trial, n_trials, refined_period, num_phase_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        phase_map = np.where(occupancy > 0, counts / occupancy, np.nan)
    distance_labels = trial_cluster_labels(phase_map, context=context)[0]

    return dict(
        position_labels=position_labels,
        distance_labels=distance_labels,
        scores=scores,              # score at every candidate period
        best_score=best_score,      # compared with the cell-level nulls
        best_period=best_period,    # grid value
        refined_period=refined_period,
    )
