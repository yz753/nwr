import numpy as np

track_length = 200
num_position_bins = 100

# task-independent analysis params
num_phase_bins = 50
min_phase = 25    # cm
num_trials_to_compare_phase = 10
oversample = 2

# cleaning data params
min_rate = 1.0

# iteration params
n_null = 500
num_nulls_per_task = 100
nulls = ("shift", "pos")  # time-shift null, position-preserving surrogate
null_shift = 20.0  # s

# stats
alpha = 0.05

# candidate periods, evenly spaced in spatial frequency (a periodogram grid)
candidate_periods = np.sort(1 / np.arange(1 / track_length, 1 / min_phase, 1 / (oversample * num_trials_to_compare_phase * track_length)))
# periods indistinguishable from the position code within a block
track_length_harmonic_periods = np.abs(track_length / candidate_periods - np.round(track_length / candidate_periods)) < 0.5 / num_trials_to_compare_phase
