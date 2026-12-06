'''Due to the number of units, heatmap without grouping neurons can be messy. This lists many grouping methods we can use.'''

import numpy as np
import pynapple as nap
from rastermap import Rastermap
from nwr.io.nwb import get_units_input
from scipy.stats import zscore
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
import pandas as pd
from pathlib import Path
import re

def _input(nwbfile):
    '''from nwbfile to all the inputs needed for all sorting methods'''
    units = nwbfile["units"]
    unit_activity_dict = get_units_input(
        nwbfile,
        next(iter(units.keys())), # unit id doesn't matter
    )

    if unit_activity_dict["training_or_test"] != "test":
        raise ValueError(f"This nwb file is a training day file.")

    position = unit_activity_dict["P"]
    test_blocks = unit_activity_dict["test_block"]
    
    return units, position, test_blocks

#----------------------------------------------------------------------------------------------------------

def sort_by_raster_map(nwbfile, bin_size=0.5, smooth_sigma=1):
    units, position, test_block_interval = _input(nwbfile)
    all_counts = units.count(bin_size=bin_size)
    all_smoothed = all_counts.smooth(std=smooth_sigma)
    block0_counts = units.count(bin_size=bin_size, ep=test_block_interval[0]).values

    # z score
    all_z = np.nan_to_num(zscore(all_smoothed.values, axis=0, nan_policy="omit"), nan=0)
    block0_z = np.nan_to_num(zscore(block0_counts, axis=0, nan_policy="omit"), nan=0)

    model = Rastermap(
        n_clusters=50,
        n_PCs=80,
        locality=0.75,
        time_lag_window=5,
        grid_upsample=10,
    ).fit(block0_z.T)

    sorted_activity = all_z.T[model.isort]
    return (
        sorted_activity,
        np.asarray(all_smoothed.t),
        test_block_interval,
    )

#----------------------------------------------------------------------------------------------------------

def sort_by_ramps(
    nwbfile, ramps_csv, bin_size=0.5, smooth_sigma=1,
    trial_type=1, test_block=0,
):
    '''sort units by ramp type (++, +-, -+, --, +/, -/, /+, /-) (block 0, nb trials, then sort the rest (//) by rastermap)'''
    ramps_df = pd.read_csv(ramps_csv)
    units, position, test_block_interval = _input(nwbfile)
    source = getattr(getattr(nwbfile, 'nwb', nwbfile), 'container_source', None)
    match = re.search(r'sub-(M\d+)_ses-(D\d+)(?:_|\.)', Path(source).name) if source else None
    mouse, day = match.groups()
    
    selected = ramps_df.loc[
        (ramps_df['mouse'] == mouse)
        & (ramps_df['day'] == day)
        & (ramps_df['session'] == 'VR')
        & (ramps_df['trial_type'] == trial_type)
        & (ramps_df['test_block'] == test_block)
    ]
    
    block = test_block_interval[test_block_interval['type'] == test_block]
    
    smoothed = units.count(bin_size=bin_size).smooth(std=smooth_sigma)
    unit_ids = np.asarray(smoothed.columns)
    labels = selected.set_index('unit_id')['ramp_type'].reindex(unit_ids).fillna('//').str.strip()
    ramp_types = ['++', '+-', '-+', '--', '+/', '-/', '/+', '/-']
    groups = [np.flatnonzero(labels.to_numpy() == kind) for kind in ramp_types]
    
    remaining = np.flatnonzero(~labels.isin(ramp_types).to_numpy()) # the units not in the ramp types list

    if len(remaining):
        counts = units.count(bin_size=bin_size, ep=block)
        baseline = counts.values[:, counts.columns.get_indexer(unit_ids[remaining])].T # remaining units × time

        variable = np.isfinite(baseline).all(axis=1) & (baseline.std(axis=1) > 0)
        active = remaining[variable]
        if len(active) >= 3:
            baseline_z = zscore(baseline[variable], axis=1)
            # rastermap sorting
            model = Rastermap(
                n_clusters=min(50, len(active)),
                n_PCs=min(80, len(active) - 1, baseline_z.shape[1] - 1),
                locality=0.75,
                time_lag_window=min(5, baseline_z.shape[1] - 1),
                grid_upsample=10 if len(active) >= 10 else 0,
                mean_time=False,
            ).fit(baseline_z)
            active = active[model.isort]
        groups.extend([active, remaining[~variable]])

    order = np.concatenate(groups)
    activity = np.nan_to_num(zscore(smoothed.values, axis=0, nan_policy='omit'), nan=0)
    
    return (activity.T[order], 
            np.asarray(smoothed.t), 
            test_block_interval
    )

#----------------------------------------------------------------------------------------------------------

def sort_by_corr(
    nwbfile,
    bin_size=0.5,
    smooth_sigma=1,
):
    '''sort units by the similarity of their activity in block 0 (hierarchical clustering on correlations)'''
    units, position, test_blocks = _input(nwbfile)
    unit_ids = np.asarray(list(units.keys()))

    # block 0 activity, smoothed, units × time
    block0_activity = units.count(
        bin_size,
        ep=test_blocks[0],
    ).smooth(std=smooth_sigma).values.T

    # pairwise correlation between units in block 0
    # units with no spikes in block 0 have zero variance -> NaN correlations; set to 0
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(block0_activity)
    corr = np.nan_to_num(corr, nan=0)
    np.fill_diagonal(corr, 1)

    # correlation -> distance, then hierarchical clustering
    dist = np.clip(1 - corr, 0, 2)
    np.fill_diagonal(dist, 0)
    Z = linkage(
        squareform(dist, checks=False),
        method="average",
        optimal_ordering=True,  # neighbouring leaves are as similar as possible
    )
    order = leaves_list(Z)

    # display activity for all timepoints (scale is irrelevant after z-scoring)
    smoothed_counts = units.count(bin_size).smooth(std=smooth_sigma)
    activity = smoothed_counts.values.T
    activity = zscore(activity, axis=1, nan_policy="omit")
    activity = np.nan_to_num(activity, nan=0)

    return (
        activity[order],
        np.asarray(smoothed_counts.t),
        test_blocks,
    )


#----------------------------------------------------------------------------------------------------------
    
def sort_by_mean_activity_change(nwbfile, bin_size=0.5, smooth_sigma=1):
    '''very simple sorting, compute mean avtivity in block 0 and block 1, sort by the difference'''
    units, position, test_block_interval = _input(nwbfile)
    unit_ids = np.asarray(units.index)
    
    # the specific duration of test blocks is slightly different per session
    dur0 = test_block_interval[0].tot_length()
    dur1 = test_block_interval[1].tot_length()
    
    # percent change in firing rate / block duration
    rate0 = np.array(
        [len(
            units[unit_id].restrict(
                test_block_interval[0]
                )
            ) for unit_id in unit_ids]
    ) / dur0
    rate1 = np.array(
        [len(
            units[unit_id].restrict(
                test_block_interval[1]
                )
            ) for unit_id in unit_ids]
    ) / dur1
    1
    # there might be units whose rate = 0 in block 0, in this case, use absolute change instead of percent change
    with np.errstate(divide="ignore", invalid="ignore"):
        percent_change = np.where(
            rate0 > 0,
            100 * (rate1 - rate0) / rate0,
            rate1 - rate0,
        )
    
    # sort in descending order
    sorted_indices = np.argsort(percent_change)[::-1]

    all_blocks_neural_counts = units.count(bin_size=bin_size).smooth(std=smooth_sigma).values.T
    all_blocks_neural_counts_zscore = zscore(
        all_blocks_neural_counts, 
        axis=1, 
        nan_policy="omit"
    )
    all_blocks_neural_counts_zscore = np.nan_to_num(all_blocks_neural_counts_zscore, nan=0)
    sorted_by_change = all_blocks_neural_counts_zscore[sorted_indices]
    
    return (
        sorted_by_change,
        np.asarray(units.count(bin_size=bin_size).smooth(std=smooth_sigma).t),
        test_block_interval,
    )