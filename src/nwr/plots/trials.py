'''label trials from nwb files based on stopping inside RZ or not'''

from pathlib import Path
import pynapple as nap
from pynwb import NWBHDF5IO
import pandas as pd
import numpy as np


def _check_reward_labels(nwbfile):
    def per_trial_summary(tsd, trials):
        """Count frames and non-zero frames of a Tsd within each trial."""
        trial_idx = trials.in_interval(tsd)
        df = pd.DataFrame({"v": tsd.values, "trial": trial_idx})
        df = df.dropna(subset=["trial"])
        df["trial"] = df["trial"].astype(int)
        df["nonzero"] = df["v"] > 0

        s = df.groupby("trial").agg(
            n_frames=("v", "size"),
            n_nonzero=("nonzero", "sum"),
            vmax=("v", "max"),
        )
        return s.reindex(np.arange(len(trials)))
    
    reward_received = nwbfile['reward_received']
    reward_failed = nwbfile['reward_failed']
    trials = nwbfile['trials']
    
    reward_received_s = per_trial_summary(reward_received, trials)
    reward_failed_s = per_trial_summary(reward_failed, trials)
    
    summary = pd.DataFrame({
        "start": trials.start,
        "end": trials.end,
        "n_frames": reward_received_s["n_frames"].fillna(0).astype(int),
        "reward_received_nonzero": reward_received_s["n_nonzero"].fillna(0).astype(int),
        "reward_failed_nonzero": reward_failed_s["n_nonzero"].fillna(0).astype(int),
    })

    reward_received_any = summary["reward_received_nonzero"] > 0
    reward_failed_any = summary["reward_failed_nonzero"] > 0
    violations = summary[reward_received_any & reward_failed_any]

    if len(violations) > 0:
        print(violations)
        raise ValueError(
            "reward_received and reward_failed in Blender tracking file are only non zero when animal stops inside RZ." 
            " Therefore, rr and rf should be mutually exclusive within every trial."
            " However, some trials violated this rule. Cannot group trials based on reward labels."
        )

    return summary


def label_trials(nwbfile) -> nap.IntervalSet:
    '''this returns big intervalsets containing groups of trials based on reward labels (reward_received, reward_failed)'''
    trials = nwbfile['trials']
    
    # check reward_received and reward_failed
    summary = _check_reward_labels(nwbfile)
    
    reward_received_any = summary["reward_received_nonzero"] > 0
    reward_failed_any = summary["reward_failed_nonzero"] > 0
    
    labels = np.select(
        [reward_received_any, reward_failed_any], 
        ["reward_received", "reward_failed"], 
        default="none"
    )
    summary["label"] = labels

    trials.set_info(reward_label=labels)

    reward_received_trials   = trials[labels == "reward_received"]
    reward_failed_trials   = trials[labels == "reward_failed"]
    none_trials = trials[labels == "none"]
    
    reward_received_blocks = reward_received_trials.merge_close_intervals(threshold=1e-3)  # 1 ms
    reward_failed_blocks = reward_failed_trials.merge_close_intervals(threshold=1e-3)
    none_blocks = none_trials.merge_close_intervals(threshold=1e-3)
    
    return reward_received_blocks, reward_failed_blocks, none_blocks
