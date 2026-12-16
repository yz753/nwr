"""Population anchoring state, and combining one session's task outputs."""

import numpy as np
import pandas as pd

from .params import n_null, num_nulls_per_task, nulls, alpha
from .prepare import plot_intervals


def population_state(labels):
    """PC1 of a cells x trials label matrix (Harry's population state).

    Missing labels take the cell's mean. PC1 is oriented so that positive values mean
    more anchored cells. Loadings: positive = the cell follows the population,
    negative = the cell does the opposite; larger magnitude = stronger contribution.
    """
    usable = np.isfinite(labels).any(axis=1)
    if not usable.any():
        return {}
    P = labels[usable]
    frac_anch = np.nanmean(P, axis=0)
    X = np.nan_to_num(P - np.nanmean(P, axis=1, keepdims=True))
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    pc1, loadings = Vt[0], U[:, 0]
    if np.corrcoef(pc1, frac_anch)[0, 1] < 0:
        pc1, loadings = -pc1, -loadings
    return dict(pc1=pc1, loadings=loadings, cells=np.where(usable)[0],
                pc1_var=s[0] ** 2 / np.sum(s ** 2), frac_anch=frac_anch)


def benjamini_hochberg(p, q=alpha):
    """True for cells significant at false discovery rate q (Benjamini-Hochberg step-up)."""
    m = len(p)
    order = np.argsort(p)
    below = p[order] <= q * np.arange(1, m + 1) / m
    n_significant = np.where(below)[0].max() + 1 if below.any() else 0
    significant = np.zeros(m, dtype=bool)
    significant[order[:n_significant]] = True
    return significant


def combine_session(work_dir, output_dir):
    """Merge per-cell and per-null outputs, select distance cells, compute population states.
    Writes <session>_anchoring.npz and <session>_anchoring_summary.csv to output_dir."""
    session = work_dir.name                                  # e.g. M1_D23
    prepared = np.load(work_dir / "prepared.npz")
    n_cells, n_chunks = int(prepared["n_cells"]), n_null // num_nulls_per_task

    # ---- per-cell results ----
    cells = [np.load(work_dir / "cells" / f"{cell:04d}.npz") for cell in range(n_cells)]
    stack = lambda key: np.array([c[key] for c in cells])
    position_labels, distance_labels = stack("position_labels"), stack("distance_labels")
    best_score = stack("best_score")

    # ---- cell-level p-values, BH-corrected across cells; distance cells must pass both nulls ----
    p, significant = {}, {}
    for kind in nulls:
        null_maxima = np.array([
            np.concatenate([np.load(work_dir / "nulls" / f"{kind}_{cell:04d}_{chunk:03d}.npy")
                            for chunk in range(n_chunks)])
            for cell in range(n_cells)])
        p[kind] = (np.sum(null_maxima >= best_score[:, None], axis=1) + 1) / (n_null + 1)
        significant[kind] = benjamini_hochberg(p[kind])
    distance_cells = significant["shift"] & significant["pos"]

    # ---- population states; distance and joint states use distance cells only ----
    distance_labels_selected = np.where(distance_cells[:, None], distance_labels, np.nan)
    states = {
        "position": population_state(position_labels),
        "distance": population_state(distance_labels_selected),
        # rows 0..n_cells-1 are position labels, rows n_cells.. are distance labels
        "joint": population_state(np.vstack([position_labels, distance_labels_selected])),
    }
    flat_states = {f"{name}_{key}": value for name, state in states.items() for key, value in state.items()}

    # ---- one anchoring class per cell x trial: 0 non-anchored, 1 track, 2 distance, NaN unclassified ----
    # a trial labelled both track- and distance-anchored is shown as track-anchored (the established
    # classifier); how often that happens is saved as frac_both
    state = np.where(np.isnan(position_labels), np.nan, 0.0)
    state[distance_labels_selected == 1] = 2
    state[position_labels == 1] = 1
    both = (position_labels == 1) & (distance_labels_selected == 1)
    frac_both = both.sum() / max((distance_labels_selected == 1).sum(), 1)

    behaviour = {f"{name}_{edge}": prepared[f"{name}_{edge}"]
                 for name in plot_intervals for edge in ("start", "end")}

    np.savez(
        output_dir / f"{session}_anchoring.npz",
        unit_ids=prepared["unit_ids"],
        original_trial_idx=prepared["original_trial_idx"],
        position_labels=position_labels,
        distance_labels=distance_labels,
        distance_cells=distance_cells,
        anchoring_state=state,
        frac_both=frac_both,
        p_shift=p["shift"],
        p_pos=p["pos"],
        significant_shift=significant["shift"],
        significant_pos=significant["pos"],
        best_score=best_score,
        best_period=stack("best_period"),
        refined_period=stack("refined_period"),
        scores=stack("scores"),
        **flat_states,
        **behaviour,
    )

    # ---- one row per cell, like the decoder's summary.csv ----
    mouse, day = session.split("_")
    pd.DataFrame({
        "mouse": mouse, "day": day,
        "unit_id": prepared["unit_ids"],
        "frac_track_anchored": np.nanmean(position_labels, axis=1),
        "frac_distance_anchored": np.nanmean(distance_labels, axis=1),
        "distance_cell": distance_cells,
        "p_shift": p["shift"],
        "p_pos": p["pos"],
        "best_period_cm": stack("best_period"),
        "refined_period_cm": stack("refined_period"),
    }).to_csv(output_dir / f"{session}_anchoring_summary.csv", index=False)
