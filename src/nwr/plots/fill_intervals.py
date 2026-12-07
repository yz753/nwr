'''help plotting nap.IntervalSets, filling in the space between starts & ends in each pair of intervals'''

import numpy as np
import pynapple as nap

def fill_intervals(
    intervals: nap.IntervalSet, 
    session_start: float, # get this from nwr.io.nwb
    session_end: float, # get this from nwr.io.nwb
):
    # Clip intervals to the session and convert to relative time.
    starts = np.maximum(np.asarray(intervals.start), session_start)
    ends = np.minimum(np.asarray(intervals.end), session_end)
    keep = ends > starts

    spans = list(zip(
        starts[keep] - session_start,
        ends[keep] - starts[keep],
    ))

    return spans