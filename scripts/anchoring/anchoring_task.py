"""One anchoring step inside an Eddie job.

    anchoring_task.py stage_in  <tasks.jsonl>                       # staging node, all sessions
    anchoring_task.py prepare   <tasks.jsonl> [task]                # array: one task per session
    anchoring_task.py cell|null <work_dir> [task]                   # arrays
    anchoring_task.py combine|plot|stage_out <work_dir>

work_dir = anchoring_results/work/M{mouse}_D{day}; final outputs go flat into anchoring_results.
[task] (1-based) defaults to $SGE_TASK_ID; pass it explicitly to test interactively.
cell array: task -> cell.  null array: task -> (cell, null type, chunk).
"""

# Allow direct execution with the existing local/Eddie environment.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import json
import os
import subprocess
import warnings

import numpy as np

from nwr.config import (eddie_input, eddie_datastore_nwb_path, eddie_scratch, eddie_datastore)
from nwr.anchoring.params import n_null, num_nulls_per_task, nulls

warnings.filterwarnings("ignore")
step, target = sys.argv[1], Path(sys.argv[2])
sge_task = os.environ.get("SGE_TASK_ID", "")
index = int(sys.argv[3]) - 1 if len(sys.argv) > 3 else (int(sge_task) - 1 if sge_task.isdigit() else 0)
read_tasks = lambda path: [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

eddie_anchoring_results = eddie_scratch / "anchoring_results"
eddie_datastore_anchoring = eddie_datastore / 'analysis' / "anchoring"

if step == "stage_in":
    # copy every selected NWB file to the shared staged input folder (already-staged files are skipped)
    for task in read_tasks(target):
        destination = eddie_input / task["relative_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-rt", str(eddie_datastore_nwb_path / task["relative_path"]),
                        str(destination)], check=True)
    (target.parent / "staging_complete").touch()

elif step == "prepare":
    # reduce one session's NWB file, then submit that session's downstream jobs
    if not (target.parent / "staging_complete").exists():
        raise RuntimeError("Staging failed; see staging job logs")
    from nwr.anchoring.prepare import prepare_session
    task = read_tasks(target)[index]
    work_dir = eddie_anchoring_results / "work" / f"M{task['mouse']}_D{task['day']}"
    work_dir.mkdir(parents=True, exist_ok=True)
    prepare_session(eddie_input / task["relative_path"], work_dir / "prepared.npz")
    submitter = Path(__file__).with_name("classify_anchoring_on_eddie.py")
    subprocess.run([sys.executable, str(submitter), "--downstream", str(work_dir),
                    "--run", str(target.parent)], check=True)

elif step == "cell":
    from nwr.anchoring.prepare import load_prepared
    from nwr.anchoring.classify import classify_cell
    (target / "cells").mkdir(exist_ok=True)
    result = classify_cell(load_prepared(target / "prepared.npz"), index)
    np.savez(target / "cells" / f"{index:04d}.npz", **result)

elif step == "null":
    from nwr.anchoring.prepare import load_prepared
    from nwr.anchoring.nulls import time_shift_null, position_surrogate_null
    n_chunks = n_null // num_nulls_per_task
    chunk, rest = index % n_chunks, index // n_chunks
    kind, cell = nulls[rest % len(nulls)], rest // len(nulls)
    null_fn = time_shift_null if kind == "shift" else position_surrogate_null
    (target / "nulls").mkdir(exist_ok=True)
    maxima = null_fn(load_prepared(target / "prepared.npz"), cell, chunk)
    np.save(target / "nulls" / f"{kind}_{cell:04d}_{chunk:03d}.npy", maxima)

elif step == "combine":
    from nwr.anchoring.population import combine_session
    combine_session(target, eddie_anchoring_results)

elif step == "plot":
    from nwr.anchoring.plot import plot_session
    plot_session(eddie_anchoring_results, target.name)

elif step == "stage_out":
    # this session's flat result files to the DataStore; work/ stays on scratch
    eddie_datastore_anchoring.mkdir(parents=True, exist_ok=True)
    files = sorted(eddie_anchoring_results.glob(f"{target.name}_anchoring*"))
    subprocess.run(["rsync", "-rt", *map(str, files), f"{eddie_datastore_anchoring}/"], check=True)
