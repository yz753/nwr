import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import argparse
import json
import subprocess
from datetime import datetime

import numpy as np

from nwr.config import eddie_scratch
from nwr.anchoring.params import n_null, num_nulls_per_task, nulls

REPO = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).with_name("run_anchoring.sh").resolve()
COMPUTE = ["-l", "h_rt=00:30:00", "-l", "h_vmem=8G"]
STAGING = ["-q", "staging", "-l", "h_rt=02:00:00"]

eddie_nwb_manifest = eddie_scratch / "nwr" / "nwb_units.jsonl"
eddie_anchoring_results = eddie_scratch / "anchoring_results"

def qsub(name, step, target, run, options=COMPUTE, hold=(), n_tasks=None):
    """Submit run_anchoring.sh <step> <target> (an array if n_tasks); return the job id."""
    command = ["qsub", "-terse", "-V", "-S", "/bin/bash", "-wd", str(REPO), "-N", name,
               "-j", "y", "-o", str(run), *options]
    if hold:
        command += ["-hold_jid", ",".join(hold)]
    if n_tasks:
        command += ["-t", f"1-{n_tasks}"]
    reply = subprocess.check_output(command + [str(SCRIPT), step, str(target)], text=True).strip()
    return reply.split(".")[0]


def submit_downstream(work_dir, run):
    """Cell and null arrays for one session, then combine -> plot -> stage out."""
    session = work_dir.name                                   # e.g. M1_D23
    n_cells = int(np.load(work_dir / "prepared.npz")["n_cells"])
    if not n_cells:
        return
    n_null_tasks = n_cells * len(nulls) * (n_null // num_nulls_per_task)

    cell = qsub(f"anch_cell_{session}", "cell", work_dir, run, n_tasks=n_cells)
    null = qsub(f"anch_null_{session}", "null", work_dir, run, n_tasks=n_null_tasks)
    combine = qsub(f"anch_comb_{session}", "combine", work_dir, run, hold=[cell, null])
    plot = qsub(f"anch_plot_{session}", "plot", work_dir, run, hold=[combine])
    qsub(f"anch_out_{session}", "stage_out", work_dir, run, options=STAGING, hold=[plot])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--mouse", "--mice", nargs="+", help="e.g. 1,2 or M1 M2")
    parser.add_argument("--day", "--days", nargs="+", help="e.g. 2,3 or D2 D3")
    parser.add_argument("--downstream", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.downstream:
        submit_downstream(args.downstream, args.run)
        return
    if not (args.all or args.mouse or args.day):
        parser.error("Use --all, or --mouse and/or --day")

    # ---- sessions from the shared manifest, read as the decoder reads it ----
    def ids(values, prefix):
        return {int(v.upper().removeprefix(prefix))
                for value in values for v in value.split(",")} if values else None
    mice, days = ids(args.mouse, "M"), ids(args.day, "D")

    tasks = []
    for line in eddie_nwb_manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["session_type"] != "VR" or not row["unit_ids"]:
            continue
        mouse = int(str(row["mouse"]).upper().removeprefix("M"))
        day = int(str(row["day"]).upper().removeprefix("D"))
        if not args.all and ((mice and mouse not in mice) or (days and day not in days)):
            continue
        tasks.append(dict(experiment=row["experiment"], mouse=mouse, day=day,
                          relative_path=row["relative_path"]))
    if not tasks:
        sys.exit("No VR sessions match the selection")

    # ---- one log folder per submission, holding the task list ----
    run = eddie_anchoring_results / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    manifest = run / "tasks.jsonl"
    manifest.write_text("".join(json.dumps(t) + "\n" for t in tasks))

    # ---- stage in, then prepare (one array task per session) ----
    stage = qsub("anch_stage_in", "stage_in", manifest, run, options=STAGING)
    qsub("anch_prepare", "prepare", manifest, run, hold=[stage], n_tasks=len(tasks))
    print(f"{len(tasks)} sessions submitted. Results: {eddie_anchoring_results}\nLogs: {run}")


if __name__ == "__main__":
    main()
