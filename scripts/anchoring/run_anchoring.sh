#!/bin/bash
#$ -S /bin/bash
# One anchoring step in an Eddie job (cwd = repo, set by qsub -wd):
#   run_anchoring.sh <step> <tasks.jsonl | session_dir>
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one slot, one thread
uv run --no-sync scripts/anchoring/anchoring_task.py "$1" "$2"
