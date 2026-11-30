#!/bin/bash
# A worker as a Slurm job (README.md, "Running on a Slurm cluster"):
#   sbatch [options] crossval/slurm/worker.sh <root> <run> <pool> <slots>
#
# A GPU worker first checks that the card works with the SAM 2 extension of DAM4SAM and
# takes no task if it does not, so that a broken node cannot fail a whole round.
set -euo pipefail
ROOT=$1 RUN=$2 POOL=$3 SLOTS=$4
SCRIPT=$0
# sbatch runs a copy of this script; the job's command names the original.
if [ -n "${SLURM_JOB_ID:-}" ]; then
  SCRIPT=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')
fi
HERE=$(cd "$(dirname "$SCRIPT")/.." && pwd)
PYTHON="${CROSSVAL_PYTHON:-$ROOT/venvs/fork/bin/python}"

if [ "$POOL" = gpu ]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  if [ -d "$ROOT/trackers/DAM4SAM" ]; then
    (cd "$ROOT/trackers/DAM4SAM" && "$ROOT/venvs/trackers/bin/python" -c "
import torch
from sam2.utils.misc import get_connected_components
mask = torch.zeros(1, 1, 16, 16, dtype=torch.bool, device='cuda')
mask[0, 0, 2:5, 2:5] = True
labels, areas = get_connected_components(mask)
print('SAM 2 extension works on', torch.cuda.get_device_name())
") || { echo "the GPU check failed, no tasks taken"; exit 1; }
  fi
fi
exec "$PYTHON" "$HERE/worker.py" --root "$ROOT" --run "$RUN" "$POOL" "$SLOTS"
