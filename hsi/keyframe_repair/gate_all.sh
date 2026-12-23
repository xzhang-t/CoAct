#!/bin/bash
# keyframe_repair gate on every draft keyframe (gate_all.py), same environment as run.sh. Run: $HSI_EXEC bash
# hsi/keyframe_repair/gate_all.sh <stage dir> <out.json>
set -eu -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
S=$(cd "$1" && pwd); R=$HSI_ROOT
export PYTHONPATH=$S/optimization/source_snapshot:$PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd $R; source $HSI_ROOT/scripts/set_cuda.sh >/dev/null 2>&1 || true
exec $HSI_PY_GVHMR -m hsi.keyframe_repair.gate_all $S "$2"
