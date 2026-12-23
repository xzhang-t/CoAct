#!/bin/bash
# Automatic draft-keyframe repair. Run: $HSI_EXEC bash hsi/keyframe_repair/run.sh
# <stage dir> <draft frame> [out dir] $HSI_EXEC bash hsi/keyframe_repair/run.sh <video chain dir> <video frame> [out dir] e.g.
# .../keyframe_abc/test_roman_chair/hypothesis_0000 46 Agent: the draft's recorded author (authoring/*/model_calls/agent.json) unless
# WORKFLOW_AGENT is set.
set -eu -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
S=$(cd "$1" && pwd); F=$2; R=$HSI_ROOT
# A user pause applies to queued repairs as well as the currently running worker.
# The marker belongs to this hypothesis's stage directory, never a case name.
if [ -f "$S/PAUSED.json" ]; then
  echo "Hypothesis paused by user: $S/PAUSED.json" >&2
  exit 75
fi
# a video chain dir (abc/vf_XXXX) repairs video keyframe <frame> = video frame (VideoCase)
if [ -d $S/abc ] && [ ! -d $S/optimization ]; then SNAP=$S/abc/source_snapshot; MODE="--video-chain $S"; else SNAP=$S/optimization/source_snapshot; MODE="--stage-dir $S"; fi
export PYTHONPATH=$SNAP:$PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; unset ANTHROPIC_API_KEY
cd $R; source $HSI_ROOT/scripts/set_cuda.sh >/dev/null 2>&1 || true
# arguments after the out dir go to run.py (e.g. --author-only --hint "...")
OUT=${3:-}; shift $(( $# < 3 ? $# : 3 ))
exec $HSI_PY_GVHMR -m hsi.keyframe_repair.run $MODE --frame $F ${OUT:+--out $OUT} "$@"
