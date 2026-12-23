#!/bin/bash
# Run the whole pipeline on one example: the director agent plans, drafts, optimizes keyframes, generates the video and fits the motion.
#   scripts/exec.sh bash hsi/director/run_director.sh <workspace> --new <key> <example> [--agent opus|astra] [--max-calls 40]
#   scripts/exec.sh bash hsi/director/run_director.sh <workspace>          (resume)
set -euo pipefail
[ "$#" -ge 1 ] || { echo 'Usage: run_director.sh WORKSPACE [--new KEY EXAMPLE] [agent.py args]' >&2; exit 2; }
W=$1; shift
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
unset ANTHROPIC_API_KEY; export PYTHONDONTWRITEBYTECODE=1 PYOPENGL_PLATFORM=egl
cd $HSI_ROOT; source scripts/set_cuda.sh >/dev/null 2>&1 || true
exec $HSI_PY_AGENT -u -m director.agent --workspace "$W" "$@"
