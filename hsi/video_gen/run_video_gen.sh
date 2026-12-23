#!/bin/bash
# Optimized keyframes -> video: (1) the agent writes a Ref2VA prompt from the scene photo, the optimized renders and the plan,
# (2) MiniMax-H3 Ref2VA realizes the white proxy as a person. Outputs: <hypothesis>/video_gen/.
#   hsi/video_gen/run_video_gen.sh <hypothesis folder>...
# Finished cases are skipped, failed requests retried up to 3x.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
ROOT=$HSI_ROOT; cd $ROOT
DURATION=${VIDEO_DURATION:-5}
# 1) prompts (agent calls, in parallel on the compute node); 2) one queue over all servers.
for H in "$@"; do
  [ -s $H/video_gen/prompt.txt ] && continue
  # a failed authoring attempt left prompt_authoring/ behind and every retry died on mkdir(exist_ok=False); move it aside
  [ -d $H/video_gen/prompt_authoring ] && mv $H/video_gen/prompt_authoring $H/video_gen/prompt_authoring_failed_$(date +%m%d_%H%M%S)
  $HSI_EXEC bash -c "cd $ROOT; $HSI_PY_AGENT -u -m hsi.video_gen.author_prompt --folder $H --duration $DURATION" || echo "PROMPT_FAILED $H" &
done; wait
# Prompts were written on a compute node; give the login node's NFS view a moment to catch up.
READY=(); for H in "$@"; do for i in $(seq 1 12); do [ -s $H/video_gen/prompt.txt ] && break; sleep 10; done; [ -s $H/video_gen/prompt.txt ] && READY+=("$H") || echo "NO_PROMPT $H"; done
[ ${#READY[@]} -gt 0 ] || { echo "NO_PROMPTS_READY"; exit 1; }
$HSI_PY_AGENT -u -m hsi.video_gen.generate --folder "${READY[@]}"
# a case without a video is a failure of this script (it used to exit 0 and the chain died later with "run run_gvhmr.sh first")
RC=0; for H in "${READY[@]}"; do [ -s $H/video_gen/ref2va_silent.mp4 ] || { echo "NO_VIDEO $H"; RC=1; }; done
echo VIDEO_GEN_QUEUE_DONE; exit $RC
