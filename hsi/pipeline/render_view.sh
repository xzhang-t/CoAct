#!/bin/bash
# Re-render a case's optimized keyframes from another camera pose into a NEW sibling case folder . The original case is only read.
# render_view.sh <key> <example> <hypothesis> <new_key> <T_cam2world_opencv.json | none> 'none' keeps the original camera (e.g. re-render
# a new optimization root, STAGEABC_ROOT=...). -> <new_key>/<example>/hypotheses/<hypothesis>/keyframe_renders/optimized/ (+ camera.json)
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
KEY=$1; EX=$2; HID=$3; NEW=$4; POSE=$5
cd $HSI_RUN_DIR
SRC=$KEY/$EX/hypotheses/$HID; DST=$NEW/$EX/hypotheses/$HID
mkdir -p $DST
rsync -a --exclude failed_draft_attempts --exclude draft --exclude video_gen --exclude keyframe_renders \
  --exclude optimized_render_inputs --exclude 'optimized_*' $SRC/ $DST/
[ -e $DST/draft ] || ln -s $(readlink -f $SRC/draft) $DST/draft
SR=keyframe_abc; mkdir -p $SR/$NEW; [ -e $SR/$NEW/$HID ] || ln -s $(readlink -f $SR/$KEY/$HID) $SR/$NEW/$HID
mkdir -p $DST/keyframe_renders; [ "$POSE" = none ] || cp $POSE $DST/keyframe_renders/view_pose.json
# render_optimized strips the seat slabs into <tag>_render_inputs/output_no_seat.blend; we then move its camera
VIEW_POSE=$([ "$POSE" = none ] || echo $POSE) $HSI_PY_AGENT $HSI_ROOT/hsi/pipeline/render_optimized.py $NEW $EX $HID
