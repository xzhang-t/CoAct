#!/bin/bash
# GVHMR on the Ref2VA video of each case: 0) camera check (static, or reframed to the reference), 1-6) align3d/gvhmr_workflow_astra.py
# with the keyframe camera and masks (silhouette gate, distractor retry, scene placement), 7) gvhmr_keyframe_calib.py: match every
# optimized keyframe to a video frame and translate the motion into the scene, 8-9) renders of the calibrated body.
# Output: <hypothesis>/video_gen/gvhmr_astra/
#   hsi/video_gen/run_gvhmr.sh <hypothesis folder>...
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
ROOT=$HSI_ROOT; cd $ROOT
GV=$HSI_PY_GVHMR; AG=$HSI_PY_AGENT
for H in "$@"; do
  V=$H/video_gen/ref2va_silent.mp4
  [ -s $V ] || { echo "NO_VIDEO $H"; continue; }
  # the keyframe renders must use the camera the video was generated from
  VIEW_RESULT=$("$AG" "$ROOT/hsi/video_gen/check_camera_view.py" "$H"); VIEW_CODE=$?
  printf '%s\n' "$VIEW_RESULT"
  if [ "$VIEW_CODE" -ne 0 ]; then
    case "$VIEW_RESULT" in
      CAMERA_VIEW_MISMATCH*) continue;;
      *) echo "CAMERA_VIEW_CHECK_FAILED: interpreter or execution error, not a camera verdict ($H)" >&2; exit "$VIEW_CODE";;
    esac
  fi
  # Strict temporal camera gate. Failed estimation is unresolved, never an implicit pass.
  # Reuse only a matching current-policy report; legacy reports are archived on an explicit run.
  RF_PATH=$H/video_gen/reframe.json
  CAMERA_ACTION=$("$AG" -m hsi.video_gen.camera_policy --report "$RF_PATH" --source "$V")
  if [ "$CAMERA_ACTION" = unresolved ]; then
    [ ! -e "$RF_PATH" ] || cp "$RF_PATH" "$RF_PATH.before_strict_$(date +%s%N)"
    RF_OUT=$H/video_gen/ref2va_static_camera_$(date +%s%N).mp4
    if ! $HSI_EXEC $AG -m hsi.video_gen.reframe_to_reference "$H" "$RF_OUT" > "$RF_PATH.pending" 2> "$H/video_gen/camera_check.log"; then
      echo "CAMERA_CHECK_FAILED $H (see video_gen/camera_check.log)"; continue
    fi
    mv "$RF_PATH.pending" "$RF_PATH"
    CAMERA_ACTION=$("$AG" -m hsi.video_gen.camera_policy --report "$RF_PATH" --source "$V")
  fi
  case "$CAMERA_ACTION" in
    reframed) V=$("$AG" -c 'import json,sys;print(json.load(open(sys.argv[1]))["out"])' "$RF_PATH"); echo "REFRAMED_STATIC $H";;
    source) echo "CAMERA_STATIC_VERIFIED $H";;
    reject) echo "SKIP_CAMERA_MOVED $H"; continue;;
    *) echo "CAMERA_CALIBRATION_UNRESOLVED $H"; continue;;
  esac
  EX=$("$AG" -c "import json;print(json.load(open('$H/run_config.json'))['example'])")
  MESH=$("$AG" -c "import json;print(json.load(open('$HSI_EXAMPLES/$EX/scene_info.json'))['paths']['mesh']['path'])")
  K=$H/keyframe_renders/optimized; G=$H/video_gen/gvhmr_astra; C=$H/video_gen/calib_hyp
  # GVHMR frame matching, the silhouette gate and the keyframe calib use ONLY the keyframes the video was generated from. K becomes
  # video_gen/keyframes_video/ (symlinks: camera files + the selected frames' renders).
  if [ -s $H/keyframe_selection_v2.json ]; then
    KV=$H/video_gen/keyframes_video; rm -rf $KV; mkdir -p $KV
    SEL=$("$AG" -c "import json;print(' '.join('%04d'%f for f in json.load(open('$H/keyframe_selection_v2.json'))['selected_frames']))")
    for f in $K/*; do b=$(basename $f); case $b in frame_*) n=${b:6:4}; case " $SEL " in *" $n "*) ln -s $f $KV/$b;; esac;; *) ln -s $f $KV/$b;; esac; done
    K=$KV; echo "VIDEO_KEYFRAMES_ONLY $H $SEL"
  fi
  # calib reads <hyp>/initial/frame_NNNN.npz (vertices, faces) and <hyp>/renders/initial/camera.json
  $HSI_EXEC $AG - <<PY
import numpy as np, glob, os
from pathlib import Path
C=Path('$C'); (C/'initial').mkdir(parents=True,exist_ok=True); (C/'renders').mkdir(exist_ok=True)
f=np.load('$HSI_BODY_MODELS/smplx/SMPLX_MALE.npz',allow_pickle=True)['f']
import json
sel=Path('$H/keyframe_selection_v2.json'); keep=set(json.loads(sel.read_text())['selected_frames']) if sel.exists() and sel.stat().st_size else None
for q in glob.glob(str(C/'initial'/'frame_*.npz')): os.remove(q)   # a rerun on another keyframe set never keeps stale frames
for p in sorted(glob.glob('$H/optimized_render_inputs/frame_[0-9][0-9][0-9][0-9].npz')):
    if keep is not None and int(Path(p).stem[6:10]) not in keep: continue
    np.savez_compressed(C/'initial'/Path(p).name,vertices=np.load(p)['vertices'],faces=f)
l=C/'renders'/'initial'
if l.is_symlink() or l.exists(): os.remove(l)
os.symlink('$K',l)
PY
  echo "== $H ex=$EX video=$(basename $V)"
  $HSI_EXEC bash -c "source $HSI_ROOT/scripts/set_cuda.sh >/dev/null; cd $ROOT/align3d
    $GV gvhmr_workflow_astra.py --keyframe_dir $K --video $V --out_dir $G --scene_mesh $MESH --render_video --on_fail place_always ${GVHMR_EXTRA:-}; echo ASTRA_EXIT \$?
    # gate retries land in ${G}_masked<N>; calibrate the last attempt that was placed in the scene
    F=\$(ls -dt $G $G'_masked'* 2>/dev/null | while read d; do [ -f \$d/scene/motion_decoded.npz ] && echo \$d && break; done)
    [ -n \"\$F\" ] || exit 1; echo FINAL_DIR \$F
    $GV gvhmr_keyframe_calib.py --gvhmr_dir \$F --hyp_dir $C --stage initial &&
    $AG gvhmr_keyframe_calib_render.py --gvhmr_dir \$F &&
    $GV $ROOT/hsi/pipeline/render_gvhmr_keyframes.py $H" > $H/video_gen/gvhmr_astra.log 2>&1 \
    && echo "GVHMR_DONE $H $(grep -o 'ASTRA_EXIT [0-9]*' $H/video_gen/gvhmr_astra.log)" || echo "GVHMR_FAILED $H (see video_gen/gvhmr_astra.log)"
done
