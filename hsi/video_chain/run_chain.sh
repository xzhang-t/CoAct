#!/bin/bash
# Video chain of one hypothesis: calibrated GVHMR motion -> contacts seen in the video -> keyframe A/B/C -> refined motion.
#   hsi/video_chain/run_chain.sh <hypothesis dir> <contacts dir> <chain out dir>
#   1 setup: video frames + camera (review_contacts)
#   2 base motion: GVHMR + keyframe calibration placed in the scene (replan_chain base)
#   3 geometry contact proposals -> contact_replan (one agent call; scan holes near a contact are completed)
#   4 per-frame shift from ViTPose 2D + the re-planned contacts (align_2d_contact)
#   5 video keyframes: the draft selector on the re-planned contacts (video_keyframes)
#   6 A/B/C inputs at those keyframes (replan_chain inputs); moving parts (pedals) are posed from the video feet
#   7 scene SDF -> A/B/C -> keyframe pass -> automatic repair of failing keyframes -> motion fit + refine -> pose selection
# Resumable: a step whose output exists is skipped. VIDEO_MATCHING=<keyframe_calib.json> overrides the draft<->video keyframe matching.
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
H=$1; C=$2; O=$3; ROOT=$HSI_ROOT; cd $ROOT
# A camera report that the current policy cannot accept: check the camera again and rerun GVHMR on that video first.
if [ -s $H/video_gen/ref2va_silent.mp4 ] && [ "$($HSI_PY_AGENT -m hsi.video_gen.camera_policy --report $H/video_gen/reframe.json --source $H/video_gen/ref2va_silent.mp4 2>/dev/null)" = unresolved ]; then
  echo "CAMERA_REPORT_UNRESOLVED $H -> camera check + GVHMR rerun"
  [ -d $H/video_gen/gvhmr_astra ] && mv $H/video_gen/gvhmr_astra $H/video_gen/gvhmr_astra_old_$(date +%Y%m%d_%H%M%S)
  bash hsi/video_gen/run_gvhmr.sh $H </dev/null
fi
PA=$HSI_PY_AGENT; PG=$HSI_PY_GVHMR
S() { $HSI_EXEC env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash -c "source scripts/set_cuda.sh >/dev/null; $*"; }
FREE_GB=$(df -BG --output=avail $HSI_RUN_DIR | tail -1 | tr -dc 0-9); [ "${FREE_GB:-0}" -ge "${MIN_FREE_GB:-20}" ] || { echo "DISK_LOW ${FREE_GB} GB free on $HSI_RUN_DIR (< ${MIN_FREE_GB:-20}); not starting $O"; exit 3; }
# a network file system can cache a missing file: list the directory first
have() { ls -a "$(dirname "$1")" >/dev/null 2>&1; [ -f "$1" ]; }
# 1 resumable: a step whose output exists is skipped; contact_replan resumes its saved agent answer itself
have $O/video_audit/inputs.json || S "$PA -m hsi.video_chain.review_contacts $H $C $O "
A=$($PA -c "import json;print(json.load(open('$C/config.json')).get('scene_assets') or '')")
# a new-author-flow draft declares its pedals in motion_spec (proxy_parts + crank, per-frame object_transforms), not as a
# contact_surface_assets manifest -> moving_assets_from_spec.py writes the pedal manifest + draft transforms into the chain; recorded in
# audit_config.json (scene_assets / scene_asset_transforms) for video_pedal_transforms and the refine.
if [ -z "$A" ]; then
  have $O/moving_assets/moving_assets.json || S "$PA -m hsi.video_chain.moving_assets_from_spec $H $O/moving_assets"
  for i in 1 2 3 4 5 6; do have $O/moving_assets/moving_assets.json && break; sleep 5; done   # NFS: written on the compute node
  if have $O/moving_assets/moving_assets.json; then
    A=$O/moving_assets/moving_assets.json
    $PA -c "import json,os;p='$O/audit_config.json';d=json.load(open(p));d.update(scene_assets='$A',scene_asset_transforms='$O/moving_assets/moving_asset_transforms.json');json.dump(d,open(p+'.tmp','w'),indent=2);os.replace(p+'.tmp',p)"
  fi
fi
A=$($PA hsi/video_chain/no_seat_assets.py "$A" $O/assets_no_seat.json)  # seats/saddles are never completed
# moving parts (pedals) are supported: contact_replan keeps pedal contacts (source moving_part, placeholder target), align_B ignores them,
# video_pedal_transforms (after step 6) fits the crank to the B-shifted video feet, poses the pedals and sets the pedal targets; A/B/C
# gets the transforms; the refine anchors the soles to the posed pedals.
MOVING=0
[ -n "$A" ] && $PA -c "import json,sys;sys.exit(0 if any(p.get('motion') for p in json.load(open('$A'))['parts']) else 1)" && MOVING=1
# 2
have $O/base_motion/motion.npz || S "$PG -m hsi.video_chain.replan_chain base $O ${A:+--assets $A}"
# 3
have $O/geometry_contacts_test/proposals.json || S "$PG -m hsi.video_chain.geometry_contact_proposals $O --motion $O/base_motion/motion.npz"
R=$O/contact_replan
have $R/grounded_plan_final.json || S "$PA -m hsi.video_chain.contact_replan $O --out $R ${VIDEO_MATCHING:+--matching $VIDEO_MATCHING}"
G=$R/grounded_plan_final.json
# contact review: $R/contact_review.json drops wrong re-planned rows -> grounded_plan_reviewed.json, the plan B / keyframes / inputs use
if have $R/contact_review.json; then have $R/grounded_plan_reviewed.json || S "$PG -m hsi.video_chain.replan_chain review $O --replan $R"; G=$R/grounded_plan_reviewed.json; fi
# 4
have $O/align_B/motion_B.npz || S "$PG -m hsi.video_chain.align_2d_contact $O --grounded $G --motion $O/base_motion/motion.npz --out $O/align_B"
# 5
S "$PA -m hsi.video_chain.video_keyframes $O --replan $R --motion $O/align_B/motion_B.npz ${VIDEO_MATCHING:+--matching $VIDEO_MATCHING}"
# 6
have $O/replan_inputs.json || S "$PG -m hsi.video_chain.replan_chain inputs $O --replan $R --align $O/align_B"
T=
if [ $MOVING = 1 ]; then
  have $O/video_asset_transforms.json || S "$PA -m hsi.video_chain.video_pedal_transforms $O"
  T=$O/video_asset_transforms.json; [ -f $T ] || T=
fi
# 7 A/B/C scene: the completed slabs when the scan-hole completion ran, else the draft's
AC=$R/scan_hole_completion/contact_surface_assets.json
[ -f $AC ] && A=$($PA hsi/video_chain/no_seat_assets.py "$AC" $O/assets_no_seat_completed.json)
if ! have $O/sdf/scene_sdf.npz; then
for d in sdf sdf_scene; do if [ -d $O/$d ]; then mv $O/$d $O/${d}_old_$(date +%m%d_%H%M%S); fi; done  # SDF builder refuses an existing field
S "$PG -m hsi.video_chain.prepare_video_sdf $O $A && (cd align3d && $PG build_scene_sdf.py --scene \$(cat $O/sdf_scene_path.txt) --pose $O/sdf_crop_pose.npz --output-dir $O/sdf \$([ \"\${SOLID_FLOOR:-1}\" = 1 ] && echo --solid-floor))"
fi
AS=$(cat $O/abc_scene_assets.txt); [ "$AS" = "$A" ] || T=  # = run_chain.sh: moving parts dropped from collision need no pedal matrices
abc_done() { have $O/abc/summary.json && $PA -c "import json,sys;sys.exit(0 if json.load(open('$O/abc/summary.json')).get('complete') else 1)"; }   # an incomplete A/B/C (disk full, OOM) is rerun, not skipped
abc_done || S "$PG hsi/optimize_video_rich_sgd.py --input-dir $O/aligned_inputs --contacts-dir $O/rich_contacts --output-dir $O/abc --model $HSI_BODY_MODELS/smplx/SMPLX_NEUTRAL.npz --gender neutral ${B_EXTRA:+--b-extra=$B_EXTRA} ${AS:+--scene-assets $AS} ${T:+--scene-asset-transforms $T} --scene-sdf $O/sdf/scene_sdf.npz --stage-a-policy collision_first '--a-extra=--scene_in_body --rigid_max_shift 0.1 --rigid_max_angle 10'"
S "$PG -m hsi.video_chain.keyframe_pass $O"
# failing keyframes -> keyframe_repair (param search incl. low-confidence contact sets, then one pose+contact re-authoring against the
# video frame); the chosen pose is installed, pass re-checked. VIDEO_KEYFRAME_REPAIR=0 skips. Already repaired keyframes keep their repair
# dir (keyframe_repair resumes / refuses changed inputs).
if [ "${VIDEO_KEYFRAME_REPAIR:-1}" = 1 ] && ! $PA -c "import json,sys;sys.exit(0 if json.load(open('$O/keyframe_pass.json'))['ok'] else 1)"; then
  S "$PG -m hsi.video_chain.repair_failed_keyframes $O" && S "$PG -m hsi.video_chain.keyframe_pass $O"
fi
S "FIT_EXTRA='--base-shift $O/align_B/motion_B.npz' hsi/video_chain/motion_fit_chain.sh $O"
S "$PA -m hsi.video_chain.pose_selection --chain $O"
echo CHAIN_DONE $O
