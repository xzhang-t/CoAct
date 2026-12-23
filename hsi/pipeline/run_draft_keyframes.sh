#!/bin/bash
# Optimization stage of one drafted hypothesis: first VPoser fit -> full-mesh crop -> contact labels -> export -> A/B/C -> optimized renders.
#   hsi/pipeline/run_draft_keyframes.sh <key> <example> <hypothesis>
set -eu -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
KEY=$1; EX=$2; HID=$3
ROOT=$HSI_ROOT; RUN=$HSI_RUN_DIR
B=$RUN/$KEY/$EX/hypotheses/$HID; PYA=$HSI_PY_AGENT
cd $ROOT; mkdir -p $RUN/scene_full $RUN/contacts/$KEY $B/logs
until [ -f $B/outcome.json ]; do sleep 60; done
# A failed draft may still be continued as best effort once every hypothesis of the example is done, so wait for the example before skipping.
st() { $PYA -c "import json;print(json.load(open('$B/outcome.json')).get('status',''))" 2>/dev/null; }
until case "$(st)" in completed_first_fit|draft_passed|draft_pose_repair_pending|draft_best_effort) true;; *) false;; esac; do
  $PYA -c "import json,sys;s=json.load(open('$RUN/$KEY/execution_status.json'))['examples']['$EX']['status'];sys.exit(s=='running')" 2>/dev/null && \
    { case "$(st)" in completed_first_fit|draft_passed|draft_pose_repair_pending|draft_best_effort) ;; *) echo "SKIP $KEY $HID: $(st)"; exit 0;; esac; }
  sleep 60
done
if [ "$(st)" != completed_first_fit ]; then
  cd $ROOT && $HSI_EXEC bash -c "cd $ROOT; source $HSI_ROOT/scripts/set_cuda.sh >/dev/null 2>&1; $PYA -u hsi/guided_motion/run.py --output-dir $RUN/$KEY --example $EX --hypothesis $HID --first-fit" > $B/logs/optimization_first_fit.log 2>&1
  [ "$(st)" = completed_first_fit ] || { echo "FIRST_FIT_INCOMPLETE $KEY $HID: $(st) (see $B/logs/optimization_first_fit.log)"; exit 1; }
  echo "FIRST_FIT_DONE $KEY $HID"
fi
A=$B/draft/$EX/contact_surface_assets.json; ASSETS=""; [ -f $A ] && ASSETS=$A
cd $ROOT
$HSI_EXEC bash -c "cd $ROOT; flock $RUN/scene_full/.lock_$EX $PYA hsi/pipeline/ensure_full_crop.py $EX $B" 2>&1 | tee $B/logs/optimization_full_crop.log | grep FULL_CROP \
  || { echo "FULL_CROP_FAILED $KEY $HID (see $B/logs/optimization_full_crop.log)"; exit 1; }
$PYA hsi/pipeline/make_contact_configs.py $KEY $EX $HID
$HSI_EXEC env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 $HSI_PY_GVHMR hsi/export_draft_full_contacts.py --config $RUN/contacts/$KEY/$HID.export_config.json > $RUN/contacts/$KEY/$HID.export.log 2>&1
echo "EXPORTED $KEY $HID assets=${ASSETS:-none}"
bash hsi/pipeline/run_keyframe_abc.sh $KEY $EX $HID $ASSETS
$HSI_EXEC bash -c "cd $ROOT; $PYA hsi/pipeline/render_optimized.py $KEY $EX $HID" 2>&1 | tee $B/logs/optimized_render.log | grep OPTIMIZED_RENDERED \
  || { echo "OPTIMIZED_RENDER_FAILED $KEY $HID (see $B/logs/optimized_render.log)"; exit 1; }
echo "CHAIN_DONE $KEY $HID"
