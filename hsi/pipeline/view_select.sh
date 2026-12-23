#!/bin/bash
# Automatic camera for the video of one hypothesis: search_view.py per lens (person in frame and large enough, action visible, front side)
# -> rank_blank_views.py (least blank wall) -> render_view.sh into the new key <key>_view. No valid camera: relax the person size, then a
# compromise camera, then the reference camera (VIEW_FALLBACK).
#   hsi/pipeline/view_select.sh <key> <example> <hypothesis>
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
KEY=$1; EX=$2; HID=$3
ROOT=$HSI_ROOT; RUN=$HSI_RUN_DIR; P=$HSI_PY_AGENT
H=$RUN/$KEY/$EX/hypotheses/$HID; NEW=${KEY}_view; O=$H/view_search; mkdir -p $O; rm -f $O/view_pose.json $O/chosen.json  # a rerun never reuses an old choice
M=$($P -c "import json;print(json.load(open('$HSI_EXAMPLES/$EX/scene_info.json'))['paths']['mesh']['path'])")
SID=$($P -c "import json;print(json.load(open('$HSI_EXAMPLES/$EX/scene_info.json'))['scene'])")
DECOR=$RUN/scene_full/decor_$SID.json; [ -f $DECOR ] || DECOR=none
REF_LENS=$($P -c "import json;print(round(json.load(open('$H/keyframe_renders/optimized/camera.json'))['lens_mm']))")
# Files written on the compute node can take a while to appear on the login node (NFS): wait up to 60 s.
nfs_wait() { for i in $(seq 1 12); do [ -s "$1" ] && return 0; sleep 5; done; return 1; }
cd $ROOT
# Person-size rule 0.4; if NO camera passes (e.g. a floor-to-ceiling climb cannot fit at 0.4 in one fixed frame), relax only MIN_HMIN to
# 0.35, then 0.3, before falling back to the reference camera.
for hmin in ${HMINS:-0.4 0.35 0.3}; do
  rm -f $O/cands_*.json
  for lens in $(echo "$REF_LENS ${LENSES:-16 20 24 28}" | tr ' ' '\n' | sort -nu); do
    $HSI_EXEC env MIN_HMIN=$hmin LENS_MM=$lens TOPN=60 $P hsi/pipeline/search_view.py $H $M $O/cands_${lens}.json 2>&1 | grep valid | sed "s/^/VIEW_SEARCH $KEY $HID hmin=$hmin ${lens}mm: /"
    nfs_wait $O/cands_${lens}.json
  done
  N=$($P -c "import json,glob;d=sum([json.load(open(f)) for f in sorted(glob.glob('$O/cands_*.json'))],[]);json.dump(d,open('$O/cands.json','w'));print(len(d))")
  echo "VIEW_CANDIDATES $N (hmin=$hmin)"; [ "$N" -gt 0 ] && { [ "$hmin" = 0.4 ] || echo "VIEW_RELAXED $KEY $HID: person-size rule relaxed to $hmin"; break; }
done
if [ "$($P -c "import json;print(len(json.load(open('$O/cands.json'))))")" -gt 0 ]; then
  rm -f $O/ranked.json
  $HSI_EXEC env PITCHES=0,5,10,15 $P hsi/pipeline/rank_blank_views.py $H $M $O/cands.json $DECOR $O/ranked.json $O/ranked.jpg 2>&1 | grep -vi warn | tail -1
  nfs_wait $O/ranked.json
  # The ranker's feet-visible filter (>=0.8) comes from treadmill (feet on the belt ARE the action); rungs, tub rims etc. hide feet. If it
  # removes every candidate, rank again without it.
  if ! $P -c "import json,sys;sys.exit(0 if json.load(open('$O/ranked.json')) else 1)" 2>/dev/null; then
    echo "VIEW_RELAXED $KEY $HID: no candidate keeps the feet visible, ranking without the feet filter"
    $HSI_EXEC env PITCHES=0,5,10,15 MIN_FOOT_VIS=0 $P hsi/pipeline/rank_blank_views.py $H $M $O/cands.json $DECOR $O/ranked.json $O/ranked.jpg 2>&1 | grep -vi warn | tail -1
    nfs_wait $O/ranked.json
  fi
  $P -c "
import json;r=json.load(open('$O/ranked.json'))[0];json.dump(dict(T=r['T'],lens_mm=r['lens_mm']),open('$O/view_pose.json','w'))
json.dump(r,open('$O/chosen.json','w'),indent=1);print('VIEW_CHOSEN',{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k in ('c','lens_mm','hmin','obj','contact_vis','vis_min','blank','blank_img')})"
fi
# Compromise: if nothing passes, drop the soft rules (person/object size, occlusion), allow higher and closer cameras (0.8 m) and take the best search score;
# only body-in-frame and in-room stay. MIN_VIS is applied inside the search, so a front-side camera that cannot see the body never
# removes the usable ones. Since a compromise needs body vis >= COMP_MIN_VIS (0.3); none -> reference camera.
if [ ! -s $O/view_pose.json ]; then
  rm -f $O/comp_*.json
  for lens in ${COMP_LENSES:-12 14 16 18}; do
    $HSI_EXEC env CAM_HEIGHTS=1.2,1.55,1.9,2.2,2.5 MARGIN=0.03 MIN_DEPTH=${COMP_MIN_DEPTH:-0.8} MIN_HMIN=0 MIN_OBJ=0 MIN_VIS=${COMP_MIN_VIS:-0.3} MIN_CVIS=0 LENS_MM=$lens TOPN=10 $P hsi/pipeline/search_view.py $H $M $O/comp_${lens}.json 2>&1 | grep valid | sed "s/^/VIEW_SEARCH $KEY $HID compromise ${lens}mm: /"
    nfs_wait $O/comp_${lens}.json
  done
  $P - <<PY
import json,glob
d=sum([json.load(open(f)) for f in sorted(glob.glob('$O/comp_*.json'))],[])
# a compromise must still show the body (COMP_MIN_VIS, default 0.3); otherwise the reference camera is kept (VIEW_FALLBACK below)
d=[r for r in d if r.get('vis_min',0)>=float('${COMP_MIN_VIS:-0.3}')]
if d:
    r=min(d,key=lambda r:r['score']);json.dump(dict(T=r['T'],lens_mm=r['lens_mm']),open('$O/view_pose.json','w'));json.dump(dict(r,note='compromise view: no camera passes the view rules'),open('$O/chosen.json','w'),indent=1)
    print('VIEW_COMPROMISE $KEY $HID: no camera passes the view rules, best-scoring camera', r['c'], r['lens_mm'], 'mm, person %.2f, body vis %.2f, contact vis %.2f' % (r['hmin'], r['vis_min'], r['contact_vis']))
PY
fi
if [ -s $O/view_pose.json ]; then POSE=$O/view_pose.json; else POSE=none; echo "VIEW_FALLBACK $KEY $HID: no candidate passes the view rules, reference camera kept"; fi
$HSI_EXEC bash -c "cd $ROOT; hsi/pipeline/render_view.sh $KEY $EX $HID $NEW $POSE" 2>&1 | grep -E "DECOR|OPTIMIZED_RENDERED|Error|Traceback"
nfs_wait $RUN/$NEW/$EX/hypotheses/$HID/keyframe_renders/optimized/camera.json
[ -s $RUN/$NEW/$EX/hypotheses/$HID/keyframe_renders/optimized/camera.json ] && echo "VIEW_DONE $RUN/$NEW/$EX/hypotheses/$HID" || echo "VIEW_FAILED $KEY $HID"
