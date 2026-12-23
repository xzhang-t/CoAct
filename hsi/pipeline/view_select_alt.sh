#!/bin/bash
# Retry view for a failed video. Picks the N-th distinct camera position (>0.6 m apart, N=1 is the second best) from the hypothesis's
# view_search/ranked.json (written by view_select.sh) and renders it into <key>_view_r<N>/. view_select_alt.sh <key> <example>
# <hypothesis> <N>
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
KEY=$1; EX=$2; HID=$3; N=$4
ROOT=$HSI_ROOT; RUN=$HSI_RUN_DIR
H=$RUN/$KEY/$EX/hypotheses/$HID; O=$H/view_search; NEW=${KEY}_view_r$N
$HSI_PY_AGENT - <<PY || { echo "VIEW_EXHAUSTED $KEY $HID $N"; exit 0; }
import json,sys,numpy as np
r=json.load(open('$O/ranked.json'));pick=[]
for c in r:
    if all(np.linalg.norm(np.subtract(c['c'],q['c']))>.6 for q in pick):pick.append(c)
if len(pick)<=$N:sys.exit(1)
c=pick[$N];json.dump(dict(T=c['T'],lens_mm=c['lens_mm']),open('$O/view_pose_r$N.json','w'));json.dump(c,open('$O/chosen_r$N.json','w'),indent=1)
print('VIEW_CHOSEN_R$N',{k:(round(v,3) if isinstance(v,float) else v) for k,v in c.items() if k in ('c','lens_mm','pitch','hmin','blank_img')})
PY
cd $ROOT; $HSI_EXEC bash -c "cd $ROOT; hsi/pipeline/render_view.sh $KEY $EX $HID $NEW $O/view_pose_r$N.json" 2>&1 | grep -E "DECOR|OPTIMIZED_RENDERED|Error|Traceback"
for i in $(seq 1 12); do [ -s $RUN/$NEW/$EX/hypotheses/$HID/keyframe_renders/optimized/camera.json ] && break; sleep 5; done
[ -s $RUN/$NEW/$EX/hypotheses/$HID/keyframe_renders/optimized/camera.json ] && echo "VIEW_DONE $RUN/$NEW/$EX/hypotheses/$HID" || echo "VIEW_FAILED $KEY $HID r$N"
