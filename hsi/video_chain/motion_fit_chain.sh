#!/bin/bash
# Full-motion fit of a chain dir:
#   1 fit_motion_keyframes: GVHMR motion (smoothed) + keyframe corrections (A/B/C), cosine cross-fade   -> motion_fit/motion_fit.npz
#   2 collision scene = scan + completed static slabs (no seats, no moving parts), 1 cm SDF around the motion
#   3 refine_motion_simple: contact anchoring, limb crossings, self collision, smooth corrections       -> motion_fit/motion_refined.npz
#   4 score_motion: GEO/100 of gvhmr / fit / refined                                                    -> motion_fit/scores.json
#   hsi/video_chain/motion_fit_chain.sh <chain dir>      (gvhmr env, GPU)
# SKIP_FIT=1 keeps an existing motion_fit.npz; FIT_ONLY=1 stops after step 1; FIT_EXTRA / REFINE_EXTRA add flags; SCORE=0 skips step 4.
set -eu -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
O=$1; ROOT=$HSI_ROOT; PG=$HSI_PY_GVHMR; cd $ROOT
if [ "${SKIP_FIT:-0}" != 1 ]; then
[ -d $O/motion_fit ] && mv $O/motion_fit $O/motion_fit_old_$(date +%m%d_%H%M%S)
$PG -m hsi.video_chain.fit_motion_keyframes $O ${FIT_EXTRA:-} 2>&1 | grep -v WARN | tail -2
fi
[ "${FIT_ONLY:-0}" = 1 ] && { echo MOTION_FIT_ONLY_DONE $O; exit 0; }
$PG - $O <<'PY'
import json, sys, glob
from pathlib import Path
import numpy as np, trimesh
O = Path(sys.argv[1]); w = sorted((O / 'abc').glob('vf_*'))[0]; b = w / 'scene_assets/bundle.json'
if b.exists():
    B = json.loads(b.read_text()); parts = [trimesh.load(B['base_scan_path'], process=False)]
    for c in B['components'][1:]:
        if (c.get('asset') or {}).get('motion') or any(k in c['id'].lower() for k in ('seat', 'saddle')): continue
        parts.append(trimesh.load(c['path'], process=False))
    m = trimesh.util.concatenate(parts); src = [c['id'] for c in B['components'][1:]]
else:
    p = str(np.load(w / 'aligned_input.npz', allow_pickle=True)['scene_mesh_path']); m = trimesh.load(p, process=False); src = [p]
if isinstance(m, trimesh.Scene): m = trimesh.util.concatenate(tuple(m.geometry.values()))
(O / 'motion_fit').mkdir(exist_ok=True); m.export(O / 'motion_fit/scene_static.ply'); print('SCENE_STATIC', len(m.vertices), src)
v = np.load(O / 'motion_fit/motion_fit.npz')['verts_world'][:, ::25].reshape(-1, 3); np.savez(O / 'motion_fit/roi_pose.npz', verts_world=v[None])
PY
# padding 0.3 -> 0.55 (builder default); ladder office h0 refine left the 0.3 m box. a re-refine (SKIP_FIT=1, same motion_fit + scene)
# reuses the existing SDF; the builder refuses to overwrite one.
[ "${SKIP_FIT:-0}" = 1 ] && [ -f $O/motion_fit/sdf/scene_sdf.npz ] || (cd align3d && $PG build_scene_sdf.py --scene $O/motion_fit/scene_static.ply --pose $O/motion_fit/roi_pose.npz --output-dir $O/motion_fit/sdf --pitch 0.01 --padding 0.55 2>&1 | tail -1)
$PG -m hsi.video_chain.refine_motion_simple $O ${REFINE_EXTRA:-} 2>&1 | grep -v WARN | grep "forbidden pairs\|crossings before\|REFINED_SIMPLE\|Error\|Traceback" | cut -c1-600
if [ "${SCORE:-1}" = 1 ]; then   # the score is a diagnostic; its failure must not lose the refined motion
  ($PG -m hsi.video_chain.score_motion $O 2>&1 | grep -v WARN | grep "GEO\|SCORES") || echo "SCORE_FAILED $O (motion_refined kept)"
fi
echo MOTION_FIT_DONE $O
