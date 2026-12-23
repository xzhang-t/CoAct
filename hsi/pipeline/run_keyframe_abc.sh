#!/bin/bash
# Draft keyframe A/B/C on the unsimplified scene crop: poses -> scene SDF (1 cm) -> A (collision-first rigid move) -> B (contact + collision)
# -> C (VPoser correction). Completed static slabs join the SDF and the collision scene; seats never do.
#   hsi/pipeline/run_keyframe_abc.sh <key> <example> <hypothesis> [<contact_surface_assets.json>]
# Output: $HSI_RUN_DIR/keyframe_abc/<key>/<hypothesis>/
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
KEY=$1; EX=$2; HID=$3; ASSETS=${4:-}
ROOT=$HSI_ROOT
RUN=$HSI_RUN_DIR
W=$RUN/keyframe_abc/$KEY/$HID
SCENE=$RUN/scene_full/${EX}_full_crop.ply
PY=$HSI_PY_GVHMR
cd "$ROOT"
# Completed seats / saddles are never used as geometry.
if [ -n "$ASSETS" ]; then mkdir -p $W; $HSI_PY_AGENT -c "import json,sys;m=json.load(open(sys.argv[1]));drop=[p['id'] for p in m['parts'] if any(k in p['id'].lower() for k in ('saddle','seat'))];m['parts']=[p for p in m['parts'] if p['id'] not in drop];m['dropped_seat_parts']=drop;json.dump(m,open(sys.argv[2],'w'),indent=1)" $ASSETS $W/assets_no_seat.json; ASSETS=$W/assets_no_seat.json; fi
step() { $HSI_EXEC env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SCENE_MESH=$SCENE bash -c "source $HSI_ROOT/scripts/set_cuda.sh >/dev/null; cd $ROOT; $*"; }
# The adapter always runs: it moves the SDF aside itself when the first-fit poses changed, so the next line rebuilds it.
step "$PY hsi/pipeline/prepare_keyframe_abc.py $KEY $EX $HID $ASSETS"
step "[ -f $W/sdf/scene_sdf.npz ] || $PY align3d/build_scene_sdf.py --scene \$(cat $W/sdf_scene_path.txt) --pose $W/sdf_crop_pose.npz --output-dir $W/sdf $([ "${SOLID_FLOOR:-1}" = 1 ] && echo --solid-floor)"
# moving scan fragments removed from this hypothesis' scene -> the optimizer gets the same mesh
[ -f $W/scene_mesh_override.txt ] && SCENE=$(cat $W/scene_mesh_override.txt)
# Collision scene = scan + STATIC slabs, identical to what the SDF was built from (the SDF
# checks the scene hash). Moving slabs (pedals) act only as contact targets; their
# collision is not modelled. prepare_keyframe_abc.py writes sdf_static_assets.json when a
# manifest has moving parts (decided on the compute node: login-node NFS can lag).
EXTRA=""; [ -n "$ASSETS" ] && EXTRA="--scene-assets \$([ -f $W/sdf_static_assets.json ] && echo $W/sdf_static_assets.json || echo $ASSETS)"
ABCFLAGS="--abc-config $ROOT/hsi/abc_config.json"
step "$PY hsi/optimize_rich_contact_keyframes.py --pose-dir $W/poses --contacts-dir $RUN/contacts/$KEY/$HID --output-dir $W/optimization --scene-mesh $SCENE --model $HSI_BODY_MODELS/smplx/SMPLX_MALE.npz --gender male --scene-sdf $W/sdf/scene_sdf.npz --ambiguous-contact-radius 0 $ABCFLAGS $EXTRA"
echo KEYFRAME_ABC_DONE $KEY $HID
