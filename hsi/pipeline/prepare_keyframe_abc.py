"""First VPoser fit outputs -> A/B/C inputs of the draft keyframes, plus an SDF crop pose.

    python hsi/pipeline/prepare_keyframe_abc.py <key> <example> <hypothesis> [<contact_surface_assets.json>]
      -> $HSI_RUN_DIR/keyframe_abc/<key>/<hypothesis>/poses/frame_NNNN.npz, sdf_crop_pose.npz (union of the keyframe bodies), inputs.json,
         sdf_scene/bundle.json (only with assets: scan + completed static slabs, rasterised as solids)
"""
import hsi_paths
import hashlib,json,os,sys
from pathlib import Path
import numpy as np

ROOT=Path(hsi_paths.ROOT);RUN=Path(hsi_paths.RUN_DIR)
key,ex,hid=sys.argv[1:4];assets=Path(sys.argv[4]).resolve() if len(sys.argv)>4 else None
branch=RUN/key/ex/'hypotheses'/hid;out=RUN/'keyframe_abc'/key/hid;(out/'poses').mkdir(parents=True,exist_ok=True)
frames=json.loads((RUN/'contacts'/key/hid/'full_contacts.json').read_text())['representative_frames']
names=['body_pose','global_orient','transl','betas','expression','jaw_pose','leye_pose','reye_pose','left_hand_pose','right_hand_pose']
# run_keyframe_abc.sh ran this adapter only while no SDF existed, so a re-fit / draft-pose fallback kept the old poses/. It now always runs;
# when the first-fit inputs differ from the recorded ones (inputs.json sources sha256 + fallback), the SDF built from the old keyframe
# bodies is moved aside so the runner rebuilds it (the optimizer moves its own old output aside).
old_inputs=json.loads((out/'inputs.json').read_text()) if (out/'inputs.json').exists() else None
allv=[];record=[]
# The adapter only copies the actual first fit; the Director chooses public vposer_fit / abc_optimize / score_poses tools when another input
# is needed. guided_motion/draft_fit_fallback.py lists draft-pose frames in vposer_fit/fallback.json
fallback=json.loads((branch/'vposer_fit/fallback.json').read_text()) if (branch/'vposer_fit/fallback.json').exists() else {}
for f in frames:
    src=branch/'vposer_fit'/f'fit_{f:04d}'/'output_pose.npz'
    rec=dict(frame=f,source=str(src),hypothesis=str(branch),first_fit_source=str(src),
             pose_source='draft_fallback' if f in fallback.get('frames',[]) else 'vposer_fit',wrist_source=str(src),fixed_draft_joints=[])
    d=np.load(src,allow_pickle=True)
    assert str(d['gender'])=='male'
    v=d['vertices'].reshape(1,-1,3).astype(np.float32);allv.append(v[0])
    np.savez_compressed(out/'poses'/f'frame_{f:04d}.npz',**{k:d[k] for k in names},vertices=v,verts_world=v,faces=d['faces'])
    record.append(dict(rec,sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
crop=dict(verts_world=np.concatenate(allv)[None]);scene=Path(os.environ['SCENE_MESH'])
# a moving scan fragment of the draft (motion_spec metadata.moving_objects, e.g. the iron) is cut out of the collision scene
# (hsi/moving_objects.py = bake_video's crop): its original copy no longer collides with the body, the held object is represented by its
# contacts (targets carried by object_transforms). The edited mesh is this hypothesis' own scene (moving_removed_scene.ply;
# scene_mesh_override.txt tells run_keyframe_abc.sh to give it to the optimizer too).
sys.path.insert(0,str(ROOT/'hsi'))
import moving_objects as _MO
_mos=_MO.specs(branch/'draft'/ex)
if _mos:
    import trimesh
    _mr=out/'moving_removed_scene.ply'
    if not _mr.exists():
        _m=trimesh.load(scene,process=False);_s=_MO.remove(_m,_mos);_s.export(_mr)
        print('MOVING_OBJECTS_REMOVED',[o['id'] for o in _mos],len(_m.faces)-len(_s.faces),'faces',flush=True)
    scene=_mr;(out/'scene_mesh_override.txt').write_text(str(_mr)+'\n')
elif (out/'scene_mesh_override.txt').exists():(out/'scene_mesh_override.txt').unlink()
if assets:
    sys.path.insert(0,str(ROOT/'hsi'))
    from scene_asset_bundle import build_bundle
    manifest=json.loads(assets.read_text())
    from contact_surface_assets import matrix_at
    moving=[q for q in manifest['parts'] if q.get('motion')]
    if moving:
        # Moving parts (pedals) follow the draft's own per-frame controller transforms, exactly as
        # bake_video/export_assets place them; A/B/C gets explicit keyframe matrices.
        specs=json.loads((branch/'draft'/ex/'frame_specs.json').read_text())
        tf=dict(version='scene_asset_frame_transforms_v1',frame_domain='draft',coordinate_system='world_z_up',units='metres',frames={})
        for f in frames:
            ot=specs[f-1].get('object_transforms',{})
            tf['frames'][str(f)]={q['id']:dict(matrix_world=matrix_at(q,f,ot).tolist(),evidence='draft object_transforms['+q['motion']['controller_id']+'] at draft frame '+str(f)) for q in moving}
        (out/'asset_frame_transforms.json').write_text(json.dumps(tf,indent=1)+'\n')
        # The SDF is one static field: it holds only the static slabs.
        static=dict(manifest,parts=[q for q in manifest['parts'] if not q.get('motion')]);sdf_assets=out/'sdf_static_assets.json'
        sdf_assets.write_text(json.dumps(static,indent=1)+'\n')
    else:sdf_assets=assets
    if not (out/'sdf_scene/bundle.json').exists():build_bundle(scene,sdf_assets,out/'sdf_scene',frames[0],'draft')
    crop['scene_bundle_path']=np.asarray(str(out/'sdf_scene/bundle.json'))
    scene=Path(json.loads((out/'sdf_scene/bundle.json').read_text())['collision_mesh_path'])
if old_inputs is not None:
    changed=[r['frame'] for r in record if r['sha256']!={o['frame']:o['sha256'] for o in old_inputs.get('sources',[])}.get(r['frame'])]
    changed+=(['fallback'] if (old_inputs.get('first_fit_fallback') or None)!=(fallback or None) else [])+(['frames'] if old_inputs.get('frames')!=frames else [])
    if changed and (out/'sdf').exists():
        import time;aside=out/'_before_refit'/time.strftime('%m%d_%H%M%S');aside.mkdir(parents=True);(out/'sdf').rename(aside/'sdf')
        (out/'inputs.json').rename(aside/'inputs.json');print('FIRST_FIT_CHANGED',changed,'old SDF moved to',aside,flush=True)
np.savez_compressed(out/'sdf_crop_pose.npz',**crop)
(out/'sdf_scene_path.txt').write_text(str(scene)+'\n')
(out/'inputs.json').write_text(json.dumps(dict(stage='Actual original five-target VPoser fit'+(' (draft-pose fallback for frames '+str(fallback['frames'])+')' if fallback.get('frames') else ''),first_fit_fallback=fallback or None,first_fit_policy='public_tools_only_v1',gender='male',frames=frames,sources=record,
    sdf_scene=str(scene),scene_assets=str(assets) if assets else None,
    sdf_crop='Union of all keyframe body vertices; bounds only, no body-conditioned occupancy'),indent=2)+'\n')
print(key,hid,frames,scene)
