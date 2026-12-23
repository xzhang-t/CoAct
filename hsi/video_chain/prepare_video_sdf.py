"""Video chain scene SDF, built exactly like the draft's (hsi/pipeline/prepare_keyframe_abc.py).
video A/B/C = draft A/B/C; the only difference is the input (aligned GVHMR pose, video contacts).
    python -m hsi.video_chain.prepare_video_sdf <chain dir> [<assets_no_seat.json>] (gvhmr env, compute node)
Writes <chain>/sdf_crop_pose.npz (union of the aligned keyframe bodies; crop bounds only), <chain>/sdf_scene/bundle.json
(scan + STATIC slabs, only with assets), <chain>/sdf_scene_path.txt, and <chain>/sdf_static_assets.json when the manifest
has moving parts (pedals): as in the draft those are contact targets only, never collision, and the SDF is one static field.
Prints the --scene-assets manifest A/B/C must use (empty without assets)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene_asset_bundle import build_bundle

out = Path(sys.argv[1]).resolve(); assets = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 and sys.argv[2] else None
frames = json.loads((out/'rich_contacts/full_contacts.json').read_text())['representative_frames']
docs = [np.load(out/f'aligned_inputs/vf_{f:04d}/aligned_input.npz', allow_pickle=True) for f in frames]
scenes = {str(d['scene_mesh_path'].item()) for d in docs}
assert len(scenes) == 1, f'aligned inputs disagree on the scene: {scenes}'
scene = Path(scenes.pop())
crop = dict(verts_world=np.concatenate([d['verts_world'][0] for d in docs])[None].astype(np.float32))
abc_assets = ''
if assets:
    manifest = json.loads(assets.read_text())
    if any(q.get('motion') for q in manifest['parts']):
        static = dict(manifest, parts=[q for q in manifest['parts'] if not q.get('motion')])
        sdf_assets = out/'sdf_static_assets.json'; sdf_assets.write_text(json.dumps(static, indent=1)+'\n')
    else: sdf_assets = assets
    if not (out/'sdf_scene/bundle.json').exists(): build_bundle(scene, sdf_assets, out/'sdf_scene', frames[0], 'video')
    crop['scene_bundle_path'] = np.asarray(str(out/'sdf_scene/bundle.json'))
    scene = Path(json.loads((out/'sdf_scene/bundle.json').read_text())['collision_mesh_path']); abc_assets = str(sdf_assets)
np.savez_compressed(out/'sdf_crop_pose.npz', **crop)
(out/'sdf_scene_path.txt').write_text(str(scene)+'\n')
(out/'abc_scene_assets.txt').write_text(abc_assets+'\n')
print('VIDEO_SDF_PREPARED', out, frames, scene, abc_assets or '-', flush=True)
