"""Render the keyframe-aligned GVHMR bodies with the exact keyframe-render setup. Step 1 (gvhmr env): for each calib keyframe, GVHMR params of the matched video
frame -> SMPL-X NEUTRAL (checked < 0.1 mm) + calib
translation. Step 2 (blender env): render_experiment.py with the case's optimized_render_inputs/
output_no_seat.blend (same camera, lens, decor mask, lights, material) -> keyframe_renders/gvhmr_aligned/.
    gvhmr-python render_gvhmr_keyframes.py <hypothesis dir>"""
import hsi_paths
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, torch, smplx
from scipy.spatial.transform import Rotation
ROOT = Path(hsi_paths.ROOT); h = Path(sys.argv[1]).resolve()
cands = sorted([d for d in (h / 'video_gen').glob('gvhmr_astra*') if (d / 'calib' / 'keyframe_calib.npz').exists()], key=lambda d: d.stat().st_mtime)
assert cands, 'no calibrated GVHMR'; g = cands[-1]
md = np.load(g / 'scene/motion_decoded.npz', allow_pickle=True); cal = np.load(g / 'calib/keyframe_calib.npz')
T = md['T_cam2world'].astype(float); R, t = T[:3, :3], T[:3, 3]
kw = dict(gender='neutral', ext='npz', use_pca=False, num_betas=10, num_expression_coeffs=10, use_face_contour=False)
mp = Path(hsi_paths.smplx('neutral')); model = smplx.SMPLX(str(mp), flat_hand_mean=True, **kw).eval(); mean = smplx.SMPLX(str(mp), flat_hand_mean=False, **kw).eval()
mapping = torch.load(Path(hsi_paths.GVHMR)/'hmr4d/utils/body_model/smplx2smpl_sparse.pt', weights_only=False)
work = h / 'gvhmr_aligned_render_inputs'; work.mkdir(exist_ok=True); entries = []; vfmap = {}
for i, kf in enumerate(cal['keyframes']):
    kf = int(kf); vf = int(cal['video_frames'][i]); delta = cal['translation'][i].astype(float)
    betas = md['betas'][vf:vf + 1].astype(np.float32)
    with torch.no_grad(): J0 = model(betas=torch.from_numpy(betas)).joints[0, 0].numpy().astype(float)
    go = Rotation.from_matrix(R @ Rotation.from_rotvec(md['global_orient'][vf]).as_matrix()).as_rotvec(); tr = R @ (J0 + md['transl'][vf]) + t - J0 + delta
    p = dict(body_pose=md['body_pose'][vf:vf + 1].astype(np.float32), betas=betas, global_orient=go[None].astype(np.float32), transl=tr[None].astype(np.float32),
             left_hand_pose=mean.left_hand_mean.detach().numpy()[None], right_hand_pose=mean.right_hand_mean.detach().numpy()[None])
    with torch.no_grad(): v = model(**{k: torch.from_numpy(x) for k, x in p.items()}).vertices[0]; vs = torch.sparse.mm(mapping, v.to(dtype=mapping.dtype)).numpy()
    err = float(np.linalg.norm(vs - (md['verts_world'][vf] + delta), axis=1).max()); assert err < 1e-4, (kf, err)
    np.savez_compressed(work / f'frame_{kf:04d}.npz', vertices=v.numpy()[None].astype(np.float32), source=str(g), video_frame=vf)
    entries.append(dict(stage='gvhmr_aligned', frame=kf, path=str(work / f'frame_{kf:04d}.npz'), targets={})); vfmap[kf] = vf
cj = json.loads((g / 'calib' / 'keyframe_calib.json').read_text())
(work / 'entries.json').write_text(json.dumps(entries, indent=1)); (work / 'video_frames.json').write_text(json.dumps(dict(gvhmr_dir=str(g), keyframe_to_video_frame=vfmap,
    unmatched_keyframes=cj.get('unmatched_keyframes', [])), indent=1))
BPY = hsi_paths.python('blender'); tag = 'gvhmr_aligned'; RUN = Path(__file__).resolve().parent
blend = h / 'optimized_render_inputs' / 'output_no_seat.blend'
if not blend.exists():  # older renders kept no scene file: rebuild it exactly like render_optimized.py
    ex = json.loads((h / 'run_config.json').read_text())['example']; blend = work / 'scene.blend'
    subprocess.run([BPY, str(RUN / 'strip_seat_slabs.py'), str(h / 'draft' / ex / 'output.blend'), str(blend)], check=True)
    sid = json.loads((Path(hsi_paths.EXAMPLES) / ex / 'scene_info.json').read_text())['scene']; reg = RUN / 'scene_full' / f'decor_{sid}.json'
    if reg.exists(): subprocess.run([BPY, str(RUN / 'recolor_scene_region.py'), str(blend), str(blend), str(reg)], check=True)
    vp = h / 'keyframe_renders' / 'view_pose.json'
    if vp.exists(): subprocess.run([BPY, str(RUN / 'set_render_camera.py'), str(blend), str(blend), str(vp)], check=True)
subprocess.run([BPY, '-u', str(ROOT / 'hsi/motion_refinement/render_experiment.py'), '--animated-scene', str(blend), '--folder', str(h), '--entries-json', str(work / 'entries.json'),
                '--views', 'reference', '--width', '1024', '--height', '768', '--body-style', 'neutral', '--hide-targets', '--no-export', '--threads', '3', '--samples', '8',
                '--camera-info-view', 'reference', '--force', '--output-subdir', f'keyframe_renders/{tag}_raw', '--manifest-prefix', f'{tag}_',
                '--camera-info', str(h / f'keyframe_renders/{tag}_camera.json')], check=True, cwd=ROOT)
man = json.loads((h / f'{tag}_render_manifest.json').read_text()); dest = h / 'keyframe_renders' / tag; dest.mkdir(exist_ok=True)
for e in man['entries'] if isinstance(man, dict) else man:
    shutil.copy2(h / e['images']['reference'], dest / f"frame_{e['frame']:04d}__reference.png")
shutil.copy2(work / 'video_frames.json', dest / 'video_frames.json')
same = json.loads((h / f'keyframe_renders/{tag}_camera.json').read_text()) == json.loads((h / 'keyframe_renders/optimized/camera.json').read_text())
print('GVHMR_ALIGNED_RENDERED', h.parents[2].name, h.name, len(entries), 'keyframes; camera identical to optimized renders:', same)
