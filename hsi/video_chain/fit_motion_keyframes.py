"""Fit the full video motion to the optimized keyframes.
    python -m hsi.video_chain.fit_motion_keyframes <chain dir> [--abc abc]
Base motion = the GVHMR motion of every video frame, placed in the scene with the keyframe calibration
(render camera + keyframe-calib translation interpolated in video time). At every keyframe video frame with an A/B/C
result the correction from the GVHMR input to Stage C is measured (world root rotation, per-joint rotations,
root translation, hands). Corrections are interpolated between keyframes (slerp per joint, linear translation) and
held constant before the first / after the last keyframe, then applied to every frame -- so each keyframe reproduces
its Stage C pose exactly and the GVHMR motion's own timing and detail are kept in between.
Writes <chain>/motion_fit/motion_fit.npz (SMPL-X params + verts, base and fitted) and metrics.json. gvhmr env."""
import hsi_paths
import argparse, json
from pathlib import Path
import numpy as np, torch, smplx
from scipy.spatial.transform import Rotation as Rot, Slerp
ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(); p.add_argument('chain', type=Path); p.add_argument('--abc', default='abc')
p.add_argument('--smooth_sigma', type=float, default=1.5, help='Gaussian temporal smoothing (frames) of the GVHMR motion before the keyframe corrections; 0 = off')
p.add_argument('--local_window', type=int, default=8, help='tilt + joint corrections fade out over this many frames around each keyframe; 0 = interpolate everything')
p.add_argument('--base-motion', type=Path, help='Use an existing saved scene-world SMPL-X motion as the base; preserve its timing and hands and apply only the selected keyframe corrections')
p.add_argument('--base-shift', type=Path, help='npz with delta_m (n, 3), a per-frame world translation added to the placed GVHMR motion (align_2d_contact.py motion_B.npz)')
p.add_argument('--pose-anchors', type=Path, help='Explicit JSON keyframes [{frame, pose, reason}] and optional stabilized_intervals [{start,end,anchor_frame,joints,root,reason}]; preserve source poses')
a = p.parse_args()
O = a.chain.resolve(); cfg = json.loads((O / 'audit_config.json').read_text()); G = Path(cfg['gvhmr_dir'])
md = np.load(G / 'scene/motion_decoded.npz', allow_pickle=True); cal = np.load(G / 'calib/keyframe_calib.npz'); n = len(md['body_pose'])
T = md['T_cam2world'].astype(float); R, t = T[:3, :3], T[:3, 3]
kw = dict(gender='neutral', ext='npz', use_pca=False, num_betas=10, num_expression_coeffs=10, use_face_contour=False, batch_size=n)
model = smplx.SMPLX(str(Path(hsi_paths.smplx('neutral'))), flat_hand_mean=True, **kw).eval()
mean = smplx.SMPLX(str(Path(hsi_paths.smplx('neutral'))), flat_hand_mean=False, **kw).eval()
betas = md['betas'].astype(np.float32)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; model = model.to(DEV)   # whole-motion forward on the GPU
with torch.no_grad(): J0 = model(betas=torch.from_numpy(betas).to(DEV)).joints[:, 0].cpu().numpy().astype(float)
# base motion in the scene
delta = np.stack([np.interp(np.arange(n), cal['video_frames'], cal['translation'][:, j]) for j in range(3)], 1)
go = (Rot.from_matrix(R) * Rot.from_rotvec(md['global_orient'])).as_rotvec()
tr = (R @ (J0 + md['transl']).T).T + t - J0 + delta
if a.base_shift: tr = tr + np.load(a.base_shift)['delta_m'].astype(float).reshape(n, 3)   # B: per-frame shift (2D + re-planned contacts)
pose = md['body_pose'].reshape(n, 21, 3).astype(float)
go_raw, tr_raw, pose_raw = go.copy(), tr.copy(), pose.copy()  # GVHMR as estimated (kept as base_* for comparison)
if a.smooth_sigma > 0 and not a.base_motion:
    # GVHMR shivers frame to frame where the person is occluded. Gaussian low-pass in time on root translation and on every joint rotation
    # (quaternions, sign-aligned, renormalised) BEFORE the keyframe corrections are measured, so keyframes still reproduce their Stage C
    # pose exactly.
    from scipy.ndimage import gaussian_filter1d
    def smooth_rot(rv):
        q = Rot.from_rotvec(rv).as_quat()
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
        q = gaussian_filter1d(q, a.smooth_sigma, axis=0, mode='nearest'); return Rot.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_rotvec()
    tr = gaussian_filter1d(tr, a.smooth_sigma, axis=0, mode='nearest'); go = smooth_rot(go)
    pose = np.stack([smooth_rot(pose[:, j]) for j in range(21)], 1)
lh0 = mean.left_hand_mean.detach().numpy().astype(float); rh0 = mean.right_hand_mean.detach().numpy().astype(float)
supplied = None
if a.base_motion:
    supplied = np.load(a.base_motion, allow_pickle=False)
    if len(supplied['transl']) != n:
        raise ValueError('Saved base motion must match the video frame count')
    go = np.asarray(supplied['global_orient'], float).reshape(n, 3)
    tr = np.asarray(supplied['transl'], float).reshape(n, 3)
    pose = np.asarray(supplied['body_pose'], float).reshape(n, 21, 3)
    betas = np.asarray(supplied['betas'], np.float32)
    if betas.ndim == 1 or len(betas) == 1:
        betas = np.repeat(betas.reshape(1, -1), n, axis=0)
    go_raw, tr_raw, pose_raw = go.copy(), tr.copy(), pose.copy()
# keyframe corrections
summ = {'keyframes': []} if a.pose_anchors else json.loads((O / a.abc / 'summary.json').read_text())
from hsi.video_chain.pose_selection import resolve_pose
keys = []; selections=[]
for k in summ['keyframes']:
    selected=resolve_pose(O/a.abc/f"vf_{k['video_frame']:04d}",k);selections.append(dict(video_frame=int(k['video_frame']),**selected))
    if selected['usable']:
        z=np.load(selected['path'],allow_pickle=True); ai=Path(selected['path']).parent/'aligned_input.npz'
        # a keyframe pose on another body would be applied to the video body 6-7 cm off -> refuse loudly
        if ai.exists() and 'betas' in z.files:
            ab=np.load(ai,allow_pickle=True)['betas']
            if not np.allclose(np.asarray(z['betas']).ravel()[:10],np.asarray(ab).ravel()[:10],atol=1e-4):
                raise ValueError(f"keyframe vf{k['video_frame']}: selected pose {selected['path']} has other body betas than the video body; re-optimize it on the video body first")
        keys.append((int(k['video_frame']),z))
anchor_spec = None
if a.pose_anchors:
    anchor_spec = json.loads(a.pose_anchors.read_text())
    keys = []; selections = []
    for item in anchor_spec['keyframes']:
        vf = int(item['frame']); path = Path(item.get('pose') or item['motion']).resolve()
        if not 0 <= vf < n or not item.get('reason'):
            raise ValueError('Every explicit anchor needs an in-range frame and provenance reason')
        data = dict(np.load(path, allow_pickle=True))
        if 'motion' in item:
            source_frame = int(item.get('source_frame', vf)); count = len(data['transl'])
            if not 0 <= source_frame < count:
                raise ValueError('Anchor source frame is outside the saved motion')
            for name in ('transl','global_orient','body_pose','left_hand_pose','right_hand_pose','verts_world','betas'):
                if name in data and np.asarray(data[name]).ndim > 1 and len(data[name]) == count:
                    data[name] = data[name][source_frame:source_frame+1]
        if 'translation_m' in item:
            shift = np.asarray(item['translation_m'], dtype=float)
            if shift.shape != (3,) or not np.isfinite(shift).all():
                raise ValueError('Anchor translation must be a finite xyz vector')
            data['transl'] = data['transl'] + shift
            data['verts_world'] = data['verts_world'] + shift
        keys.append((vf, data))
        selections.append(dict(video_frame=vf, path=str(path), usable=True,
                               stage_c_executed=False, execution_status='explicit_saved_pose_anchor',
                               reason=item['reason'], source_frame=item.get('source_frame')))
if not keys:raise ValueError('No usable selected keyframe or saved input for motion fitting')
if cfg.get('retain_video_endpoints', False):
    from hsi.video_chain.endpoints import require_endpoints
    # an airborne endpoint the selector moved (video_keyframes.json airborne_shifts, selector frame = video frame + 1)
    _vk = O / 'contact_replan/video_keyframes.json'
    _sh = {int(f) - 1: int(g) - 1 for f, g in json.loads(_vk.read_text()).get('airborne_shifts', {}).items()} if _vk.exists() else {}
    require_endpoints([vf for vf, _ in keys], n, _sh)
if len({v for v,_ in keys})!=len(keys):raise ValueError('Duplicate video frame in ABC summary; merge contacts before optimization')
keys.sort(key=lambda x: x[0]); kv = np.array([v for v, _ in keys], float)
dgo = Rot.from_rotvec(np.stack([(Rot.from_rotvec(c['global_orient'][0]) * Rot.from_rotvec(go[v]).inv()).as_rotvec() for v, c in keys]))
dpose = np.stack([(Rot.from_rotvec(c['body_pose'][0].reshape(21, 3)) * Rot.from_rotvec(pose[v]).inv()).as_rotvec() for v, c in keys])  # (K,21,3)
dtr = np.stack([c['transl'][0] - tr[v] for v, c in keys]); lhk = np.stack([c['left_hand_pose'][0] for _, c in keys]); rhk = np.stack([c['right_hand_pose'][0] for _, c in keys])
tq = np.clip(np.arange(n), kv[0], kv[-1])  # hold before the first / after the last keyframe
if a.local_window > 0:
    # heading (yaw about world z) interpolated across keyframes; tilt and joint corrections only near each keyframe
    yaw = np.array([np.arctan2(*(r.apply([1., 0, 0])[[1, 0]])) for r in dgo]); yaw = np.unwrap(yaw)
    tilt = [Rot.from_rotvec([0, 0, -y]) * r for y, r in zip(yaw, dgo)]  # dgo = Rz(yaw) * tilt
    yaw_t = np.interp(tq, kv, yaw); go_c = []; pose_c = np.zeros((n, 21, 3))
    # each keyframe's tilt/joint correction fades with a cosine over at most local_window frames, but never past the neighbouring keyframe
    # (window = min(local_window, gap) on each side), and the corrections are SUMMED. Between close keyframes the two weights add up to 1
    # (smooth cross-fade); before, the nearest keyframe switched at the midpoint and the pose jumped. Each keyframe still gets exactly its
    # own correction.
    tv = np.array([t.as_rotvec() for t in tilt])
    for f in range(n):
        wsum_t = np.zeros(3); pose_c[f] = 0
        for i in range(len(kv)):
            d = f - kv[i]
            gap = (kv[i + 1] - kv[i]) if d > 0 and i + 1 < len(kv) else (kv[i] - kv[i - 1]) if d < 0 and i > 0 else np.inf
            win = min(a.local_window, gap); ad = abs(d)
            if ad >= win: continue
            w = .5 * (1 + np.cos(np.pi * ad / win)); wsum_t += w * tv[i]; pose_c[f] += w * dpose[i]
        go_c.append(Rot.from_rotvec([0, 0, yaw_t[f]]) * Rot.from_rotvec(wsum_t))
    go_c = Rot.concatenate(go_c)
elif len(keys) > 1:
    go_c = Slerp(kv, dgo)(tq)
    pose_c = np.stack([Slerp(kv, Rot.from_rotvec(dpose[:, j]))(tq).as_rotvec() for j in range(21)], 1)
else:
    go_c = Rot.from_rotvec(np.repeat(dgo.as_rotvec(), n, 0)); pose_c = np.repeat(dpose, n, 0)
lerp = lambda arr: np.stack([np.interp(tq, kv, arr[:, j]) for j in range(arr.shape[1])], 1)
go_f = (go_c * Rot.from_rotvec(go)).as_rotvec(); tr_f = tr + lerp(dtr)
pose_f = (Rot.from_rotvec(pose_c.reshape(-1, 3)) * Rot.from_rotvec(pose.reshape(-1, 3))).as_rotvec().reshape(n, 63)
lh_f, rh_f = lerp(lhk), lerp(rhk)
if supplied is not None:
    lh_base = np.asarray(supplied['left_hand_pose'], float).reshape(n, 45)
    rh_base = np.asarray(supplied['right_hand_pose'], float).reshape(n, 45)
    lh_f = lh_base + lerp(lhk-lh_base[kv.astype(int)])
    rh_f = rh_base + lerp(rhk-rh_base[kv.astype(int)])

# Explicit support holds are useful when an existing motion's seated root/legs
# drift after keyframe correction. Other joints retain the supplied motion.
# The boundaries must be anchors: never silently introduce a discontinuity.
for interval in (anchor_spec or {}).get('stabilized_intervals', []):
    start, end, anchor = (int(interval[k]) for k in ('start','end','anchor_frame'))
    if not (0 <= start <= anchor <= end < n) or not interval.get('reason'):
        raise ValueError('Invalid stabilization interval or missing provenance reason')
    if start not in kv or (end < n-1 and end not in kv):
        raise ValueError('Stabilization boundaries must be explicit anchors (or the final frame)')
    joints = np.asarray(interval.get('joints', []), dtype=int)
    if np.any((joints < 0) | (joints >= 21)) or len(set(joints.tolist())) != len(joints):
        raise ValueError('Stabilized joints are unique zero-based body_pose indices 0..20')
    pf = pose_f.reshape(n,21,3)
    pf[start:end+1,joints] = pf[anchor,joints]
    if interval.get('root', False):
        go_f[start:end+1] = go_f[anchor]
        tr_f[start:end+1] = tr_f[anchor]

def decode(go_, pose_, tr_, lh, rh):
    with torch.no_grad():
        t32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=DEV)
        return model(betas=torch.from_numpy(betas).to(DEV), global_orient=t32(go_), body_pose=t32(pose_), transl=t32(tr_), left_hand_pose=t32(lh),
                     right_hand_pose=t32(rh)).vertices.cpu().numpy()
Vb = decode(go_raw, pose_raw.reshape(n, 63), tr_raw, lh_base if supplied is not None else np.repeat(lh0[None], n, 0), rh_base if supplied is not None else np.repeat(rh0[None], n, 0)); Vf = decode(go_f, pose_f, tr_f, lh_f, rh_f)
kerr = {int(v): float(np.abs(Vf[v] - c['verts_world'][0]).max()) for v, c in keys}
if a.pose_anchors and max(kerr.values()) > 1e-4:
    raise ValueError(f'Explicit anchors or stabilization conflict; keyframe reproduction errors: {kerr}')
vel = lambda V: np.linalg.norm(np.diff(V, axis=0), axis=-1).mean(-1) * 100
out = O / 'motion_fit'; out.mkdir(exist_ok=True)
np.savez_compressed(out / 'motion_fit.npz', global_orient=go_f, body_pose=pose_f, transl=tr_f, left_hand_pose=lh_f, right_hand_pose=rh_f, betas=betas,
                    verts_world=Vf.astype(np.float32), base_global_orient=go_raw, base_body_pose=pose_raw.reshape(n, 63), base_transl=tr_raw, base_verts_world=Vb.astype(np.float32),
                    faces=model.faces.astype(np.int32), keyframe_video_frames=kv.astype(int))
m = dict(selected_keyframe_sources=selections,all_keyframes_completed_c=all(s['stage_c_executed'] for s in selections),frames=n, keyframes=kv.astype(int).tolist(), keyframe_reproduction_max_err_m=kerr,
         mean_vertex_shift_cm=float(np.linalg.norm(Vf - Vb, axis=-1).mean() * 100), per_frame_shift_cm=(np.linalg.norm(Vf - Vb, axis=-1).mean(-1) * 100).round(2).tolist(),
         mean_vertex_speed_cm_per_frame=dict(base=float(vel(Vb).mean()), fitted=float(vel(Vf).mean())), max_vertex_speed_cm_per_frame=dict(base=float(vel(Vb).max()), fitted=float(vel(Vf).max())),
         method=('GVHMR motion + keyframe corrections (selected pose minus GVHMR input; actual stage recorded per frame): translation and heading interpolated between keyframes; root tilt and joint corrections only within ' + str(a.local_window) + ' frames of each keyframe (cosine falloff)') if a.local_window else 'GVHMR motion + keyframe corrections interpolated between keyframes (slerp per joint and root, linear translation)', local_window=a.local_window)
if a.base_motion:
    import hashlib
    m.update(base_motion=str(a.base_motion.resolve()), base_motion_sha256=hashlib.sha256(a.base_motion.read_bytes()).hexdigest(),
             method=m['method'].replace('GVHMR motion', 'Supplied saved motion').replace('GVHMR input', 'supplied base frame'),
             base_smoothing_repeated=False)
if a.pose_anchors:
    m.update(pose_anchor_spec=str(a.pose_anchors.resolve()), explicit_anchor_provenance=anchor_spec)
if a.base_shift: m['base_shift'] = str(a.base_shift.resolve())
(out / 'metrics.json').write_text(json.dumps(m, indent=1)); print('MOTION_FIT', O.name, json.dumps({k: v for k, v in m.items() if k != 'per_frame_shift_cm'}))
