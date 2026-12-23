"""Pass / fail of a chain's A/B/C keyframes.
    python -m hsi.video_chain.keyframe_pass <chain dir> [--ignore floaters.json] (gvhmr env)
Pass = every keyframe has a Stage C result and the deepest scene point inside the final body is <= PASS_CM. Exact inside test:
scene points (scan + completed slabs, vertices + triangle centres) whose closest body face has its normal pointing away, confirmed
by winding number > 0.5. Target gaps are never a failure reason.
--ignore: [{"vf": N, "bbox": [[x0,y0,z0],[x1,y1,z1]], "reason": "..."}] scan fragments (floaters) to leave out, case by case.
Writes <chain>/keyframe_pass.json."""
import hsi_paths
import argparse, json, sys
from pathlib import Path
import numpy as np, trimesh, smplx
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); 
PASS_CM = 5.  # fail only above 5 cm penetration
N = ['pelvis', 'left hip', 'right hip', 'spine', 'left knee', 'right knee', 'spine', 'left ankle', 'right ankle', 'chest', 'left foot', 'right foot', 'neck',
     'left collar', 'right collar', 'head', 'left shoulder', 'right shoulder', 'left elbow', 'right elbow', 'left wrist/hand', 'right wrist/hand']


def winding_gpu(V, F, P, chunk=1024):
    """Generalised winding number of points P w.r.t. the triangle mesh (V, F), torch (CUDA when available); van Oosterom-Strackee solid angles."""
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    c0 = np.asarray(V, np.float64).mean(0)   # float32 on centred coordinates (consumer GPUs run float64 ~64x slower; |W| vs 0.5 is robust)
    T = torch.tensor(np.asarray(V)[np.asarray(F)] - c0, dtype=torch.float32, device=dev); out = []
    for i in range(0, len(P), chunk):
        q = torch.tensor(P[i:i + chunk] - c0, dtype=torch.float32, device=dev)
        a, b, c = (T[None, :, k] - q[:, None] for k in range(3)); la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out.append((2 * torch.atan2(num, den)).sum(1) / (4 * np.pi))
    return torch.cat(out).abs().cpu().numpy() if out else np.zeros(0)


def inside(w, Jr, boxes=(), pose_path=None):
    d = np.load(pose_path or w / 'stage_C.npz'); V = d['verts_world'][0]; body = trimesh.Trimesh(V, d['faces'], process=False); J = Jr @ V
    cs = w / 'scene_assets/collision_scene.ply'
    scn = trimesh.load(cs if cs.exists() else str(np.load(w / 'aligned_input.npz', allow_pickle=True)['scene_mesh_path']), process=False)
    lo, hi = V.min(0) - .02, V.max(0) + .02; S = np.vstack([scn.vertices, scn.triangles_center]); S = S[((S >= lo) & (S <= hi)).all(1)]
    for b0, b1 in boxes: S = S[~((S >= np.array(b0)) & (S <= np.array(b1))).all(1)]
    if not len(S):return 0., []
    # points > 20 cm from every body vertex cannot be inside the body (torso half-thickness < 15 cm) -> exact test only on the rest
    from scipy.spatial import cKDTree
    S = S[cKDTree(V).query(S, distance_upper_bound=.2)[0] < .2]
    if not len(S):return 0., []
    # the inside test (winding number > 0.5 against the body mesh) for ALL candidate points runs on the GPU; the exact depth (closest body
    # point, CPU) only for the few inside points. Before: CPU closest_point over every point in the body box .
    ins = winding_gpu(V, d['faces'], S) > .5
    if not ins.any(): return 0., []
    P = S[ins]; dist = trimesh.proximity.closest_point(body, P)[1]
    if not len(P): return 0., []
    lab = np.argmin(np.linalg.norm(P[:, None] - J[None], axis=-1), 1); parts = {}
    for j, x in zip(lab, dist): parts[N[j]] = max(parts.get(N[j], 0), x * 100)
    return float(dist.max() * 100), sorted(((k, round(v, 1)) for k, v in parts.items()), key=lambda t: -t[1])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('chain', type=Path); p.add_argument('--ignore', type=Path); a = p.parse_args()
    Jr = smplx.SMPLX(str(Path(hsi_paths.smplx('neutral'))), use_pca=False).J_regressor.numpy()[:22]
    FL = json.loads(a.ignore.read_text()) if a.ignore else []
    from hsi.video_chain.pose_selection import resolve_pose
    S = json.loads((a.chain / 'abc/summary.json').read_text()); rows, reasons = [], []
    for k in S['keyframes']:
        vf = int(k['video_frame']); w = a.chain / 'abc' / f'vf_{vf:04d}'
        selected=resolve_pose(w,k)
        if not selected['usable']: rows.append(dict(vf=vf,ok=False,selection=selected,reason='no usable pose')); reasons.append(f'vf{vf}: no usable pose'); continue
        fl = [x for x in FL if x['vf'] == vf]; mx, parts = inside(w, Jr, [x['bbox'] for x in fl],selected['path']); deep = [q for q in parts if q[1] > PASS_CM]
        rows.append(dict(vf=vf, ok=mx <= PASS_CM and selected['stage_c_executed'],geometry_passed=mx<=PASS_CM,abc_completed=selected['stage_c_executed'],selection=selected, max_pen_cm=round(mx, 1), parts=parts[:4], ignored=[x['reason'] for x in fl]))
        if not selected['stage_c_executed']:reasons.append(f"vf{vf}: selected {selected['final_stage']} ({selected['execution_status']}), not completed C")
        if deep: reasons.append(f'vf{vf}: ' + ', '.join(f'{q} {v} cm into the scene' for q, v in deep))
        print('KEYFRAME', vf, rows[-1], flush=True)
    if not S.get('complete',False):reasons.append('ABC frame inventory is incomplete or unverified')
    if not rows:reasons.append('No keyframes in ABC summary')
    out = dict(ok=not reasons,usable_for_motion=all(r.get('selection',{}).get('usable',False) for r in rows),execution_status='completed' if not reasons else 'best_effort', pass_cm=PASS_CM, reasons=reasons, keyframes=rows, rule=f'every keyframe has A/B/C and the deepest scene point inside the final body <= {PASS_CM:g} cm (exact inside test)')
    (a.chain / 'keyframe_pass.json').write_text(json.dumps(out, indent=1)); print('KEYFRAME_PASS', 'PASS' if out['ok'] else 'FAIL', reasons)
