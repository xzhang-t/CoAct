#!/usr/bin/env python3
"""Calibrate a GVHMR motion against the keyframe poses it was generated from
(same fixed camera). Keyframes only — the rest of the motion is not touched.

  1. MATCH  — which GVHMR frame is each keyframe? Both bodies are reduced to the
     22 shared body joints (SMPL / SMPL-X J_regressor on the posed mesh, indices
     0..21 have the same meaning in both models). Cost of keyframe k vs frame t:
        pose  : MPJPE after removing the mean offset (translation-free, so the
                GVHMR depth error does not count; orientation still does)
        image : mean 2D joint error through the shared camera, converted to metres
                at the keyframe's depth (px / f * depth)
     cost = pose + image, then a monotone DP (keyframe order, gap >= --min_gap).
  2. ALIGN  — translate each matched GVHMR frame onto its keyframe: robust mean of
     the per-joint offsets, iteratively dropping the worst --trim fraction
     ("most joints"). The translation is reported split into the component along
     the camera ray (depth) and the rest.

Inputs: --gvhmr_dir (has scene/motion_decoded.npz from Step 5), --hyp_dir
(.../hypothesis_0000), --stage initial|opti|vposer (the keyframe set the video was
generated from), camera from <hyp_dir>/renders/<stage>/camera.json.
Outputs in <gvhmr_dir>/calib/: keyframe_calib.json, keyframe_calib.npz,
overlay_kfNNNN_vfMMMM.png (video frame + joints), kfNNNN_{keyframe,gvhmr,gvhmr_aligned}.ply.
Run in the gvhmr env.
"""
import hsi_paths
import argparse, json, pickle
from pathlib import Path
import numpy as np

BM = Path(hsi_paths.gvhmr_ckpt('body_models'))
NJ = 22
JN = ['pelvis', 'l_hip', 'r_hip', 'spine1', 'l_knee', 'r_knee', 'spine2', 'l_ankle', 'r_ankle', 'spine3',
      'l_foot', 'r_foot', 'neck', 'l_collar', 'r_collar', 'head', 'l_shoulder', 'r_shoulder', 'l_elbow',
      'r_elbow', 'l_wrist', 'r_wrist']
BONES = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (7, 10), (8, 11), (9, 12),
         (12, 15), (9, 13), (9, 14), (13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21)]


def jreg_smpl():
    import scipy.sparse as sp
    class Stub:  # SMPL pkl may reference chumpy; we only need J_regressor
        def __init__(self, *a, **k): pass
        def __setstate__(self, s): pass

    class U(pickle.Unpickler):
        def find_class(self, m, n):
            return Stub if m.startswith('chumpy') else super().find_class(m, n)
    with open(BM / 'smpl/SMPL_NEUTRAL.pkl', 'rb') as f:
        d = U(f, encoding='latin1').load()
    J = d['J_regressor']
    return (J.toarray() if sp.issparse(J) else np.asarray(J))[:NJ]


def jreg_smplx(gender='neutral'):
    return np.load(BM / f'smplx/SMPLX_{gender.upper()}.npz', allow_pickle=True)['J_regressor'][:NJ]


def load_keyframes(hyp, stage):
    out = {}
    if stage == 'opti':
        # (drums / flipchart: frame_0040__prop_right_stick.npz crashed int(stem[-4:])): body poses only, never prop meshes
        for p in sorted((hyp / 'opti').glob('frame_[0-9][0-9][0-9][0-9].npz')):
            out[int(p.stem[-4:])] = np.load(p)['verts_world'].reshape(-1, 3)
    elif stage == 'vposer':
        for p in sorted((hyp / 'vposer').glob('fit_*/output_pose.npz')):
            out[int(p.parent.name[-4:])] = np.load(p)['vertices'].reshape(-1, 3)
    else:
        for p in sorted((hyp / 'initial').glob('frame_[0-9][0-9][0-9][0-9].npz')):
            out[int(p.stem[-4:])] = np.load(p)['vertices'].reshape(-1, 3)
    return out


def project(X, K, W2C):
    Xc = X @ W2C[:3, :3].T + W2C[:3, 3]
    uv = Xc @ K.T
    return uv[..., :2] / uv[..., 2:3], Xc[..., 2]


def monotone_min(C, min_gap):
    """C[k, t] cost; strictly increasing t_k with t_{k+1} - t_k >= min_gap, min total cost."""
    K, T = C.shape
    D = np.full((K, T), np.inf); B = np.zeros((K, T), int)
    D[0] = C[0]
    for k in range(1, K):
        best, arg = np.inf, -1
        for t in range(T):
            s = t - min_gap
            if s >= 0 and D[k - 1, s] < best:
                best, arg = D[k - 1, s], s
            D[k, t] = C[k, t] + best; B[k, t] = arg
    t = int(np.argmin(D[-1])); path = [t]
    for k in range(K - 1, 0, -1):
        t = B[k, t]; path.append(int(t))
    return path[::-1]


def robust_translation(Jk, Jg, trim, iters=5):
    d = Jk - Jg
    keep = np.ones(len(d), bool)
    for _ in range(iters):
        t = d[keep].mean(0)
        r = np.linalg.norm(d - t, axis=1)
        n_keep = max(int(round(len(d) * (1 - trim))), 3)
        new = np.zeros(len(d), bool); new[np.argsort(r)[:n_keep]] = True
        if (new == keep).all():
            break
        keep = new
    return d[keep].mean(0), keep


def write_ply(path, V, F, rgb):
    import trimesh
    m = trimesh.Trimesh(V, F, process=False)
    m.visual.vertex_colors = np.tile(np.r_[rgb, 255], (len(V), 1)).astype(np.uint8)
    m.export(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gvhmr_dir', required=True, type=Path)
    p.add_argument('--hyp_dir', required=True, type=Path)
    p.add_argument('--stage', required=True, choices=['initial', 'opti', 'vposer'])
    p.add_argument('--camera_json', type=Path, default=None)
    p.add_argument('--min_gap', type=int, default=1)
    p.add_argument('--draft_frames', type=int, default=None, help='draft length; default: <hyp>/../run_config.json or the last keyframe')
    p.add_argument('--time_window', type=float, default=.12,
                   help='search each keyframe only within +- this fraction of the video around its relative draft time; 0 = whole video')
    p.add_argument('--time_prior_m', type=float, default=.15,
                   help='weak timing prior: + this many metres of cost per full-video deviation of the video frame from '
                        'the keyframe\'s relative draft time; breaks ties between similar poses (bike h0 kf55 matched a standing frame)')
    p.add_argument('--time_tie_m', type=float, default=0.01,
                   help='time prior as a tie-break only: frames within this cost (m) of the best are tied; the one nearest the expected time wins. 0 = old additive --time_prior_m')
    p.add_argument('--trim', type=float, default=0.25, help='fraction of worst joints dropped')
    p.add_argument('--contact_weight', type=float, default=1.0,  # the 3D term is the plain mean over ALL joints; contact joints count only in 2D
                   
                   help='weight of the joints in contact at each keyframe in the pose term ('
                        'contact joints matter most); others weigh 1. Contacts from the draft frame_specs (sole -> '
                        'ankle+foot, palm/finger -> wrist). 1 = unweighted')
    p.add_argument('--contact_world_weight', type=float, default=0.0,
                   help='weight of the contact joints\' world distance to the keyframe (after one shared translation); 0 = off')
    p.add_argument('--max_contact_world_cm', type=float, default=None, help='with --contact_world_weight, keyframes whose contact joints stay farther than this (cm) in the scene are low confidence; default off')
    p.add_argument('--frame_specs', type=Path, default=None, help='default: <hyp>/draft/*/frame_specs.json (hyp = calib_hyp/../..)')
    p.add_argument('--pose_weight', type=float, default=1.0, help='weight of the centred 3D pose term (0 = 2D/silhouette only)')
    p.add_argument('--img_joints', choices=['contact', 'all'], default='contact',
                   help='2D term over the contact joints only (default) or all joints')
    p.add_argument('--img_contact_weight', type=float, default=1.0,  # only with --img_joints all
                   help='weight of the contact joints in the 2D image-joint term (the 3D pose term uses --contact_weight). 1 = unweighted.')
    p.add_argument('--sil_weight', type=float, default=0.5,  # cost = 3D all joints + 2D contact joints + silhouette x0.5
                   
                   help='m per unit of (1 - IoS) from the step-3 silhouette search (step3_gate.json search_scores); '
                        'adds the image silhouette to the 3D pose + 2D joint cost (bunk h0 kf69: pose-only picked vf80 '
                        'at the bottom of the ladder, the silhouette picks ~vf105 with the hands on the top rail). 0 = off')
    p.add_argument('--no_ply', action='store_true')
    # Default ONE translation for all keyframes = pooled robust translation of the best-matched keyframes (pose MPJPE <= --shared_tol x the
    # best, at least 2). Per-keyframe shifts dragged bodies with a different phase off their supports.
    p.add_argument('--per_keyframe', dest='shared_translation', action='store_false',
                   help='old behaviour: each keyframe gets its own robust translation')
    p.add_argument('--shared_translation', dest='shared_translation', action='store_true', default=True)
    p.add_argument('--shared_tol', type=float, default=1.25)
    p.add_argument('--out_name', default='calib', help='output dir under gvhmr_dir (variants: calib_perkf)')
    a = p.parse_args()

    cam = json.loads((a.camera_json or a.hyp_dir / 'renders' / a.stage / 'camera.json').read_text())
    K = np.array(cam['K'], float); W2C = np.array(cam['world_to_camera_opencv'], float)
    C2W = np.linalg.inv(W2C); cpos = C2W[:3, 3]; f = 0.5 * (K[0, 0] + K[1, 1])

    g = np.load(a.gvhmr_dir / 'scene' / 'motion_decoded.npz', allow_pickle=True)
    Vg = g['verts_world'].astype(float); Fg = g['faces']
    Jg = np.einsum('jv,tvc->tjc', jreg_smpl(), Vg)                    # (T,22,3)
    kfs = load_keyframes(a.hyp_dir, a.stage)
    kf_ids = sorted(kfs)
    Jx = jreg_smplx()
    Jk = np.stack([Jx @ kfs[k] for k in kf_ids])                         # (K,22,3)
    T = len(Jg)

    # 1. match
    uv_g, _ = project(Jg, K, W2C)                                        # (T,22,2)
    uv_k, z_k = project(Jk, K, W2C)                                      # (K,22,2)
    Jg_c = Jg - Jg.mean(1, keepdims=True); Jk_c = Jk - Jk.mean(1, keepdims=True)
    # per-keyframe joint weights: contact joints x --contact_weight
    Wj = np.ones((len(kf_ids), NJ)); CM = np.zeros((len(kf_ids), NJ), bool); CJ = {'sole': ['ankle', 'foot'], 'palm': ['wrist'], 'index_tip': ['wrist'], 'finger': ['wrist']}
    fsp = a.frame_specs or next(iter(sorted((a.hyp_dir.resolve().parents[1]).glob('draft/*/frame_specs.json'))), None)
    contact_joints = {}
    if fsp and Path(fsp).exists():
        specs = {int(f['frame']): f for f in json.loads(Path(fsp).read_text())}
        for i, k in enumerate(kf_ids):
            js = set()
            for c in specs.get(k, {}).get('constraints', []):
                if not c.get('contact'): continue
                side = 'l' if c['body_point'].startswith('left') else 'r'
                for key, names in CJ.items():
                    if key in c['body_point']: js.update(JN.index(f'{side}_{n}') for n in names)
            Wj[i, sorted(js)] = a.contact_weight; CM[i, sorted(js)] = True; contact_joints[k] = [JN[j] for j in sorted(js)]
    else: print('[calib] no frame_specs found -> no contact joints (unweighted pose, no world contact term)')
    pose = (np.linalg.norm(Jk_c[:, None] - Jg_c[None], axis=-1) * Wj[:, None]).sum(-1) / Wj.sum(-1)[:, None]   # (K,T) m, weighted
    img_px = np.linalg.norm(uv_k[:, None] - uv_g[None], axis=-1).mean(-1)         # (K,T) px
    if a.img_joints == 'contact':  # the 2D term uses ONLY the contact joints (keyframes without contacts: all joints)
        e2 = np.linalg.norm(uv_k[:, None] - uv_g[None], axis=-1); Mi = np.where(CM.any(1, keepdims=True), CM, True).astype(float)
        img_px = (e2 * Mi[:, None]).sum(-1) / Mi.sum(-1)[:, None]
    elif a.img_contact_weight != 1.0:  # weighted variant
        Wi = np.where(CM, a.img_contact_weight, 1.)
        img_px = (np.linalg.norm(uv_k[:, None] - uv_g[None], axis=-1) * Wi[:, None]).sum(-1) / Wi.sum(-1)[:, None]
    img_m = img_px / f * z_k.mean(1)[:, None]
    cost = a.pose_weight * pose + img_m; expect = None  # --pose_weight 0: image (2D) terms only
    gate = a.gvhmr_dir / 'step3_gate.json'; sil = None
    if a.sil_weight > 0 and gate.is_file():
        gj = json.loads(gate.read_text()); S = np.array(gj.get('search_scores') or [], float)
        gk = [int(r.get('keyframe', r.get('frame'))) for r in gj['keyframes']]
        if S.shape == (len(kf_ids), T) and gk == kf_ids and gj.get('metric', 'ios') == 'ios':
            sil = 1 - S / 100; cost = cost + a.sil_weight * sil
        elif S.ndim == 2 and S.shape == (len(gk), T) and set(gk) <= set(kf_ids) and gj.get('metric', 'ios') == 'ios':
            # keyframes that were not video inputs have no silhouette row -> 0
            sil = np.zeros((len(kf_ids), T)); sil[[kf_ids.index(k) for k in gk]] = 1 - S / 100; cost = cost + a.sil_weight * sil
        else: print('[calib] silhouette scores not usable (shape/keyframes/metric mismatch) -> pose + joints only')
    # Contact joints in the scene: a centred pose hides WHERE the hands/feet are. Pass 1 matches without it; pass 2 adds the mean world
    # distance of the keyframe's contact joints after one shared translation (from the pass-1 best-matched keyframes) x
    # --contact_world_weight.
    pose_cost = cost.copy(); cw_term = None
    nd = a.draft_frames
    if nd is None:
        for rc in [a.hyp_dir / 'run_config.json', a.hyp_dir.parent / 'run_config.json', a.hyp_dir.parent.parent / 'run_config.json']:
            if rc.exists(): nd = json.loads(rc.read_text()).get('draft_frames'); break
    nd = nd or max(kf_ids)
    def match(cost):
        base = cost.copy(); expect = None
        if a.time_prior_m > 0:  # weak prior: keyframe k sits near (k-1)/(N-1) of the video
            expect = np.array([(k - 1) / max(nd - 1, 1) * (T - 1) for k in kf_ids])
            dev = np.abs(np.arange(T)[None] - expect[:, None]) / max(T - 1, 1)
            if a.time_window > 0:  # prefer the original time: only frames inside the window are eligible
                cost = np.where(dev <= a.time_window, cost, cost + 100.)
            if a.time_tie_m > 0:  # time prior only breaks ties -- frames within time_tie_m of the keyframe's best cost are equal, nearest to the expected time wins
                lo = cost.min(1, keepdims=True); tie = cost <= lo + a.time_tie_m
                cost = np.where(tie, lo + 1e-3 * dev, cost)
            else:
                cost = cost + a.time_prior_m * dev
        path = monotone_min(cost, a.min_gap)
        # No matching pose: if a keyframe's chosen frame costs > 1.5x the median of the others (the video performs that phase differently,
        # e.g. bike h0 kf55 mounts over the saddle), use its expected time instead, kept between the neighbouring matches.
        unmatched = []
        if expect is not None and len(kf_ids) > 2:
            ch = np.array([base[i, t] for i, t in enumerate(path)]); med = np.median(ch)
            for i in range(len(kf_ids)):
                if ch[i] > 1.5 * med:  # keep the best-scoring frame, only flag it low-confidence (no fallback to the expected time)
                    unmatched.append(int(kf_ids[i]))
        return path, unmatched, cost
    path, unmatched, cost = match(pose_cost)
    if a.contact_world_weight > 0 and contact_joints:
        pm = np.array([pose[i, t] for i, t in enumerate(path)]); best = np.argsort(pm)
        use = [i for i in best if pm[i] <= a.shared_tol * pm[best[0]] and int(kf_ids[i]) not in unmatched]
        use = use if len(use) >= 2 else list(best[:2])
        t0, _ = robust_translation(np.concatenate([Jk[i] for i in use]), np.concatenate([Jg[path[i]] for i in use]), a.trim)
        cw_term = np.zeros((len(kf_ids), T))
        for i, k in enumerate(kf_ids):
            js = [JN.index(n) for n in contact_joints.get(k, [])]
            if js: cw_term[i] = np.linalg.norm(Jk[i][js][None] - (Jg[:, js] + t0), axis=-1).mean(-1)
        path, unmatched, cost = match(pose_cost + a.contact_world_weight * cw_term)
    if a.max_contact_world_cm and cw_term is not None:  # contact joints still this far from the keyframe in the scene -> low confidence
        far = [int(k) for i, k in enumerate(kf_ids) if cw_term[i, path[i]] * 100 > a.max_contact_world_cm and int(k) not in unmatched]
        if far: print('[calib] contact joints >', a.max_contact_world_cm, 'cm from the keyframe in the scene -> low confidence', far); unmatched += far
    if unmatched: print('[calib] low-confidence match (cost > 1.5x median of the others; best frame kept) for keyframes', unmatched)
    mask_map = {}
    if gate.is_file():
        for r in json.loads(gate.read_text())['keyframes']:
            mask_map[int(r.get('keyframe', r.get('frame')))] = r['video_frame']

    # 2. align
    rows, aligned, trans = [], [], []
    out = a.gvhmr_dir / a.out_name; out.mkdir(exist_ok=True)
    shared = None
    if a.shared_translation:
        pm = np.array([pose[i, t] for i, t in enumerate(path)]); best = np.argsort(pm)
        use = [i for i in best if pm[i] <= a.shared_tol * pm[best[0]]]
        use = use if len(use) >= 2 else list(best[:2])
        shared, _ = robust_translation(np.concatenate([Jk[i] for i in use]), np.concatenate([Jg[path[i]] for i in use]), a.trim)
        shared_from = [int(kf_ids[i]) for i in sorted(use)]
        print(f'[calib] shared translation {np.round(shared * 100, 1)} cm from keyframes {shared_from}')
    for i, (k, t) in enumerate(zip(kf_ids, path)):
        tr, keep = robust_translation(Jk[i], Jg[t], a.trim)
        if shared is not None:
            tr = shared; keep = np.zeros(NJ, bool)  # report only: kept = best (1 - trim) joints under the shared shift
            keep[np.argsort(np.linalg.norm(Jk[i] - Jg[t] - tr, axis=1))[:max(int(round(NJ * (1 - a.trim))), 3)]] = True
        ray = Jk[i][0] - cpos; ray /= np.linalg.norm(ray)                 # camera -> keyframe pelvis
        along = float(tr @ ray); perp = tr - along * ray
        before = np.linalg.norm(Jk[i] - Jg[t], axis=1); after = np.linalg.norm(Jk[i] - (Jg[t] + tr), axis=1)
        dg = float(np.linalg.norm(Jg[t][0] - cpos)); dk = float(np.linalg.norm(Jk[i][0] - cpos))
        r = dict(keyframe=k, video_frame=int(t), low_confidence=int(k) in unmatched, mask_gate_frame=mask_map.get(k),
                 cost=float(cost[i, t]), pose_mpjpe_cm=float(pose[i, t] * 100), image_err_px=float(img_px[i, t]),
                 silhouette_ios=None if sil is None else float((1 - sil[i, t]) * 100),
                 contact_world_cm=None if cw_term is None else float(cw_term[i, t] * 100),
                 best_unordered_frame=int(np.argmin(cost[i])),
                 translation_cm=(tr * 100).round(2).tolist(), translation_norm_cm=float(np.linalg.norm(tr) * 100),
                 along_ray_cm=along * 100, perp_ray_cm=float(np.linalg.norm(perp) * 100),
                 pelvis_depth_gvhmr_m=dg, pelvis_depth_keyframe_m=dk,
                 mpjpe_before_cm=float(before.mean() * 100), mpjpe_after_cm=float(after.mean() * 100),
                 mpjpe_after_kept_cm=float(after[keep].mean() * 100),
                 dropped_joints=[JN[j] for j in np.where(~keep)[0]],
                 per_joint_after_cm={JN[j]: round(float(after[j] * 100), 1) for j in range(NJ)})
        rows.append(r); aligned.append(Vg[t] + tr); trans.append(tr)
        print(f"kf {k:4d} -> vf {t:3d} (mask gate {mask_map.get(k)}, unordered best {r['best_unordered_frame']})  "
              f"pose {r['pose_mpjpe_cm']:.1f}cm img {r['image_err_px']:.1f}px | "
              f"move {r['translation_norm_cm']:.1f}cm (ray {along*100:+.1f}, perp {r['perp_ray_cm']:.1f}) "
              f"depth gv {dg:.2f} vs kf {dk:.2f}m | MPJPE {r['mpjpe_before_cm']:.1f} -> {r['mpjpe_after_cm']:.1f}cm "
              f"(kept {r['mpjpe_after_kept_cm']:.1f}, dropped {','.join(r['dropped_joints'])})")
        if not a.no_ply:
            write_ply(out / f'kf{k:04d}_keyframe.ply', kfs[k], np.load(next(iter(
                [a.hyp_dir / 'initial' / f'frame_{k:04d}.npz']))) ['faces'], [60, 170, 90])
            write_ply(out / f'kf{k:04d}_gvhmr.ply', Vg[t], Fg, [210, 80, 70])
            write_ply(out / f'kf{k:04d}_gvhmr_aligned.ply', Vg[t] + tr, Fg, [70, 110, 220])
        overlay(a.gvhmr_dir, out, k, t, uv_k[i], uv_g[t], project(Jg[t] + tr, K, W2C)[0], r)

    np.savez(out / 'keyframe_calib.npz', keyframes=np.array(kf_ids), video_frames=np.array(path),
             translation=np.array(trans), verts_aligned=np.array(aligned, np.float32), faces=Fg,
             joints_keyframe=Jk, joints_gvhmr=Jg[path], cost=cost)
    summ = dict(gvhmr_dir=str(a.gvhmr_dir), hyp_dir=str(a.hyp_dir), stage=a.stage, trim=a.trim,
                n_video_frames=T, mean_translation_cm=float(np.mean([r['translation_norm_cm'] for r in rows])),
                mean_along_ray_cm=float(np.mean([r['along_ray_cm'] for r in rows])),
                mpjpe_before_cm=float(np.mean([r['mpjpe_before_cm'] for r in rows])),
                mpjpe_after_cm=float(np.mean([r['mpjpe_after_cm'] for r in rows])), keyframes=rows,
                unmatched_keyframes=unmatched, low_confidence_keyframes=unmatched, time_window=a.time_window, time_prior_m=a.time_prior_m, sil_weight=a.sil_weight if sil is not None else 0., img_joints=a.img_joints, img_contact_weight=a.img_contact_weight, time_tie_m=a.time_tie_m, contact_weight=a.contact_weight, contact_joints=contact_joints, contact_world_weight=a.contact_world_weight if cw_term is not None else 0.,
                shared_translation_cm=None if shared is None else (shared * 100).round(2).tolist(),
                shared_from_keyframes=shared_from if shared is not None else None)
    (out / 'keyframe_calib.json').write_text(json.dumps(summ, indent=1))
    print(f"[calib] mean move {summ['mean_translation_cm']:.1f}cm (along ray {summ['mean_along_ray_cm']:+.1f}cm)  "
          f"MPJPE {summ['mpjpe_before_cm']:.1f} -> {summ['mpjpe_after_cm']:.1f}cm  -> {out}")


def overlay(gdir, out, k, t, uk, ug, ua, r):
    import cv2
    cap = cv2.VideoCapture(str(gdir / '0_input_video.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES, t)
    ok, im = cap.read(); cap.release()
    if not ok:
        return
    for uv, col in ((ug, (70, 80, 210)), (ua, (220, 110, 70)), (uk, (90, 170, 60))):   # BGR: red gvhmr, blue aligned, green kf
        for a_, b_ in BONES:
            cv2.line(im, tuple(np.int32(uv[a_])), tuple(np.int32(uv[b_])), col, 2, cv2.LINE_AA)
        for q in uv:
            cv2.circle(im, tuple(np.int32(q)), 3, col, -1, cv2.LINE_AA)
    txt = [f"kf {k} -> video f{t}   move {r['translation_norm_cm']:.1f}cm (ray {r['along_ray_cm']:+.1f})",
           f"MPJPE {r['mpjpe_before_cm']:.1f} -> {r['mpjpe_after_cm']:.1f} cm",
           "green keyframe | red gvhmr | blue gvhmr aligned"]
    for i, s in enumerate(txt):
        cv2.putText(im, s, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, s, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / f'overlay_kf{k:04d}_vf{t:04d}.png'), im)


if __name__ == '__main__':
    main()
