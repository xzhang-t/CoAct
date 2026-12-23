"""Draft keyframe pose as a second video A/B/C candidate.

climb_shelf h0 vf152 (= draft kf120): all four video contacts are the draft kf120 targets (0.0 cm), but GVHMR put the right foot 31 cm
away, A pushed it to 39 cm and B (root fixed) stopped 15 cm short -- while the draft kf120 pose already reaches every target.

When every contact of a video keyframe matches its matched draft keyframe (same body parts, targets within CONTACT_MATCH_CM, default
1 cm), the draft's optimized keyframe pose is re-expressed on the video body (NEUTRAL model + GVHMR betas + the video's hands, root
placed by the vertex mean) and REUSED as is, and the better of the two by the unified keyframe gate (passed first, then the smaller gate excess) is published. Ties keep the GVHMR pose. Switch: VIDEO_DRAFT_POSE_CANDIDATE=0.
Motion: fit_motion_keyframes applies whichever pose is selected as a keyframe correction (cosine fade over <= local_window frames), so
the transition stays continuous; the deviation from the GVHMR input is recorded (mean_vertex_dev_cm) for the motion check."""
import json, os
from pathlib import Path
import numpy as np


def mode():
    """'always' = candidate whenever the contacts match 100%; 'on_fail' = only when the GVHMR-optimized pose
    fails the keyframe gate (default); 'off'. Env VIDEO_DRAFT_POSE_CANDIDATE."""
    # default OFF -- video keyframes keep their own GVHMR-based A/B/C pose; VIDEO_DRAFT_POSE_CANDIDATE=on_fail|always only for explicit
    # experiments
    v = os.environ.get('VIDEO_DRAFT_POSE_CANDIDATE', 'off').lower()
    return 'off' if v in ('0', 'off', 'false') else 'always' if v in ('always', '1') else 'on_fail'




def wanted(gvhmr_metrics, gvhmr_label):
    """Should the draft pose be tried for this keyframe (before the contact match)?"""
    if mode() == 'off': return False
    if mode() == 'always' or gvhmr_label == 'input': return True
    return gate_key(gvhmr_metrics)[0]          # on_fail: only if the GVHMR pose failed the gate


def matched_keyframe(chain, vf):
    cfg = json.loads((Path(chain) / 'audit_config.json').read_text())
    rp = Path(chain) / 'replan_inputs.json'
    if rp.exists():   # contact re-plan route: keyframes come from the video contacts; the draft keyframe inside a contact-state
        # exact-match run of this video keyframe (video_keyframes.contact_match), the chosen run first; none -> no candidate
        m = (json.loads(rp.read_text())['draft_match'].get(str(int(vf))) or {})
        if not m.get('exact'): return None, cfg
        runs = [m['run']] + [r for r in m.get('all_runs', []) if r != m['run']]
        # a draft KEYFRAME: optimized pose saved AND its contact file in the contacts dir frame_NNNN only -- held-prop drafts also write
        # frame_NNNN__prop_<name>.npz (pool_shot_hall h1: int('cue') crashed)
        have = {int(q.stem[6:]) for q in (Path(cfg['hypothesis_dir']) / 'optimized_render_inputs').glob('frame_[0-9][0-9][0-9][0-9].npz')} & \
               {int(q.stem[6:]) for q in Path(cfg['contacts_dir']).glob('frame_[0-9][0-9][0-9][0-9].json')}
        # the FIRST keyframe of the run was taken -- run [91, 120] (the whole seated gesture phase, one contact state) gave kf 104 (hand
        # beside the ear) instead of the matched draft frame 120 (forward point). Now: inside the chosen run (then the others), the draft
        # keyframe NEAREST the matched draft frame.
        df = m.get('calibrated_draft_time', m.get('draft_frame'))
        for a_, b_ in runs:
            ks = [k for k in range(int(a_), int(b_) + 1) if k in have]
            if ks: return (min(ks, key=lambda k: (abs(k - float(df)), k)) if df is not None else ks[0]), cfg
        return None, cfg
    m = json.loads(Path(cfg['matching_file']).read_text())
    kf = next((int(k['keyframe']) for k in m['keyframes'] if int(k['video_frame']) == int(vf)), None)
    return kf, cfg


def contacts_match(video_contacts, draft_frame_doc, tol_cm=None):
    """100% match: the same body parts on both sides and every target within tol_cm."""
    tol = float(os.environ.get('CONTACT_MATCH_CM', 1.0) if tol_cm is None else tol_cm)
    part = lambda c: c.get('body_part') or c.get('feature')
    tgt = lambda c: np.asarray(c.get('target_position_world') or c.get('target_world'), float)
    d = {part(c): tgt(c) for c in draft_frame_doc.get('contacts', [])}
    v = {part(c): tgt(c) for c in video_contacts}
    rows = [dict(part=p, distance_cm=round(float(np.linalg.norm(v[p] - d[p]) * 100), 2)) for p in sorted(set(v) & set(d))]
    ok = bool(v) and set(v) == set(d) and all(r['distance_cm'] <= tol for r in rows)
    return ok, dict(tolerance_cm=tol, video_only=sorted(set(v) - set(d)), draft_only=sorted(set(d) - set(v)), pairs=rows)


def draft_pose_path(hyp_dir, kf):
    p = Path(hyp_dir) / f'optimized_render_inputs/frame_{kf:04d}.npz'
    if not p.is_file(): return None
    src = Path(str(np.load(p, allow_pickle=True)['source']))
    return src if src.is_file() else None


def build_input(aligned_input, draft_npz, model_path, gender, out):
    """Draft pose on the video body: draft global_orient (re-expressed in the video's T_cam2world) + body_pose; video betas, hands and
    face; transl so the vertex mean equals the draft's. verts_world is recomputed exactly as optimize_frame_pose reconstructs it."""
    import torch, smplx
    from scipy.spatial.transform import Rotation as Rot
    a = dict(np.load(aligned_input, allow_pickle=True)); d = np.load(draft_npz, allow_pickle=True)
    Tv = np.asarray(a.get('T_cam2world', np.eye(4)), float); Td = np.asarray(d['T_cam2world'] if 'T_cam2world' in d.files else np.eye(4), float)
    go = (Rot.from_matrix(Tv[:3, :3].T @ Td[:3, :3]) * Rot.from_rotvec(np.asarray(d['global_orient'], float)[0])).as_rotvec()[None]
    m = smplx.SMPLX(str(model_path), gender=gender, ext='npz', use_pca=False, flat_hand_mean=True, num_betas=10, num_expression_coeffs=10, use_face_contour=False).eval()
    t = lambda k, n: torch.as_tensor(a[k][:1] if k in a else np.zeros((1, n)), dtype=torch.float32)
    with torch.no_grad():
        vs = m(body_pose=torch.as_tensor(d['body_pose'][:1], dtype=torch.float32), betas=t('betas', 10), global_orient=torch.as_tensor(go, dtype=torch.float32),
               left_hand_pose=t('left_hand_pose', 45), right_hand_pose=t('right_hand_pose', 45), expression=t('expression', 10),
               jaw_pose=t('jaw_pose', 3), leye_pose=t('leye_pose', 3), reye_pose=t('reye_pose', 3)).vertices[0].numpy().astype(float)
    R, tw = Tv[:3, :3], Tv[:3, 3]; w0 = vs @ R.T + tw
    tr = ((d['verts_world'][0].mean(0) - w0.mean(0)) @ R)[None]
    a.update(body_pose=np.asarray(d['body_pose'][:1], np.float32), global_orient=go.astype(np.float32), transl=tr.astype(np.float32),
             verts_world=((vs + tr) @ R.T + tw)[None].astype(np.float32))
    np.savez(out, **a)
    return dict(draft_npz=str(draft_npz), mean_vertex_dev_from_draft_cm=round(float(np.linalg.norm(a['verts_world'][0] - d['verts_world'][0], axis=1).mean() * 100), 2),
                mean_vertex_dev_from_gvhmr_input_cm=round(float(np.linalg.norm(a['verts_world'][0] - np.load(aligned_input)['verts_world'][0], axis=1).mean() * 100), 2))


def gate_key(metrics):
    g = ((metrics or {}).get('unified') or {}).get('after', {}).get('gate') or {}
    return (not g.get('passed', False), float(g.get('excess_cm', 1e9)), int(g.get('n_failures', 99)))


def pick(gvhmr_metrics, draft_metrics):
    """'draft' only if strictly better by (gate failed, excess cm, failure count); ties keep the GVHMR pose."""
    return 'draft' if gate_key(draft_metrics) < gate_key(gvhmr_metrics) else 'gvhmr'
