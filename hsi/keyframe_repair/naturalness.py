"""Naturalness VLM look.
The unified metric (align3d/pose_metric.py draft_drift / projection_drift, thresholds abc_config.json metric.naturalness) only REPORTS the two
drifts; when one exceeds its threshold, check renders one evidence sheet per pose -- the draft keyframe, its first VPoser fit and the
optimized pose (keyframe_repair/render.py: same case camera + orbit views, scene visible) -- and asks the workflow VLM (agents.natural_check,
WORKFLOW_AGENT) which pose matches the planned phase and is anatomically plausible: keep_vposer / revert_to_draft_joints (joints) / needs_redraft.
At most metric.naturalness.vlm_calls_per_keyframe (1) call per keyframe and output dir (the recorded verdict is reused); every call is logged
to <out>/vlm_calls.jsonl. Only with the unified switch (ABC_UNIFIED_METRIC=1); env ABC_NATURALNESS_VLM=0 disables the call (drift still reported).
Used by: param_search (ranking via pose_metric.natural_rejected, extra 'revert_draft_joints' variant, needs_redraft status), run.py
(--param-search), gate_all (needs_redraft / revert -> marked for repair).
"""
from pathlib import Path
import numpy as np
from .common import read


def _fit_path(case):
    inputs = read(case.stage / 'inputs.json')
    row = next(s for s in inputs['sources'] if int(s['frame']) == int(case.draft_frame))
    # The selected source may be a composite or legacy draft fallback.
    path = Path(row.get('first_fit_source') or row.get('first_fit') or
                Path(case.hypothesis) / 'vposer_fit' / f'fit_{int(case.draft_frame):04d}' / 'output_pose.npz')
    if not path.exists(): raise FileNotFoundError(f'True five-target fit is missing: {path}')
    return path


def draft_pose(case):
    """(vertices [10475,3], joints [22,3]) of the draft keyframe (planned_motion.npz, draft frames 1-based)."""
    if case.draft_frame is None: raise ValueError('no draft frame')
    d = np.load(case.scene_dir / 'planned_motion.npz'); i = int(case.draft_frame) - 1
    return d['vertices_world'][i], d['world_joints'][i, :22]


def fit_pose(case):
    """(vertices, joints [22,3]) of the draft keyframe's first VPoser fit (stage inputs.json source); draft cases only."""
    if type(case).__name__ != 'Case': raise ValueError('VPoser fit of the draft only exists for draft keyframes')
    z = np.load(_fit_path(case), allow_pickle=True); return z['vertices'].reshape(-1, 3), z['joints'].reshape(-1, 3)[:22]






def draft_body_pose(case):
    """[21,3] axis-angle: planned_motion local_rotations[1:22] ARE SMPL-X body_pose (as guided_motion/fit.py initial_pose; FK error 0.00 cm)."""
    from scipy.spatial.transform import Rotation as R
    d = np.load(case.scene_dir / 'planned_motion.npz'); return R.from_matrix(d['local_rotations'][int(case.draft_frame) - 1, 1:22]).as_rotvec()


def apply(res, verdict, case, pose_npz):
    """Mark res (a Diagnoser result of pose_npz) natural_rejected under the verdict (pose_metric.natural_rejected); returns the flag."""
    import pose_metric
    if not verdict or 'unified' not in res: return False
    try: dbp = draft_body_pose(case)
    except (FileNotFoundError, ValueError, KeyError, TypeError): dbp = None
    rej = pose_metric.natural_rejected(verdict, dbp, np.load(pose_npz, allow_pickle=True)['body_pose'])
    res['unified']['gate']['natural_rejected'] = rej
    if rej: res['unified']['gate']['naturalness_note'] = f"rejected by the naturalness VLM verdict {verdict['verdict']} {verdict.get('joints', [])}"
    return rej


TRUNK = {'left_hip', 'right_hip', 'spine1', 'spine2', 'spine3'}


def revert_input(case, inp, joints, out_npz, model):
    """Input npz with the named joints' local rotations replaced by the draft keyframe's (planned_motion local_rotations = SMPL-X body_pose),
    vertices recomputed; for the 'revert_draft_joints' variant (B then freezes those joints). When hips / spine are reverted the draft's root
    (global orientation, pelvis position) is restored as well. Returns (path, residual local angle vs draft deg)."""
    import pose_metric
    from scipy.spatial.transform import Rotation as R
    from .common import realize
    dbp = draft_body_pose(case); z = dict(np.load(inp, allow_pickle=True)); shape = np.asarray(z['body_pose']).shape
    bp = np.asarray(z['body_pose'], np.float64).reshape(21, 3).copy()
    preserve_fit_wrists = type(case).__name__ == 'Case'
    for j in joints:
        if not preserve_fit_wrists or j not in {'left_wrist', 'right_wrist'}:
            k = pose_metric.BODY22.index(j); bp[k - 1] = dbp[k - 1]
    if preserve_fit_wrists:
        fit = np.load(_fit_path(case), allow_pickle=True)['body_pose'].reshape(21, 3)
        for j in ['left_wrist', 'right_wrist']: bp[pose_metric.BODY22.index(j)-1] = fit[pose_metric.BODY22.index(j)-1]
    z['body_pose'] = bp.reshape(shape).astype(np.asarray(z['body_pose']).dtype)
    if set(joints) & TRUNK:
        # trunk / hips reverted: the draft's root too
        d = np.load(case.scene_dir / 'planned_motion.npz'); i = int(case.draft_frame) - 1
        go = np.asarray(z['global_orient']); z['global_orient'] = R.from_matrix(d['global_rotations'][i]).as_rotvec().reshape(go.shape).astype(go.dtype)
        tr = np.asarray(z['transl']); z['transl'] = np.zeros_like(tr); _, J0 = realize(model, z)
        z['transl'] = (d['world_joints'][i, 0] - J0[0]).reshape(tr.shape).astype(tr.dtype)
    V, J = realize(model, z); z['verts_world'] = V[None].astype(np.float32); np.savez_compressed(out_npz, **z)
    zb = np.asarray(z['body_pose']).reshape(21, 3)
    return out_npz, {j: round(float(np.degrees((R.from_rotvec(dbp[pose_metric.BODY22.index(j) - 1]) * R.from_rotvec(zb[pose_metric.BODY22.index(j) - 1]).inv()).magnitude())), 2) for j in joints}
