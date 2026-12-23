"""VPoser naturalization of a SMPL-X pose with selected joints kept.

The original first latent VPoser fit (guided_motion/fit.py -> ExactLatentEngine: SparsePoseProblem, five body points pelvis /
left_palm / right_palm / left_sole / right_sole, weights 5/1/1/1/1, prior 0.001, orientation 0.0001, zero latent + pelvis-aligned
start, Adam 500 @ 0.03 then LBFGS 50, best state kept) is run on targets measured on the INPUT pose itself. By default its root
and all body rotations are retained. Only explicit --keep-root / --keep-joints restore input values after fitting; this creates
a composite, not a latent-manifold output. Pure fits save the solver output directly,
including its fixed hand/face/shape parameters. No input parameters are implicitly restored.
Typical use: an authored / FK-IK pose whose configuration is right for some joints (e.g. a straddle: hips, knees) but unnatural
elsewhere (twisted wrists, bowed head). Used by keyframe_repair/stages.naturalize.

  python -m hsi.vposer_fit_keep_joints IN.npz OUT.npz --keep-joints left_hip,right_hip,left_knee,right_knee \
      [--model .../SMPLX_MALE.npz --gender male] [--vposer $HSI_VPOSER] [--keep-root] [--device cpu]
IN.npz: SMPL-X params (global_orient, body_pose, transl; optional betas, hand/face poses), batch 1. OUT.npz: same keys + verts_world,
joints22, and the raw fit (fit_body_pose, fit_global_orient, fit_transl, fit_z). OUT.json: report (fit errors, errors after the swap,
per-joint change). Needs PYTHONPATH with the repo root, align3d (optimize_sparse_pose) and the VPoser-v2 checkout.
"""
import hsi_paths
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'hsi'))
from optimize_sparse_pose import SparsePoseProblem, optimize, load_body, load_prior
from hsi.ik_pose_math import PATCHES

BODY_JOINTS = ['left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot', 'neck',
               'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist']
GROUPS = {'@left_leg': ['left_hip', 'left_knee', 'left_ankle', 'left_foot'], '@right_leg': ['right_hip', 'right_knee', 'right_ankle', 'right_foot'],
          '@left_arm': ['left_collar', 'left_shoulder', 'left_elbow', 'left_wrist'], '@right_arm': ['right_collar', 'right_shoulder', 'right_elbow', 'right_wrist'],
          '@spine': ['spine1', 'spine2', 'spine3'], '@head': ['neck', 'head']}
WEIGHTS = dict(pelvis=5., left_palm=1., right_palm=1., left_sole=1., right_sole=1.)   # = latent_solver.FineProblem
FIT = dict(adam_iterations=500, adam_lr=.03, lbfgs_iterations=50, lbfgs_lr=1., lambda_target=1., lambda_prior=.001, lambda_orient=.0001)
OPTIONAL = ('betas', 'left_hand_pose', 'right_hand_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expression')
PARAMETERS = ('body_pose', 'global_orient', 'transl', *OPTIONAL)
OUTPUT_POLICY = 'direct_solver_output_v1'


def expand(joints, dropped=None):
    """Body joints of a keep list (groups expanded). an unknown name (e.g. the author's
    'pelvis' or a typo) is dropped with a warning (collected in `dropped` when given) instead of raising."""
    out = []
    for j in joints:
        for n in GROUPS.get(j, [j]):
            if n not in BODY_JOINTS:
                print(f'WARNING vposer_fit_keep_joints: unknown body joint {n!r} dropped from keep_joints (pelvis/root is --keep-root; known: {BODY_JOINTS + list(GROUPS)})', file=sys.stderr, flush=True)
                if dropped is not None: dropped.append(n)
                continue
            if n not in out: out.append(n)
    return out


def _forward(body, z):
    dev = body.shapedirs.device   # inputs on the body model's device (the cuda path crashed on cpu tensors)
    T = lambda k, d: torch.as_tensor(np.asarray(z.get(k, np.zeros((1, d)))), dtype=torch.float32, device=dev).reshape(1, -1)
    with torch.no_grad():
        o = body(global_orient=T('global_orient', 3), body_pose=T('body_pose', 63), transl=T('transl', 3), betas=T('betas', body.num_betas)[:, :body.num_betas],
                 left_hand_pose=T('left_hand_pose', 45), right_hand_pose=T('right_hand_pose', 45), jaw_pose=T('jaw_pose', 3), leye_pose=T('leye_pose', 3),
                 reye_pose=T('reye_pose', 3), expression=T('expression', body.num_expression_coeffs)[:, :body.num_expression_coeffs])
    return o.vertices[0].cpu().numpy(), o.joints[0].cpu().numpy()


def _input_digest(pose):
    """Identify the original source independently of the solver's output parameters."""
    digest = hashlib.sha256()
    for key in PARAMETERS:
        if key in pose:
            digest.update(key.encode()); digest.update(np.asarray(pose[key], dtype='<f4').reshape(-1).tobytes())
    return digest.hexdigest()


def _geometry(vertices, joints, body):
    return dict(verts_world=vertices[None].astype(np.float32), vertices=vertices[None].astype(np.float32),
                joints=joints[None].astype(np.float32), joints22=joints[:22].astype(np.float32), faces=body.faces.astype(np.int32))


def _record_fit(fitted, source):
    """Attach the unmodified solver state for later explicit composites."""
    return dict(fitted, **{'fit_'+k: np.asarray(fitted[k]).copy() for k in PARAMETERS},
                fit_z=np.asarray(fitted['z']).copy(), fit_input_sha256=np.array(_input_digest(source)),
                fit_output_policy=np.array(OUTPUT_POLICY))


def _compose(pose, fitted, keep, keep_root, body):
    """Replace only explicitly requested body rotations/root; retain every other fit parameter."""
    out = dict(fitted)
    bp = np.asarray(fitted['body_pose']).reshape(21, 3).copy(); ib = np.asarray(pose['body_pose']).reshape(21, 3)
    for joint in keep: bp[BODY_JOINTS.index(joint)] = ib[BODY_JOINTS.index(joint)]
    out.update(body_pose=bp.reshape(1, 63).astype(np.float32))
    if keep_root:
        for key in ('global_orient', 'transl'): out[key] = np.asarray(pose[key], np.float32).reshape(1, 3)
    vertices, joints = _forward(body, out)
    out.update(_geometry(vertices, joints, body))
    return out


def _arm_polish(out, ctx, keep, body):
    """arm polish (hsi/arm_polish.py) of the final
    output when the caller passes a context (arm_polish.context(hypothesis, draft frame, work)); kept arm joints stay. Only the output's
    body_pose / hand poses / geometry change; the raw fit_* record stays the solver's. Any failure keeps the unpolished output."""
    import os, traceback
    if not ctx or os.environ.get('ARM_POLISH', '1') == '0': return out, dict(status='not_requested' if not ctx else 'disabled')
    try:
        from hsi.arm_polish import polish_params
        params, rec = polish_params(out, ctx, keep)
        if params is None: return out, rec
        out = dict(out, **{k: np.asarray(v, np.float32).reshape(1, -1) for k, v in params.items()})
        vertices, joints = _forward(body, out); out.update(_geometry(vertices, joints, body), arm_polished=np.array(True), arm_protect=np.array(rec['protect_joints']))
        return out, dict(rec, report=None, styles=rec.get('styles_final'))
    except Exception as e:
        return out, dict(status='failed_kept_unpolished', error=f'{type(e).__name__}: {e}'[-1500:], traceback=traceback.format_exc()[-3000:])


def _auto_device():
    """measured exception -- this batch-1 fit (Adam 500 + LBFGS 50 on ONE pose) is launch-bound:
    cuda 33 s vs cpu 25 s, and the cuda result differs by up to 1.9 deg. CPU stays the default; device='cuda'
    works since the same day (the cuda path used to crash on cpu input tensors). Env VPOSER_FIT_DEVICE overrides."""
    import os
    return os.environ.get('VPOSER_FIT_DEVICE', 'cpu')


def reuse_fitted_pose(pose, fitted, keep_joints, model, gender='male', keep_root=False, device=None, arm_polish=None):
    """Reuse a saved raw five-target fit; no prior loading or latent optimization."""
    device = device or _auto_device()
    if str(np.asarray(fitted.get('fit_output_policy', '')).item()) != OUTPUT_POLICY:
        raise ValueError('Saved fit predates direct solver output; rerun vposer_fit with the current tool')
    if str(np.asarray(fitted['fit_input_sha256']).item()) != _input_digest(pose):
        raise ValueError('Reused fit and source differ; use the original fit source')
    raw = {k: np.asarray(fitted['fit_'+k]).copy() for k in PARAMETERS}
    for key in PARAMETERS:
        for value in ([pose[key]] if key in pose else []) + [raw[key]]:
            if not np.isfinite(np.asarray(value, dtype=float)).all(): raise ValueError('Nonfinite fit/input parameters')
    raw['z'] = np.asarray(fitted['fit_z']).copy()
    raw = _record_fit(raw, pose)
    keep = [j for j in expand(keep_joints) if j not in ('left_wrist', 'right_wrist')]
    body, model_path = load_body(Path(model), gender, Path(model).suffix.lstrip('.') or 'npz', device)
    if keep or keep_root: out = _compose(pose, raw, keep, keep_root, body)
    else:
        vertices, joints = _forward(body, raw)
        out = dict(raw, **_geometry(vertices, joints, body))
    out, polish = _arm_polish(out, arm_polish, keep, body)
    report = dict(tool='vposer_fit', fit_reused=True, arm_polish=polish, latent_optimizer_calls=0, model=model_path, gender=gender,
        keep_joints=keep, keep_root=keep_root, output_kind='composite' if keep or keep_root else 'latent_fit',
        root_source='input' if keep_root else 'five_target_fit',
        output_policy=OUTPUT_POLICY, fixed_parameter_sources={k:'solver' for k in OPTIONAL},
        joint_sources={j: 'input' if j in keep else 'five_target_fit' for j in BODY_JOINTS})
    return out, report


FACING_MAX_DEG = 60.


def _facing_deg(Ja, Jb):
    """angle (deg) between the body-facing vectors (left - right hip) x (neck - pelvis) of two SMPL-X joint sets"""
    f = lambda J: (lambda v: v / max(np.linalg.norm(v), 1e-9))(np.cross(J[1] - J[2], J[12] - J[0]))
    return float(np.degrees(np.arccos(np.clip(np.dot(f(Ja), f(Jb)), -1., 1.))))


def vposer_fit_keep_joints(pose, keep_joints, model, gender='male', vposer=hsi_paths.VPOSER, keep_root=False, device=None, log_every=200, arm_polish=None):
    """pose: dict of SMPL-X params (batch 1). Returns (output dict, report dict). arm_polish: arm_polish.context(...) or None (no polish)."""
    device = device or _auto_device()
    torch.set_num_threads(1); torch.manual_seed(0)
    dropped = []; keep = expand(keep_joints, dropped)
    body, model_path = load_body(Path(model), gender, Path(model).suffix.lstrip('.') or 'npz', device)
    prior, prior_info = load_prior(Path(vposer), device)
    V, J = _forward(body, pose)
    groups = {k: v for k, v in PATCHES.items() if k in WEIGHTS}
    targets = dict(pelvis=J[0].tolist(), **{n: V[ids].mean(0).tolist() for n, ids in groups.items()})
    # the root starts at the input pose's root (VPOSER_ROOT_INIT=zero = old zero start)
    import os
    root_init = os.environ.get('VPOSER_ROOT_INIT', 'both')
    Problem = SparsePoseProblem
    sig = __import__('inspect').signature(Problem.__init__).parameters   # **kwargs (a test double) accepts the root start too
    if root_init != 'zero' and 'init_global_orient' not in sig and not any(q.kind == q.VAR_KEYWORD for q in sig.values()):
        # a chain's source_snapshot (first on PYTHONPATH) predates the root start: use the live class, same objective otherwise
        import importlib.util
        spec = importlib.util.spec_from_file_location('optimize_sparse_pose_live', hsi_paths.hsi('optimize_sparse_pose.py'))
        live = importlib.util.module_from_spec(spec); spec.loader.exec_module(live); Problem = live.SparsePoseProblem
    # default 'both' = fit from the zero root AND from the input root, keep the fit whose whole body (mean vertex distance) is closer to the
    # input pose; 'input' / 'zero' force one start
    starts = {'zero': [None], 'input': [pose['global_orient']]}.get(root_init, [None, pose['global_orient']])
    Vin = torch.as_tensor(np.asarray(V), dtype=torch.float32)
    tried = []
    for root in starts:
        cand = Problem(body, prior, targets, groups, WEIGHTS, FIT['lambda_target'], FIT['lambda_prior'], FIT['lambda_orient'],
                       **({'init_global_orient': root} if root is not None else {}))
        cand_run = optimize(cand, FIT['adam_iterations'], FIT['adam_lr'], FIT['lbfgs_iterations'], FIT['lbfgs_lr'], log_every)
        with torch.no_grad():
            res = cand()
            dist = float((res[4].vertices[0].detach().cpu() - Vin).norm(dim=1).mean())
            fdeg = _facing_deg(res[4].joints[0].detach().cpu().numpy(), np.asarray(J))
        tried.append(dict(start='input_root' if root is not None else 'zero_root', problem=cand, run=cand_run, res=res, dist=dist, facing_deg=fdeg))
    # drop starts facing > FACING_MAX_DEG from the input first
    ok = [c for c in tried if c['facing_deg'] <= FACING_MAX_DEG] or tried
    best = min(ok, key=lambda c: c['dist']); problem, run = best['problem'], best['run']
    root_choice = dict(chosen=best['start'], facing_max_deg=FACING_MAX_DEG, tried={c['start']: dict(mean_vertex_distance_to_input_m=round(c['dist'], 4), facing_deg_to_input=round(c['facing_deg'], 1), best_loss=float(c['run']['best_loss'])) for c in tried})
    _, _, err, _, fit_output, fit_pose = best['res']
    fit_bp = fit_pose.detach().cpu().numpy().reshape(21, 3)
    fitted=dict(body_pose=fit_bp.reshape(1, 63), global_orient=problem.global_orient.detach().cpu().numpy(),
                transl=problem.transl.detach().cpu().numpy(), z=problem.z.detach().cpu().numpy(),
                **{k:v.detach().cpu().numpy() for k,v in problem.fixed.items()},
                **_geometry(fit_output.vertices[0].detach().cpu().numpy(), fit_output.joints[0].detach().cpu().numpy(), body))
    fitted = _record_fit(fitted, pose)
    out = _compose(pose, fitted, keep, keep_root, body) if keep or keep_root else fitted
    out, polish = _arm_polish(out, arm_polish, keep, body)
    bp = out['body_pose'].reshape(21, 3); ib = np.asarray(pose['body_pose'], float).reshape(21, 3)
    V2, J2 = out['verts_world'][0], out['joints22']
    from scipy.spatial.transform import Rotation as R
    change = np.degrees((R.from_rotvec(bp) * R.from_rotvec(ib).inv()).magnitude())
    after = {n: round(float(np.linalg.norm((J2[0] if n == 'pelvis' else V2[groups[n]].mean(0)) - np.asarray(t))) * 100, 2) for n, t in targets.items()}
    report = dict(tool='hsi/vposer_fit_keep_joints.py', model=model_path, gender=gender, vposer=prior_info, keep_root=keep_root, keep_joints=keep,
                  output_kind='composite' if keep or keep_root else 'latent_fit',
                  root_source='input' if keep_root else 'five_target_fit',
                  output_policy=OUTPUT_POLICY, fixed_parameter_sources={k:'solver' for k in OPTIONAL},
                  joint_sources={j: 'input' if j in keep else 'five_target_fit' for j in BODY_JOINTS},
                  keep_joints_dropped_unknown=dropped, arm_polish=polish,
                  fit_settings=dict(FIT, weights=WEIGHTS, start='zero latent, pelvis aligned, ' + best['start'].replace('_', ' ')), root_start=root_choice,
                  fit_error_cm={n: round(float(np.sqrt(float(e))) * 100, 2) for n, e in err.items()}, target_error_after_swap_cm=after,
                  joint_change_from_input_deg={n: round(float(c), 1) for n, c in zip(BODY_JOINTS, change)}, best=run['best_at'], best_loss=run['best_loss'])
    return out, report


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0]); p.add_argument('input'); p.add_argument('output')
    p.add_argument('--keep-joints', default='', help='comma list of body joints and/or groups (@left_leg, @right_leg, @left_arm, @right_arm, @spine, @head)')
    p.add_argument('--model', default=str(Path(hsi_paths.smplx('male')))); p.add_argument('--gender', default='male')
    p.add_argument('--vposer', default=hsi_paths.VPOSER)
    root = p.add_mutually_exclusive_group()
    root.add_argument('--keep-root', action='store_true', help='Restore input global orientation and translation after the fit')
    root.add_argument('--no-keep-root', action='store_false', dest='keep_root', help='Use fitted root (default; legacy flag accepted)')
    p.set_defaults(keep_root=False); p.add_argument('--device', default=None)
    p.add_argument('--arm-polish-hypothesis', default=None, help='draft hypothesis dir: arm polish of free arms (with --arm-polish-frame)')
    p.add_argument('--arm-polish-frame', type=int, default=None, help='draft keyframe (1-based) of --arm-polish-hypothesis')
    a = p.parse_args()
    pose = {k: v for k, v in np.load(a.input, allow_pickle=True).items()}
    ctx = None
    if a.arm_polish_hypothesis and a.arm_polish_frame:
        from hsi.arm_polish import context
        ctx = context(a.arm_polish_hypothesis, a.arm_polish_frame, Path(a.output).with_name(Path(a.output).stem + '_arm_polish'))
    out, rep = vposer_fit_keep_joints(pose, [j for j in a.keep_joints.split(',') if j], a.model, a.gender, a.vposer, a.keep_root, a.device, arm_polish=ctx)
    np.savez_compressed(a.output, **out); Path(a.output).with_suffix('.json').write_text(json.dumps(rep, indent=1))
    print('fit error (cm)', rep['fit_error_cm'], '| after swap', rep['target_error_after_swap_cm'], '| kept', rep['keep_joints'])


if __name__ == '__main__':
    main()
