#!/usr/bin/env python3
"""Fit ONE SMPL-X pose from sparse world-space points using a frozen VPoser.

Requires numpy, torch, smplx, human_body_prior and a trained VPoser checkpoint.
Use VPoser v2's human_body_prior release for v2 checkpoints. The legacy
load_vposer API is also supported when using a v1 installation/checkpoint.
Coordinates are in metres. No axis conversion, scene, collision loss, hand
refinement, or optimization of shape/face parameters is performed.

Example:
  python optimize_sparse_pose.py --json targets.json \
      --smplx-model-dir /path/to/models --vposer-ckpt /path/to/V02_05 \
      --gender neutral --output-dir outputs/example

The original first-run multi-frame export is supported with --frame 1.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
import warnings

import numpy as np
import torch

# Zero-based vertex IDs on standard SMPL-X topology (10475 vertices).
# These are the actual measurement patches used by this project's original
# first-run bunk JSON, from climb_bunk/first_run_positions/measurement_patches.json.
# They are central palmar and plantar FOREFOOT skin patches, not universal
# anatomical landmarks or whole-foot centroids. Edit to match your targets,
# or provide --vertex-indices-json. No refined body pose is loaded here.
LEFT_PALM_VERTS = [4598, 4665, 4666, 4691, 4794, 4851, 4852, 4853, 4879, 5394]
RIGHT_PALM_VERTS = [7334, 7355, 7402, 7427, 7530, 7587, 7588, 7589, 7615, 8128]
LEFT_SOLE_VERTS = [5791, 5794, 5806, 5813, 5850, 5851, 5906, 5907, 5908, 5909, 5912, 5913]
RIGHT_SOLE_VERTS = [8485, 8488, 8500, 8510, 8511, 8544, 8545, 8600, 8601, 8602, 8603, 8606, 8607, 8608, 8609]
POINT_NAMES = ('pelvis', 'left_palm', 'right_palm', 'left_sole', 'right_sole')


def read_targets(path, frame=None):
    """Read a simple point dictionary or one frame of the first-run export."""
    obj = json.loads(Path(path).read_text())
    if not isinstance(obj, dict):
        raise ValueError('Target JSON must be an object.')
    if 'frames' in obj:
        if frame is None:
            raise ValueError('Multi-frame input: select exactly one pose with --frame N.')
        matches = [r for r in obj['frames'] if r['frame'] == frame]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one frame {frame}; found {len(matches)}.')
        record = matches[0]
        obj = {p['part']: p['world'] for p in record.get('points', [])}
        if 'pelvis' in record:
            obj['pelvis'] = record['pelvis']['position_world_m']
    elif frame is not None:
        raise ValueError('--frame is only valid for a multi-frame export.')
    result = {}
    for name in POINT_NAMES:
        if name not in obj:
            continue
        raw = obj[name]
        if (not isinstance(raw, list) or len(raw) != 3 or
                any(isinstance(x, bool) or not isinstance(x, (float, int)) for x in raw)):
            raise ValueError(f'{name} must contain three numeric coordinates.')
        point = np.asarray(raw, dtype=np.float32)
        if not np.isfinite(point).all():
            raise ValueError(f'{name} contains nonfinite coordinates.')
        result[name] = point
    if not result:
        raise ValueError(f'No targets supplied. Expected a subset of {POINT_NAMES}.')
    return result


def read_vertex_groups(path=None):
    groups = dict(left_palm=LEFT_PALM_VERTS, right_palm=RIGHT_PALM_VERTS,
                  left_sole=LEFT_SOLE_VERTS, right_sole=RIGHT_SOLE_VERTS)
    if path:
        obj = json.loads(Path(path).read_text())
        obj = obj.get('patches', obj)
        for name in groups:
            if name in obj:
                value = obj[name]
                groups[name] = value['vertex_ids'] if isinstance(value, dict) else value
    return groups


def load_body(model_path, gender, ext, device):
    import smplx
    path = Path(model_path).expanduser()
    if path.is_dir():
        candidates = [path / f'SMPLX_{gender.upper()}.{ext}',
                      path / 'smplx' / f'SMPLX_{gender.upper()}.{ext}']
        path = next((p for p in candidates if p.is_file()), candidates[0])
    if not path.is_file():
        raise FileNotFoundError(f'SMPL-X model not found: {path}')
    body = smplx.SMPLX(str(path), gender=gender, ext=ext, batch_size=1,
                      num_betas=10, num_expression_coeffs=10,
                      use_pca=False, flat_hand_mean=True, use_face_contour=False)
    body = body.to(device=device, dtype=torch.float32).eval()
    body.requires_grad_(False)
    return body, str(path.resolve())


def load_prior(path, device):
    """Use the installed official loader; never fall back to untrained weights."""
    from human_body_prior.tools import model_loader
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError('--vposer-ckpt must be the VPoser experiment DIRECTORY, including its config and snapshots/.')
    if list((path / 'snapshots').glob('*.ckpt')):
        if not hasattr(model_loader, 'load_model'):
            raise ImportError('This human_body_prior installation is v1. VPoser v2 requires the current GitHub package with load_model and models.vposer_model.')
        from human_body_prior.models.vposer_model import VPoser
        # Resolve the same config/checkpoint as load_model, then load strictly.
        # Explicit weights_only=False also supports trusted Lightning checkpoints
        # on PyTorch >=2.6, whose default differs from the upstream loader.
        config, chosen = model_loader.exprdir2model(str(path))
        prior = VPoser(config)
        checkpoint = torch.load(chosen, map_location='cpu', weights_only=False)
        state = checkpoint['state_dict']
        state = {k.removeprefix('vp_model.'): v for k, v in state.items()}
        missing = set(prior.state_dict()) - set(state)
        if missing:
            raise ValueError(f'Incomplete VPoser weights: missing {sorted(missing)}')
        prior.load_state_dict({k: state[k] for k in prior.state_dict()}, strict=True)
        version = 'v2'
    else:
        if not hasattr(model_loader, 'load_vposer'):
            raise ImportError('VPoser v1 requires the legacy human_body_prior load_vposer API; use a v2 checkpoint with this installation.')
        prior, _ = model_loader.load_vposer(str(path), vp_model='snapshot')
        _, chosen = model_loader.expid2model(str(path))
        version = 'v1'
    prior = prior.to(device=device, dtype=torch.float32).eval()
    prior.requires_grad_(False)
    print(f'Loaded VPoser {version}: {chosen}', flush=True)
    return prior, {'version': version, 'checkpoint': str(chosen)}


def matrix_to_axis_angle(matrix):
    """Differentiable conversion, including identity and rotations near pi.

    Used for old v1 checkpoints whose bundled torchgeometry axis-angle
    converter performs boolean subtraction, unsupported in modern PyTorch.
    """
    a,b,c = matrix[...,0,0],matrix[...,1,1],matrix[...,2,2]
    magnitudes = torch.sqrt(torch.stack([1+a+b+c,1+a-b-c,1-a+b-c,1-a-b+c],dim=-1).clamp_min(1e-8))
    xy=matrix[...,0,1]+matrix[...,1,0]
    xz=matrix[...,0,2]+matrix[...,2,0]
    yz=matrix[...,1,2]+matrix[...,2,1]
    wx=matrix[...,2,1]-matrix[...,1,2]
    wy=matrix[...,0,2]-matrix[...,2,0]
    wz=matrix[...,1,0]-matrix[...,0,1]
    candidates=torch.stack([torch.stack([1+a+b+c,wx,wy,wz],-1),
                            torch.stack([wx,1+a-b-c,xy,xz],-1),
                            torch.stack([wy,xy,1-a+b-c,yz],-1),
                            torch.stack([wz,xz,yz,1-a-b+c],-1)],-2)
    candidates=candidates/(2*magnitudes[...,None].clamp_min(.1))
    choice=magnitudes.argmax(-1)[...,None,None].expand(*magnitudes.shape[:-1],1,4)
    quaternion=candidates.gather(-2,choice).squeeze(-2)
    quaternion=torch.nn.functional.normalize(quaternion,dim=-1)
    quaternion=torch.where(quaternion[...,:1]<0,-quaternion,quaternion)
    angle=2*torch.atan2(torch.linalg.vector_norm(quaternion[...,1:],dim=-1,keepdim=True),quaternion[...,:1])
    return quaternion[...,1:]*(2/torch.sinc(angle/(2*math.pi)))


def decode_pose(prior, z):
    # v1 returns an axis-angle tensor; v2 returns a dict with pose_body.
    if 'output_type' in inspect.signature(prior.decode).parameters:
        matrices = prior.decode(z, output_type='matrot').reshape(z.shape[0],21,3,3)
        decoded = matrix_to_axis_angle(matrices)
    else:
        decoded = prior.decode(z)
    if isinstance(decoded, dict):
        decoded = decoded['pose_body']
    pose = decoded.reshape(z.shape[0], -1)
    if pose.shape[1] != 63:
        raise ValueError(f'VPoser must decode 21 body joints (63 axis angles), got {tuple(pose.shape)}.')
    return pose


class SparsePoseProblem(torch.nn.Module):
    def __init__(self, body, prior, targets, groups, weights, lambda_target=1.,
                 lambda_prior=.001, lambda_orient=.0001, init_global_orient=None):
        super().__init__()
        self.body, self.prior = body, prior
        body.requires_grad_(False)
        prior.requires_grad_(False)
        device = body.v_template.device
        self.names = [n for n in POINT_NAMES if n in targets]
        self.targets = {n: torch.as_tensor(targets[n], dtype=torch.float32, device=device) for n in self.names}
        self.weights = weights
        self.lambdas = (lambda_target, lambda_prior, lambda_orient)
        self.groups = {}
        for name in self.names:
            if name == 'pelvis':
                continue
            ids = groups[name]
            if (not isinstance(ids, list) or not ids or
                    any(isinstance(i, bool) or not isinstance(i, int) for i in ids) or
                    len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= len(body.v_template)):
                raise ValueError(f'{name}: supply a nonempty list of unique valid SMPL-X vertex indices.')
            self.groups[name] = torch.tensor(ids, dtype=torch.long, device=device)
        self.z = torch.nn.Parameter(torch.zeros(1, int(prior.latentD), device=device))
        self.transl = torch.nn.Parameter(torch.zeros(1, 3, device=device))
        self.global_orient = torch.nn.Parameter(torch.zeros(1, 3, device=device))
        # optional root start = the source pose's root; the orientation term then regularizes toward that start instead of toward zero. None
        # = the original zero start.
        self.orient_ref = torch.zeros(1, 3, device=device)
        if init_global_orient is not None:
            with torch.no_grad():
                self.orient_ref = torch.as_tensor(np.asarray(init_global_orient, np.float32).reshape(1, 3), device=device)
                self.global_orient.copy_(self.orient_ref)
        # flat_hand_mean=True ensures zero hand input really is neutral/flat.
        self.fixed = {n: torch.zeros(1, size, device=device) for n, size in
                      [('betas', body.num_betas), ('expression', body.num_expression_coeffs),
                       ('jaw_pose', 3), ('leye_pose', 3), ('reye_pose', 3),
                       ('left_hand_pose', 45), ('right_hand_pose', 45)]}
        if 'pelvis' in self.targets:
            with torch.no_grad():
                output, _ = self.body_forward()
                self.transl.copy_((self.targets['pelvis']-output.joints[0, 0])[None])

    def variables(self):
        return [self.z, self.transl, self.global_orient]

    def body_forward(self):
        pose = decode_pose(self.prior, self.z)
        output = self.body(body_pose=pose, global_orient=self.global_orient,
                           transl=self.transl, return_verts=True, **self.fixed)
        return output, pose

    def forward(self):
        output, pose = self.body_forward()
        points = {'pelvis': output.joints[0, 0]}
        for name, ids in self.groups.items():
            points[name] = output.vertices[0, ids].mean(dim=0)
        errors = {n: (points[n]-self.targets[n]).square().sum() for n in self.names}
        target_loss = sum(self.weights[n]*errors[n] for n in self.names)
        prior_loss = self.z.square().sum()
        orient_loss = (self.global_orient-self.orient_ref).square().sum()
        total = (self.lambdas[0]*target_loss + self.lambdas[1]*prior_loss
                 + self.lambdas[2]*orient_loss)
        return total, {'target': target_loss, 'prior': prior_loss, 'orient': orient_loss}, errors, points, output, pose


def optimize(problem, iterations, lr, lbfgs_iterations, lbfgs_lr, log_every):
    variables = problem.variables()
    best_loss, best_state, best_at = math.inf, None, None
    history = []

    def evaluate(stage, iteration, verbose=False):
        nonlocal best_loss, best_state, best_at
        result = problem()
        loss, terms = result[:2]
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite objective in {stage} at {iteration}.')
        value = float(loss.detach())
        row = dict(stage=stage, iteration=iteration, total=value,
                   **{k: float(v.detach()) for k, v in terms.items()})
        history.append(row)
        if value < best_loss:
            best_loss = value
            best_state = [v.detach().clone() for v in variables]
            best_at = dict(stage=stage, iteration=iteration)
        if verbose:
            print(f'{stage:6s} {iteration:4d} total={value:.7f} target={row["target"]:.7f} '
                  f'prior={row["prior"]:.5f} orient={row["orient"]:.5f} best={best_loss:.7f}', flush=True)
        return loss

    def restore():
        with torch.no_grad():
            for v, saved in zip(variables, best_state):
                v.copy_(saved)

    def backward(loss):
        loss.backward()
        if any(v.grad is None or not torch.isfinite(v.grad).all() for v in variables):
            raise FloatingPointError('Missing or nonfinite gradient for a fitted variable.')

    # Include the initial state and every evaluated update/line-search candidate.
    evaluate('init', 0, True)
    adam = torch.optim.Adam(variables, lr=lr)
    try:
        for step in range(1, iterations+1):
            adam.zero_grad(set_to_none=True)
            backward(evaluate('adam', step, step % log_every == 0))
            adam.step()
        evaluate('adam', iterations+1, True)  # include the FINAL Adam update
    except FloatingPointError as exc:
        warnings.warn(f'{exc} Restoring best finite solution.')
    restore()
    if lbfgs_iterations:
        lbfgs = torch.optim.LBFGS(variables, lr=lbfgs_lr, max_iter=lbfgs_iterations,
                                 history_size=50, line_search_fn='strong_wolfe',
                                 tolerance_grad=1e-7, tolerance_change=1e-10)
        calls = 0
        def closure():
            nonlocal calls
            calls += 1
            lbfgs.zero_grad(set_to_none=True)
            loss = evaluate('lbfgs', calls, calls % log_every == 0)
            backward(loss)
            return loss
        try:
            lbfgs.step(closure)
            evaluate('lbfgs', calls+1, True)
        except FloatingPointError as exc:
            warnings.warn(f'{exc} Restoring best finite solution.')
        restore()
    return {'best_loss': best_loss, 'best_at': best_at, 'history': history}


def save_result(problem, output_dir, run, metadata):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        total, terms, errors, points, body, pose = problem()
    as_np = lambda x: x.detach().cpu().numpy()
    vertices = as_np(body.vertices)[0]
    faces = np.asarray(problem.body.faces, dtype=np.int64)
    arrays = {name: as_np(value) for name, value in problem.fixed.items()}
    arrays.update(z=as_np(problem.z), body_pose=as_np(pose), transl=as_np(problem.transl),
                  global_orient=as_np(problem.global_orient), vertices=vertices, faces=faces,
                  joints=as_np(body.joints), target_names=np.array(problem.names),
                  target_positions=np.stack([as_np(problem.targets[n]) for n in problem.names]),
                  predicted_positions=np.stack([as_np(points[n]) for n in problem.names]),
                  gender=np.array(metadata['gender']))
    np.savez_compressed(out/'output_pose.npz', **arrays)
    with (out/'output_pose.obj').open('w') as handle:
        handle.write('# SMPL-X world-space mesh, metres; original topology\n')
        for vertex in vertices:
            handle.write('v %.9f %.9f %.9f\n' % tuple(vertex))
        for face in faces+1:
            handle.write('f %d %d %d\n' % tuple(face))
    report = dict(metadata, **run, final_loss=float(total),
                  loss_terms={k: float(v) for k, v in terms.items()},
                  errors_m={n: math.sqrt(float(v)) for n, v in errors.items()},
                  targets={n: as_np(problem.targets[n]).tolist() for n in problem.names},
                  predicted={n: as_np(points[n]).tolist() for n in problem.names},
                  vertex_indices={n: as_np(v).tolist() for n, v in problem.groups.items()},
                  rotation_convention='global_orient and body_pose are axis-angle radians in native SMPL-X; output mesh is in target world coordinates.',
                  translation_convention='SMPL-X transl parameter, not the pelvis joint position; joints[0,0] is the pelvis.',
                  objective='lambda_target * sum_i(weight_i * squared_distance_i) + lambda_prior * sum(z**2) + lambda_orient * sum(global_orient**2)',
                  limitations='Sparse points do not determine a unique pose. VPoser is a learned prior, not a guarantee of naturalness or scene clearance. Hands are neutral; no collisions are included.')
    (out/'fit_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Errors (mm): '+', '.join(f'{n}={1000*v:.2f}' for n,v in report['errors_m'].items()), flush=True)
    print(f'Saved {out / "output_pose.npz"} and {out / "output_pose.obj"}', flush=True)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--json', type=Path, required=True)
    parser.add_argument('--frame', type=int, help='Frame number for a multi-frame first-run export.')
    parser.add_argument('--smplx-model-dir', type=Path, required=True)
    parser.add_argument('--vposer-ckpt', type=Path, required=True, help='Experiment directory containing config and snapshots/.')
    parser.add_argument('--gender', choices=['neutral','male','female'], default='neutral')
    parser.add_argument('--model-ext', choices=['npz','pkl'], default='npz')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--vertex-indices-json', type=Path)
    parser.add_argument('--iterations', type=int, default=500, help='Adam steps.')
    parser.add_argument('--lr', type=float, default=.03)
    parser.add_argument('--lbfgs-iterations', type=int, default=50, help='0 disables LBFGS.')
    parser.add_argument('--lbfgs-lr', type=float, default=1.)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--lambda-target', type=float, default=1.)
    parser.add_argument('--lambda-prior', type=float, default=.001)
    parser.add_argument('--lambda-orient', type=float, default=.0001)
    parser.add_argument('--pelvis-weight', type=float, default=5.)
    parser.add_argument('--palm-weight', type=float, default=1.)
    parser.add_argument('--sole-weight', type=float, default=1.)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0, etc.')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if args.iterations < 0 or args.lbfgs_iterations < 0 or args.log_every < 1 or args.threads < 1:
        parser.error('Iterations must be nonnegative; log-every and threads must be positive.')
    for name in ['lr','lbfgs_lr','lambda_target','lambda_prior','lambda_orient','pelvis_weight','palm_weight','sole_weight']:
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name in ['lr','lbfgs_lr','lambda_target'] and value == 0):
            parser.error(f'Invalid {name}: {value}')
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    targets = read_targets(args.json, args.frame)
    groups = read_vertex_groups(args.vertex_indices_json)
    weights = {n: args.pelvis_weight if n == 'pelvis' else args.palm_weight if 'palm' in n else args.sole_weight for n in POINT_NAMES}
    if not any(weights[n] > 0 for n in targets):
        raise ValueError('At least one supplied target must have positive weight.')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    body, model_path = load_body(args.smplx_model_dir, args.gender, args.model_ext, device)
    prior, prior_info = load_prior(args.vposer_ckpt, device)
    problem = SparsePoseProblem(body, prior, targets, groups, weights,
                                args.lambda_target, args.lambda_prior, args.lambda_orient)
    run = optimize(problem, args.iterations, args.lr, args.lbfgs_iterations, args.lbfgs_lr, args.log_every)
    metadata = {'gender': args.gender, 'model_path': model_path, 'vposer': prior_info,
                'arguments': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}}
    save_result(problem, args.output_dir, run, metadata)


if __name__ == '__main__':
    main()
