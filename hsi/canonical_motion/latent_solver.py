"""Original latent optimizer, with independent single-threaded frame workers."""
import copy
import hashlib
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch

from hsi.motion_refinement.solver import PoseEngine
from hsi.motion_refinement.schema import dump
from optimize_sparse_pose import SparsePoseProblem, optimize, save_result, decode_pose


def cpu_budget():
    """Honor the srun step allocation even when --cpu-bind=none exposes the node."""
    limits = [len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)]
    if os.environ.get('SLURM_CPUS_PER_TASK'):
        limits.append(int(os.environ['SLURM_CPUS_PER_TASK']))
    elif os.environ.get('SLURM_JOB_ID'):
        limits.append(1)
    return max(1, min(limits))


def worker_count(requested, frames):
    if not isinstance(requested, int) or requested < 1:
        raise ValueError('solver_workers must be a positive integer')
    return min(requested, cpu_budget(), frames)


def atomic_dump(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    dump(temporary, data)
    temporary.replace(path)


_WORKER_ENGINE = None


def _initialize_worker(case, config, model, prior):
    global _WORKER_ENGINE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _WORKER_ENGINE = ExactLatentEngine(case, config, model, prior)


def _worker_frame(frame, folder, parent_frame=None):
    folder = Path(folder)
    raw = folder / f'fit_{frame["frame"]:04d}'
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / 'worker.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
        return _WORKER_ENGINE._solve_frame(frame, folder, parent_frame)


def initialization_contract(parent, frame_ids):
    if parent is None:
        return dict(mode='zero_latent_pelvis_aligned', parent_id=None)
    by_frame = {f['frame']: f for f in parent['frames']}
    hashes = {}
    for fid in frame_ids:
        if fid not in by_frame:
            raise ValueError(f'Parent is missing frame {fid}')
        parameters = by_frame[fid]['parameters']
        if any(k not in parameters for k in ['z', 'global_orient', 'transl', 'body_pose']):
            raise ValueError('Warm start requires an optimized latent pose, not an IK draft')
        hashes[str(fid)] = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
    return dict(mode='previous_optimized_pose', parent_id=parent['id'], parameter_sha256=hashes)


FACING_MAX_DEG = 60.


def _facing(J):
    """unit body-facing vector from SMPL-X joints (pelvis 0, left hip 1, right hip 2, neck 12): (left - right hip) x (neck - pelvis)"""
    f = torch.cross(J[1] - J[2], J[12] - J[0], dim=0); return f / torch.clamp(f.norm(), min=1e-9)


class FineProblem(SparsePoseProblem):
    def __init__(self, engine, targets, extras, init_global_orient=None):
        self.engine_ref = engine
        self.extras = extras
        kw = dict(init_global_orient=init_global_orient) if init_global_orient is not None else {}
        super().__init__(engine.body, engine.prior, targets, engine.groups,
                         dict(pelvis=5., left_palm=1., right_palm=1., left_sole=1., right_sole=1.),
                         1., .001, .0001, **kw)

    def forward(self):
        total, terms, errors, points, output, pose = super().forward()
        extra = sum((c['weight'] * self.engine_ref.residual(output, c).square()
                     for c in self.extras), total.new_zeros(()))
        return total + extra, {**terms, 'extra': extra}, errors, points, output, pose


class ExactLatentEngine(PoseEngine):
    def __init__(self, case, config, model, prior):
        torch.set_num_threads(1)
        super().__init__(case, model, prior, 'male', 'cpu', 'latent', .03)
        self.config = config
        self.worker_model = str(Path(model).resolve())
        self.worker_prior = str(Path(prior).resolve())

    def _describe(self, output):
        names = set(self.groups) | {n for n, i in self.names.items() if i < output.joints.shape[1]}
        points = {n: self.point(output, n).cpu().tolist() for n in sorted(names)}
        normals = {n: self.normal(output, n).cpu().tolist() for n in self.groups if len(self.patch_faces[n])}
        return points, normals

    def _solve_frame(self, frame, folder, parent_frame=None):
        start = time.monotonic()
        raw = folder / f'fit_{frame["frame"]:04d}'
        mesh = folder / f'frame_{frame["frame"]:04d}.npz'
        report_path = raw / 'fit_report.json'
        if mesh.exists() and report_path.exists():
            report = json.loads(report_path.read_text())
            assert report['extra_constraints'] == frame['constraints'], 'Resume constraints differ'
            assert set(report['targets']) == set(frame['targets']), 'Resume target keys differ'
            assert all(np.allclose(report['targets'][k], v, atol=1e-6, rtol=0)
                       for k, v in frame['targets'].items()), 'Resume targets differ'
            if report.get('verification', {}).get('best_objective_retained'):
                with np.load(mesh) as archive:
                    keys = ['z', 'body_pose', 'global_orient', 'transl', 'betas', 'expression',
                            'jaw_pose', 'leye_pose', 'reye_pose', 'left_hand_pose', 'right_hand_pose']
                    parameters = {k: archive[k].tolist() for k in keys}
                    prior = float(np.square(archive['z']).sum())
                with torch.no_grad():
                    output, _ = self.forward({k: self.t(v) for k, v in parameters.items()})
                    points, normals = self._describe(output)
                return dict(frame=frame['frame'], parameters=parameters, points=points, normals=normals,
                            prior=prior, history=report['history'], mesh=str(mesh), errors_m=report['errors_m'],
                            execution=dict(resumed=True, pid=os.getpid(), seconds=time.monotonic()-start))

        # a fresh fit runs from BOTH root starts -- zero (original) and the draft pose's root (case frame initial_parameters) -- and keeps
        # the one whose whole body (mean vertex distance) is closer to the draft pose. The five-point error cannot see a torso turned the
        # wrong way. DRAFT_FIT_ROOT_INIT=zero / draft forces one start. Warm starts (parent_frame) are unchanged.
        mode_env = os.environ.get('DRAFT_FIT_ROOT_INIT', 'both')
        src = next((f for f in self.case['frames'] if f['frame'] == frame['frame']), {}).get('initial_parameters', {})
        draft_root = src.get('global_orient') if parent_frame is None and mode_env != 'zero' else None
        raw.mkdir(parents=True, exist_ok=True)
        if parent_frame is None:
            starts = ([None] if mode_env != 'draft' or draft_root is None else []) + ([draft_root] if draft_root is not None else [])
            tried = []
            draft_V = None
            if len(starts) > 1:
                with torch.no_grad():
                    zero = lambda n: torch.zeros(1, n, device=self.device)
                    draft_out = self.body(body_pose=self.t(src['body_pose']).reshape(1, 63), global_orient=self.t(src['global_orient']).reshape(1, 3),
                                        transl=self.t(src['transl']).reshape(1, 3), left_hand_pose=self.t(src.get('left_hand_pose', np.zeros(45))).reshape(1, -1),
                                        right_hand_pose=self.t(src.get('right_hand_pose', np.zeros(45))).reshape(1, -1), betas=zero(10), expression=zero(10),
                                        jaw_pose=zero(3), leye_pose=zero(3), reye_pose=zero(3), return_verts=True)
                    draft_V = draft_out.vertices[0]; draft_F = _facing(draft_out.joints[0])
            for root in starts:
                cand = FineProblem(self, frame['targets'], frame['constraints'], init_global_orient=root)
                assert not torch.count_nonzero(cand.z) and (root is not None or not torch.count_nonzero(cand.global_orient))
                with torch.no_grad():
                    init_state = dict(z=cand.z.cpu().numpy(), global_orient=cand.global_orient.cpu().numpy(),
                                      transl=cand.transl.cpu().numpy(), body_pose=decode_pose(self.prior, cand.z).cpu().numpy())
                cand_run = optimize(cand, self.config['adam_iterations'], self.config['adam_lr'], self.config['lbfgs_iterations'], 1., 200)
                dist = fdeg = None
                if draft_V is not None:
                    with torch.no_grad():
                        out_c = cand.body_forward()[0]
                        dist = float((out_c.vertices[0] - draft_V).norm(dim=1).mean())
                        fdeg = float(torch.rad2deg(torch.arccos(torch.clamp((_facing(out_c.joints[0]) * draft_F).sum(), -1., 1.))))
                tried.append(dict(start='draft_root' if root is not None else 'zero_root', problem=cand, run=cand_run, init=init_state, dist=dist, facing_deg=fdeg))
            # a start whose body facing differs from the draft's by more than FACING_MAX_DEG is dropped first; the mean vertex distance
            # decides among the rest (none left -> all, as before)
            ok = [c for c in tried if c['facing_deg'] is None or c['facing_deg'] <= FACING_MAX_DEG] or tried
            best = min(ok, key=lambda c: c['dist'] if c['dist'] is not None else 0.)
            problem, run = best['problem'], best['run']
            np.savez_compressed(raw/'initial_state.npz', **best['init'])
            initialization = dict(mode='zero_latent_draft_root_pelvis_aligned' if best['start'] == 'draft_root' else 'zero_latent_pelvis_aligned',
                                  copied_parent_state=False, root_start=best['start'],
                                  root_starts_tried={c['start']: dict(mean_vertex_distance_to_draft_m=c['dist'], facing_deg_to_draft=c['facing_deg'], final_loss=float(c['run']['best_loss'])) for c in tried},
                                  rule=f'both root starts; drop a start facing > {FACING_MAX_DEG} deg from the draft, then keep the one closer to the draft pose (mean vertex distance)')
        else:
            problem = FineProblem(self, frame['targets'], frame['constraints'])
            parameters = parent_frame['parameters']
            with torch.no_grad():
                for name in ['z', 'global_orient', 'transl']:
                    target = getattr(problem, name)
                    source = torch.as_tensor(parameters[name], dtype=target.dtype, device=target.device)
                    if source.shape != target.shape or not torch.isfinite(source).all():
                        raise ValueError(f'Invalid parent {name} for frame {frame["frame"]}')
                    target.copy_(source)
                if not torch.allclose(decode_pose(self.prior, problem.z), self.t(parameters['body_pose']), atol=1e-6, rtol=0):
                    raise ValueError('Parent body pose does not match its VPoser latent')
                for name in problem.fixed:
                    if name in parameters and np.any(np.asarray(parameters[name]) != 0):
                        raise ValueError(f'Parent fixed parameter {name} is nonzero')
            initialization = dict(mode='previous_optimized_pose', copied_parent_state=True,
                                  frame=parent_frame['frame'], pelvis_realigned=False)
            with torch.no_grad():
                np.savez_compressed(raw/'initial_state.npz',
                                    z=problem.z.cpu().numpy(), global_orient=problem.global_orient.cpu().numpy(),
                                    transl=problem.transl.cpu().numpy(), body_pose=decode_pose(self.prior, problem.z).cpu().numpy())
            run = optimize(problem, self.config['adam_iterations'], self.config['adam_lr'],
                           self.config['lbfgs_iterations'], 1., 200)
        report = save_result(problem, raw, run,
                             dict(gender='male', model_path=self.model_path, vposer=self.prior_info,
                                  frame=frame['frame'], initialization=initialization,
                                  extra_constraints=frame['constraints']))
        with torch.no_grad():
            output, pose = problem.body_forward()
            parameters = {k: v.detach().cpu().numpy().tolist() for k, v in
                          dict(z=problem.z, body_pose=pose, global_orient=problem.global_orient,
                               transl=problem.transl, **problem.fixed).items()}
            assert torch.allclose(pose, decode_pose(self.prior, problem.z), atol=1e-7)
            assert all(not torch.count_nonzero(value) for value in problem.fixed.values())
            points, normals = self._describe(output)
            temporary = mesh.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **{k: np.array(v) for k, v in parameters.items()},
                                vertices=output.vertices.cpu().numpy(), joints=output.joints.cpu().numpy(),
                                faces=self.body.faces)
            temporary.replace(mesh)
        assert abs(report['final_loss'] - min(h['total'] for h in run['history'])) < 1e-7
        report['actual_objective'] = 'Original weighted five-point squared-metre loss + 0.001*sum(z^2) + 0.0001*sum(global_orient^2) + declared extra weight*residual^2'
        report['verification'] = dict(body_pose_equals_decode_z=True, fixed_parameters_zero=True,
                                      best_objective_retained=True)
        atomic_dump(report_path, report)
        return dict(frame=frame['frame'], parameters=parameters, points=points, normals=normals,
                    prior=float(problem.z.square().sum().detach()), history=run['history'], mesh=str(mesh),
                    errors_m=report['errors_m'],
                    execution=dict(resumed=False, pid=os.getpid(), seconds=time.monotonic()-start))

    def solve(self, proposal, parent, folder, iterations=500):
        folder = Path(folder).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        frames = proposal['frames']
        ids = [f['frame'] for f in frames]
        if not ids or len(ids) != len(set(ids)) or ids != [f['frame'] for f in self.case['frames']]:
            raise ValueError('Proposal must contain each case frame exactly once, in case order')
        workers = worker_count(self.config.get('solver_workers', 4), len(frames))
        contract = initialization_contract(parent, ids)
        contract_path = folder/'initialization.json'
        if contract_path.exists():
            assert json.loads(contract_path.read_text()) == contract, 'Resume parent initialization differs'
        elif contract['mode'] != 'zero_latent_pelvis_aligned' and (folder/'proposal.json').exists():
            raise ValueError('Existing fit has no warm-start provenance; use a new candidate directory')
        atomic_dump(contract_path, contract)
        parent_frames = {f['frame']: f for f in parent['frames']} if parent else {}
        if (folder / 'result.json').exists():
            saved = json.loads((folder / 'result.json').read_text())
            assert saved['proposal'] == proposal, 'Resume proposal mismatch'
            return saved
        if (folder / 'proposal.json').exists():
            assert json.loads((folder / 'proposal.json').read_text()) == proposal, 'Resume proposal mismatch'
        atomic_dump(folder / 'proposal.json', proposal)
        execution = dict(requested_workers=self.config.get('solver_workers', 4), effective_workers=workers,
                         allocated_cpu_budget=cpu_budget(), threads_per_worker=1,
                         start_method='spawn' if workers > 1 else 'in_process')
        atomic_dump(folder / 'execution.json', execution)
        print('FRAME_FIT_EXECUTION', json.dumps(execution), flush=True)
        reused = {}
        pending = list(frames)
        if parent and self.config.get('preserve_unchanged_frames'):
            from hsi.canonical_motion.refinement_checks import unchanged
            previous = {f['frame']:f for f in parent['proposal']['frames']}
            pending = []
            for f in frames:
                fid = f['frame']
                if not unchanged(f, previous[fid]):
                    pending.append(f)
                    continue
                item = copy.deepcopy(parent_frames[fid])
                destination = folder/f'frame_{fid:04d}.npz'
                shutil.copy2(item['mesh'], destination)
                item['mesh'] = str(destination)
                item['execution'] = dict(reused_unchanged_parent=True, optimized=False, seconds=0.)
                raw = folder/f'fit_{fid:04d}';raw.mkdir(exist_ok=True)
                np.savez_compressed(raw/'initial_state.npz', **{k:np.asarray(item['parameters'][k]) for k in ['z','body_pose','global_orient','transl']})
                atomic_dump(raw/'reuse.json', dict(reason='Targets and numerical constraints unchanged; retain parent pose exactly', parent_id=parent['id'], new_optimization=False))
                reused[fid] = item
        if workers == 1 or not pending:
            by_id = {**reused, **{f['frame']:self._solve_frame(f, folder, parent_frames.get(f['frame'])) for f in pending}}
            solved = [by_id[f['frame']] for f in frames]
        else:
            for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
                os.environ[name] = '1'
            by_id = dict(reused)
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                     initializer=_initialize_worker,
                                     initargs=(self.case, self.config, self.worker_model, self.worker_prior)) as pool:
                futures = {pool.submit(_worker_frame, f, str(folder), parent_frames.get(f['frame'])): f['frame'] for f in pending}
                try:
                    for future in as_completed(futures):
                        result = future.result()
                        by_id[result['frame']] = result
                        print('FRAME_FIT_DONE', result['frame'], f'{len(by_id)}/{len(frames)}',
                              'resumed' if result['execution']['resumed'] else 'optimized', flush=True)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
            solved = [by_id[f] for f in ids]
        result = dict(id=proposal['id'], level=proposal['level'], proposal=copy.deepcopy(proposal),
                      frames=solved, elapsed_seconds=time.monotonic()-start, execution=execution,
                      initialization=contract, parent_id=contract['parent_id'])
        self.score(result, 2)
        atomic_dump(folder / 'result.json', result)
        return result
