"""Shared paths, body model and diagnostics for the automatic draft-keyframe repair.
Run in the gvhmr env; PYTHONPATH = solver_environment below.
"""
import hsi_paths
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = {'gvhmr': hsi_paths.python('gvhmr'), 'agent': hsi_paths.python('agent')}
JOINTS = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot',
          'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist']
BODY_JOINTS = JOINTS[1:]  # body_pose order


def read(p): return json.loads(Path(p).read_text())


def _plmod():
    try: import plan_locks
    except ImportError: from hsi import plan_locks
    return plan_locks
def dump(p, x): Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(json.dumps(x, indent=1, default=float) + '\n')


POLICY = json.loads((Path(__file__).with_name('policy.json')).read_text())
# seated body-region allowance of the gate (align3d/support_regions.py). policy gate.support_region_allowance_cm (0 = off); env
# SUPPORT_REGION_ALLOW_CM overrides.
REGION_ALLOW_CM = float(os.environ.get('SUPPORT_REGION_ALLOW_CM', POLICY['gate'].get('support_region_allowance_cm', 0.)))


def unified():
    """env ABC_UNIFIED_METRIC=1 -> Diagnoser adds the unified metric (align3d/pose_metric.py,
    hsi/abc_config.json 'metric'); failures / run.score / gate_all then use ITS gate and ranking, and the A/B/C replays use the
    abc_config.json defaults (stages.config_command). Read at call time (param_search sets it). Off = the policy.json gate as before."""
    return os.environ.get('ABC_UNIFIED_METRIC', '1') == '1'   # default ON; env =0 restores the old behaviour.


class Case:
    """One draft keyframe of a stage-A/B/C run: <stage_dir>/optimization/kf_XXXX (draft frames are 1-based).
    Everything case-specific is read from the case's own files; nothing is assumed about the scene or body."""
    def __init__(self, stage_dir, frame):
        self.stage = Path(stage_dir).resolve(); self.frame = int(frame); self.kf = self.stage / f'optimization/kf_{self.frame:04d}'
        need = ['optimized.npz', 'contacts.json', 'stage_A_command.json', 'stage_B_command.json', 'post_b_request.json']
        miss = [n for n in need if not (self.kf / n).exists()]
        if miss: raise ValueError(f'{self.kf}: missing {miss}; the repair replays this keyframe\'s own A/B/C and needs all of them')
        cmd_a = read(self.kf / 'stage_A_command.json')
        if '--stage_a_collision_first' not in cmd_a or '--scene_sdf' not in cmd_a:
            raise ValueError(f'{self.kf}: stage A was not collision-first with a scene SDF; replaying it would reuse the historical weighted A')
        # body model / gender exactly as the case's optimizer used them
        self.model_path = Path(cmd_a[cmd_a.index('--native_smplx_model') + 1]); self.gender = cmd_a[cmd_a.index('--native_gender') + 1]
        inputs = read(self.stage / 'inputs.json')
        # the first-fit source of this frame lives in <hypothesis>/vposer_fit/fit_XXXX/output_pose.npz
        source_record = next(s for s in inputs['sources'] if int(s['frame']) == self.frame)
        src = source_record['source']
        self.hypothesis = Path(source_record.get('hypothesis') or Path(src).parents[2])
        self.run_config = read(self.hypothesis / 'run_config.json')
        self.scene_dir = self.hypothesis / 'draft' / self.run_config['example']
        self.floor_z = float(read(self.scene_dir / 'scene_measurements.json')['floor_z'])
        self.original_image = ROOT / self.run_config['original_image']
        self.camera = read(self.stage / 'optimization/camera.json')
        self.selected = self.kf / 'optimized.npz'
        self.scene_sdf = cmd_a[cmd_a.index('--scene_sdf') + 1]
        # diagnose/render against the scene the optimizer collided with (scan + completed static assets), from the SDF build report
        rep = Path(self.scene_sdf).parent / 'build_report.json'
        self.scene_mesh = read(rep)['source_scene'] if rep.exists() else str(np.load(self.selected, allow_pickle=True)['scene_mesh_path'])
        self.contacts_path = self.kf / 'contacts.json'
        self.vposer = read(self.kf / 'post_b_request.json')['vposer']
        # the agent that authored this draft (recorded by agent_backend); WORKFLOW_AGENT overrides
        rec = sorted(self.hypothesis.glob('authoring/attempt_*/model_calls/agent.json'))
        self.draft_agent = read(rec[-1])['agent'] if rec else None
        # paths that differ for a video keyframe (VideoCase)
        self.snapshot = self.stage / 'optimization/source_snapshot'; self.camera_path = self.stage / 'optimization/camera.json'
        self.default_out = self.stage / f'keyframe_repair/kf_{self.frame:04d}'; self.draft_frame = self.frame
        self.image_note = 'original scene photo'; self.context = ''

    def neighbour_npz(self, f): return self.stage / f'optimization/kf_{f:04d}/optimized.npz'

    def phase(self):
        case = read(self.hypothesis / 'case.json'); return next((f for f in case['frames'] if f['frame'] == self.frame), {})   # {} when the frame is not in case.json (repair / judge go on without the phase)

    def neighbours(self):
        frames = sorted(int(p.name[3:]) for p in (self.stage / 'optimization').glob('kf_*'))
        i = frames.index(self.frame); return [f for f in frames[max(0, i - 1):i + 2] if f != self.frame]


class FrameCase(Case):
    """any draft frame f of a stage-A/B/C run (draft frames 1-based), with the same
    per-frame inputs a keyframe has: contacts = the draft contact export's records of frame f (contacts/<key>/<hid>/full_contacts.json,
    every draft frame) through stageab_settings.prepare_contacts with the run's settings, exactly as optimize_rich_contact_keyframes builds a
    keyframe's contacts.json; phase = the draft's frame_specs.json entry of f (phase, action) with the plan phase's posture; pose = a SOURCE at f
    (prepared by motion_tools.ops.Session.pose: the draft frame or a motion frame). The nearest draft keyframe supplies only what every frame
    shares (A/B/C commands, body model, scene + SDF, VPoser, camera; self.kf stays its folder)."""
    def __init__(self, stage_dir, frame, pose_npz, work, source):
        stage = Path(stage_dir).resolve(); self.kfs = sorted(int(p.name[3:]) for p in (stage / 'optimization').glob('kf_*') if (p / 'optimized.npz').exists())
        t = min(self.kfs, key=lambda x: (abs(x - int(frame)), x)); super().__init__(stage, t)
        self.template = t; self.frame = self.draft_frame = int(frame); self.selected = Path(pose_npz)
        self.default_out = self.stage / f'keyframe_repair/frame_{self.frame:04d}'
        # contacts of this draft frame, built like a keyframe's contacts.json
        import stageab_settings as policy
        cdir = Path(read(self.stage / 'inputs.json').get('contacts_dir') or self.stage.parents[2] / 'contacts' / self.stage.parent.name / self.stage.name)
        full = read(cdir / 'full_contacts.json'); cfg = read(self.stage / 'optimization/provenance.json')['settings']
        doc = policy.prepare_contacts(dict(schema_version='full_contact_v1', draft_frame=self.frame, contacts=[c for c in full['records'] if c['draft_frame'] == self.frame],
                                           source=str(cdir / 'full_contacts.json')), cfg)
        self.contacts_path = Path(work) / 'contacts.json'; dump(self.contacts_path, doc)
        self.spec = read(self.scene_dir / 'frame_specs.json')[self.frame - 1]; assert int(self.spec['frame']) == self.frame
        lo, hi = self.bracket()
        self.context = (f' This pose is NOT a keyframe: it is draft frame {self.frame}, between draft keyframes {lo} and {hi}, taken from {json.dumps(source)}.'
                        f' Its contacts are the draft\'s own contacts at this frame; the draft action here: "{self.spec["action"]}".')

    def bracket(self):
        lo = max([k for k in self.kfs if k <= self.frame], default=self.kfs[0]); hi = min([k for k in self.kfs if k >= self.frame], default=self.kfs[-1]); return lo, hi

    def phase(self):
        ph = {p['id']: p for p in read(self.hypothesis / 'planner/interaction_plan.json')['phases']}.get(self.spec['phase_id'], {})
        return dict(phase=self.spec['phase_id'], phase_name=f"{ph.get('name', self.spec['phase_id'])} (draft frame {self.frame}: {self.spec['action']})",
                    posture=ph.get('posture'), targets=self.five_point_targets())

    def five_point_targets(self):
        # the same five draft points a keyframe's case.json has (guided_motion/fit.py): pelvis joint + palm / sole patch centroids of the draft at f
        from hsi.ik_pose_math import PATCHES
        d = np.load(self.scene_dir / 'planned_motion.npz'); i = self.frame - 1; V = d['vertices_world'][i]
        return dict(pelvis=d['world_joints'][i, 0].tolist(), **{n: V[ids].mean(0).tolist() for n, ids in PATCHES.items() if n != 'right_index_tip'})

    def neighbours(self): return sorted(set(self.bracket()) - {self.frame})


class VideoCase(Case):
    """One video keyframe of a video chain's A/B/C: <chain>/abc/vf_XXXX.
    Same contract as Case (own A/B/C commands replayed, collision-first A required); the draft context (phase, floor, author agent)
    comes from the chain's draft hypothesis via the video frame's draft keyframe (contact_decisions old_keyframe), and the author's
    first image is the generated video frame instead of the scene photo."""
    def __init__(self, chain_dir, vf):
        self.stage = Path(chain_dir).resolve(); self.frame = int(vf); self.kf = self.stage / f'abc/vf_{self.frame:04d}'
        need = ['optimized.npz', 'contacts.json', 'stage_A_command.json', 'stage_B_command.json', 'post_b_request.json']
        miss = [n for n in need if not (self.kf / n).exists()]
        if miss: raise ValueError(f'{self.kf}: missing {miss}; the repair replays this keyframe\'s own A/B/C and needs all of them')
        cmd_a = read(self.kf / 'stage_A_command.json')
        if '--stage_a_collision_first' not in cmd_a or '--scene_sdf' not in cmd_a:
            raise ValueError(f'{self.kf}: stage A was not collision-first with a scene SDF; rerun A/B/C first')
        self.model_path = Path(cmd_a[cmd_a.index('--native_smplx_model') + 1]); self.gender = cmd_a[cmd_a.index('--native_gender') + 1]
        cfg = read(self.stage / 'audit_config.json'); self.hypothesis = Path(cfg['hypothesis_dir'])
        self.run_config = read(self.hypothesis / 'run_config.json'); self.scene_dir = self.hypothesis / 'draft' / self.run_config['example']
        self.floor_z = float(read(self.scene_dir / 'scene_measurements.json')['floor_z'])
        A = Path(cfg['output_dir']); self.original_image = A / 'frames' / f'vf_{self.frame:04d}.png'
        kfs = {f['video_frame']: f['old_keyframe'] for f in read(A / 'contact_decisions.json')['frames']}
        self.draft_frame = kfs.get(self.frame) if kfs.get(self.frame, 0) > 0 else None
        if self.draft_frame is None: raise ValueError(f'{self.kf}: no draft keyframe behind this video frame (phase unknown)')
        self.camera_path = self.stage / 'abc/camera.json'; self.camera = read(self.camera_path); self.selected = self.kf / 'optimized.npz'
        self.scene_sdf = cmd_a[cmd_a.index('--scene_sdf') + 1]; rep = Path(self.scene_sdf).parent / 'build_report.json'
        self.scene_mesh = read(rep)['source_scene'] if rep.exists() else str(np.load(self.selected, allow_pickle=True)['scene_mesh_path'])
        self.contacts_path = self.kf / 'contacts.json'; self.vposer = read(self.kf / 'post_b_request.json')['vposer']
        rec = sorted(self.hypothesis.glob('authoring/attempt_*/model_calls/agent.json')); self.draft_agent = read(rec[-1])['agent'] if rec else None
        self.snapshot = self.stage / 'abc/source_snapshot'; self.default_out = self.stage / f'keyframe_repair/vf_{self.frame:04d}'
        self.image_label = f'generated video frame {self.frame} (what the person does there)'   # shared pose score prompt
        self.image_note = f'the generated VIDEO frame {self.frame} this keyframe was recovered from (GVHMR); match what the person does there'
        self.context = (f' This keyframe is the GVHMR body of video frame {self.frame} (your draft keyframe {self.draft_frame}), aligned to the scene and'
                        ' optimized with the video-verified contacts.')

    def neighbour_npz(self, f): return self.stage / f'abc/vf_{f:04d}/optimized.npz'

    def phase(self):
        rp = self.stage / 'replan_inputs.json'
        if rp.exists():   # contact re-plan route -- the video's own (revised) phase at this frame, not a draft phase
            sem = read(Path(read(rp)['replan']) / 'semantic_plan.json')
            ph = next((p for p in sem['revised_phases'] if int(p['video_start']) <= self.frame <= int(p['video_end'])), None)
            if ph: return dict(phase=ph['id'], phase_name=ph.get('name'), posture=ph.get('description'), targets=ph.get('contacts'))
        case = read(self.hypothesis / 'case.json'); return next((f for f in case['frames'] if f['frame'] == self.draft_frame), {})   # {} when absent

    def neighbours(self):
        frames = sorted(int(p.name[3:]) for p in (self.stage / 'abc').glob('vf_*'))
        i = frames.index(self.frame); return [f for f in frames[max(0, i - 1):i + 2] if f != self.frame]


def phase_name(case):
    """the planned phase name for the author / judge / naturalness prompts; the frame
    number when case.json has no entry for the frame or cannot be read (a StopIteration here used to end the whole repair)."""
    try: return case.phase().get('phase_name') or f'frame {case.frame}'
    except Exception as e: print(f'WARN phase of frame {case.frame} unavailable: {type(e).__name__}: {e}', flush=True); return f'frame {case.frame}'


def solver_environment(case):
    """Common live tools first, followed by the run snapshot and VPoser-v2 dependencies."""
    paths = [ROOT / 'align3d', case.snapshot, Path(hsi_paths.HUMAN_BODY_PRIOR), ROOT / 'hsi', ROOT]
    env = os.environ.copy(); env['PYTHONPATH'] = os.pathsep.join(map(str, paths)) + os.pathsep + env.get('PYTHONPATH', ''); return env


def body_model(case, device=None):
    import smplx, torch
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    return smplx.SMPLX(str(case.model_path), gender=case.gender, use_pca=False, flat_hand_mean=True).to(device).eval()


def realize(model, z):
    """Vertices / 22 joints of an SMPL-X parameter dict (numpy, batch 1)."""
    import torch
    dev = next(model.parameters(), torch.zeros(0)).device if hasattr(model, 'parameters') else 'cpu'
    dev = model.shapedirs.device if hasattr(model, 'shapedirs') else dev
    f = lambda k: torch.as_tensor(np.asarray(z[k]), dtype=torch.float32, device=dev).reshape(1, -1)
    keys = [k for k in ('betas', 'global_orient', 'body_pose', 'transl', 'left_hand_pose', 'right_hand_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expression') if k in z]
    with torch.no_grad(): o = model(**{k: f(k) for k in keys})
    return o.vertices[0].cpu().numpy(), o.joints[0].cpu().numpy()


def draft_pose(case, out, template=None):
    """the authored draft pose of this keyframe
    (hypothesis initial_pose/frame_NNNN.npz = planned_motion parameters before any VPoser fit) written in the A/B/C output format
    (pose parameters + verts_world of the A/B/C body model on top of a stage npz), so it competes in every candidate scoring.
    None when the draft pose is unavailable (video-chain keyframes, old runs)."""
    src = Path(case.hypothesis) / 'initial_pose' / f'frame_{case.frame:04d}.npz'
    if not src.exists(): return None
    dst = Path(out) / 'draft_pose.npz'
    if dst.exists(): return dst
    template = Path(template or case.selected); base = dict(np.load(template, allow_pickle=True)); d = np.load(src, allow_pickle=True)
    for k in ('betas', 'global_orient', 'body_pose', 'transl', 'left_hand_pose', 'right_hand_pose'):
        base[k] = np.asarray(d[k], np.float32).reshape(np.asarray(base[k]).shape) if k in base else np.asarray(d[k], np.float32)
    for k in ('jaw_pose', 'leye_pose', 'reye_pose', 'expression'):
        if k in base: base[k] = np.zeros_like(base[k])
    if 'scale' in base: base['scale'] = np.asarray(1.0, np.float32)
    V, _ = realize(body_model(case), base); base['verts_world'] = V[None].astype(np.float32)
    base['pose_source'] = np.asarray('draft'); Path(out).mkdir(parents=True, exist_ok=True); np.savez_compressed(dst, **base)
    dump(dst.with_suffix('.metrics.json'), dict(source='draft_pose', draft_pose=str(src),
         note='authored draft pose, no A/B/C: compared as a candidate, metrics come from the shared diagnosis'))
    return dst


class Diagnoser:
    """Per-part collision (scene SDF + scan points inside the body: the thin-shell scan hides sunk parts from the SDF),
    feet below the floor, contact patch errors, VPoser projection deviation, head/trunk pitch."""
    def __init__(self, case):
        # First-fit comparisons call this tool in-process, without run.sh's
        # dependency setup. Use the same existing VPoser-v2 checkout there too.
        import sys
        # really "live tools first" (solver_environment): an entry already on sys.path BEHIND the run snapshot (gate_all.sh puts the
        # snapshot first) is moved to the front, so the gate and the repairs use the same live align3d metric (pose_metric).
        for entry in reversed(solver_environment(case)['PYTHONPATH'].split(os.pathsep)):
            if not entry:continue
            while entry in sys.path:sys.path.remove(entry)
            sys.path.insert(0, entry)
        import trimesh, torch
        from scene_sdf import SceneSDF
        from vposer_pose_prior import load_pose_prior
        self.case = case; self.model = body_model(case)
        LW = self.model.lbs_weights.cpu().numpy(); names = JOINTS + ['jaw', 'left_eye', 'right_eye'] + ['left_hand'] * 15 + ['right_hand'] * 15
        self.part = np.array([names[j] for j in LW.argmax(1)]); self.parents = self.model.parents.cpu().numpy()
        self.scene = trimesh.load(case.scene_mesh, process=False); self.sdf = SceneSDF(case.scene_sdf, device='cuda' if torch.cuda.is_available() else 'cpu')
        req = read(case.kf / 'post_b_request.json'); self.policy = req['policy']; self.prior, _ = load_pose_prior(req['vposer'], 'cuda')
        self.self_checker=None
        if unified():
            from hsi import abc_config
            conf=abc_config.load(abc_config.path() or abc_config.DEFAULT)
            if conf.get('self_collision',{}).get('policy')=='cross_body_v1':
                from native_self_collision import NativeSelfCollision
                from self_collision_policy import PAIRS,options
                self.self_device='cuda' if torch.cuda.is_available() else 'cpu'
                self.self_checker=NativeSelfCollision(self.model.faces,LW,PAIRS,self.self_device,**options(conf))

    def __call__(self, z, contacts, tag, out_dir, vposer=True):
        import trimesh, torch
        from scipy.spatial.transform import Rotation as R
        contacts = self.lock_contacts(contacts)   # plan contact locks: seated allowance only with a FIXED seat contact
        z = dict(z); V, J = realize(self.model, z); body = trimesh.Trimesh(V, self.model.faces, process=False)
        import pose_metric   # GPU crop + nearest vertex (pose_metric._crop / _nn, identical to the cKDTree result)
        if not hasattr(self, '_pscene'): self._pscene = pose_metric.Scene(self.scene.vertices)
        P = pose_metric._crop(self._pscene, V.min(0) - .02, V.max(0) + .02)
        d, nn = pose_metric._nn(V, P); ins = (((P - V[nn]) * body.vertex_normals[nn]).sum(1) < -.005) & (d < .15)
        sd = -self.sdf.query(torch.as_tensor(V, dtype=torch.float32, device=self.sdf.origin.device)).cpu().numpy()
        region = None
        if REGION_ALLOW_CM > 0:
            # seated body-region allowance: support-region vertices / scan points whose nearest vertex is one count only their excess
            import support_regions
            if not hasattr(self, 'regions'): self.regions = support_regions.load(None, len(V))
            seat = support_regions.seat_contacts(contacts); allow = self.regions['support'] * (REGION_ALLOW_CM / 100 if seat else 0.)
            region = dict(support_regions.report(self.regions, allow, sd, d, nn, ins), seat_contacts=seat, active=bool(seat))
            raw = dict(scene_points_inside=int(ins.sum()), scene_in_body_max_cm=round(float(d[ins].max()) * 100, 1) if ins.any() else 0.,
                       scene_in_body_by_part=self._sib(P, d, nn, ins), scene_sdf_depth_by_part_cm=self._sdf(sd))
            d = d - allow[nn]; ins = ins & (d > .005); sd = sd - allow
        sib = self._sib(P, d, nn, ins); sdf = self._sdf(sd)
        under = self.case.floor_z - V[:, 2]
        floor = {q: round(float(under[self.part == q].max()) * 100, 1) for q in np.unique(self.part[under > .01])}
        cerr = {}
        cpm = 'centroid'
        if unified():  # the unified metric's contact point (abc_config metric.contact_point)
            import pose_metric; cpm = pose_metric.metric_config().get('contact_point', 'centroid')
        import contact_points
        for c in contacts:
            import body_contact_surface
            t = np.asarray(c.get('target_position_world') or c['target_world'])
            error=body_contact_surface.query(V,c)['distance'] if body_contact_surface.enabled(c) else np.linalg.norm(contact_points.record_point(V,c,cpm)-t)
            import pose_metric; partner=pose_metric.partner_patch(c)   # self contact -> distance to the partner part as posed now
            if partner is not None:error=float(np.linalg.norm(V[partner]-contact_points.record_point(V,c,cpm),axis=1).min())
            cerr[c['body_part']]=round(float(error)*100,1)
        loc = [R.from_rotvec(np.asarray(z['global_orient']).reshape(3))] + [R.from_rotvec(r) for r in np.asarray(z['body_pose']).reshape(21, 3)]; G = []
        for j in range(22): G.append(loc[j] if j == 0 else G[self.parents[j]] * loc[j])
        pitch = {n: round(float(np.degrees(np.arcsin(G[j].apply([0, 0, 1])[2]))), 1) for n, j in (('head', 15), ('spine3', 9), ('pelvis', 0))}
        res = dict(tag=tag, scene_points_inside=int(ins.sum()), scene_in_body_max_cm=round(float(d[ins].max()) * 100, 1) if ins.any() else 0.,
                   scene_in_body_by_part=sib, scene_sdf_depth_by_part_cm=sdf, below_floor_by_part_cm=floor, floor_z=self.case.floor_z,
                   contact_error_cm=cerr, pitch_deg=pitch, joints_world={n: np.round(J[i], 3).tolist() for i, n in enumerate(JOINTS)})
        if region is not None:
            # the gate keys above are region-aware; the strict numbers stay under 'raw'; limb pass-through = non-support depth per limb
            res.update(raw=raw, support_region=region, limb_pass_through_cm={k: v['max'] for k, v in region['limbs_nonsupport_cm'].items()})
        fb = self.forbidden_pairs()
        if fb:   # plan contact locks: forbidden body part <-> object part pairs at this keyframe (gate failure when violated)
            pl = _plmod()
            res['forbidden_contacts'] = []
            for f, P, vm in fb:
                Q = P if P is not None else self.scene.vertices[np.all((self.scene.vertices > V.min(0) - .05) & (self.scene.vertices < V.max(0) + .05), 1)]
                c = pl.clearance(V, np.asarray(self.model.faces, int), Q, vm)
                res['forbidden_contacts'].append(dict(id=f['id'], body_parts=f['body_parts'], localized=P is not None, min_clearance_cm=None if c['min_m'] is None else round(c['min_m'] * 100, 1),
                                                      points_inside=c['inside'], violated=c['min_m'] is not None and c['min_m'] < 0))
        if vposer:
            from automatic_pose_refinement import project
            out = Path(out_dir) / f'vposer_projection_{tag}'
            if out.exists(): import shutil; shutil.rmtree(out)
            _, rep = project(self.prior, np.asarray(z['body_pose']).reshape(1, 63), out, policy=self.policy)
            res['vposer_mean_joint_deg'] = round(rep['mean_joint_rotation_deg'], 1)
            res['vposer_joints_over_trigger_deg'] = {r['joint']: round(r['rotation_change_deg'], 1) for r in rep['ranking'] if r['rotation_change_deg'] > self.policy['projection_trigger_deg']}
            proj = {r['joint']: float(r['rotation_change_deg']) for r in rep['ranking']}
        if unified():   # the unified metric (gate + ranking); the keys above stay for the garbage rules / history
            import pose_metric
            if not hasattr(self, 'pm'):
                self.pm = (pose_metric.metric_config(), pose_metric.Scene.from_mesh(self.scene), pose_metric.load_regions(len(V)))
            m, scn, regs = self.pm; sdf_signed = self.sdf.query(torch.as_tensor(V, dtype=torch.float32, device=self.sdf.origin.device)).cpu().numpy()
            res['unified'] = pose_metric.evaluate(V, self.model.faces, scn, sdf_signed, contacts, m, regs, self.part, self.case.floor_z, res.get('vposer_mean_joint_deg'))
            if self.self_checker is not None:
                self_report=self.self_checker.metrics(torch.as_tensor(V,dtype=torch.float32,device=self.self_device),exact=True)
                res['self_collision']=self_report
                pose_metric.attach_self_collision(res['unified'],self_report,m)
            # naturalness drift -- reported, never a gate failure; triggers the VLM look
            nat = {}; dj = self.draft_fit()
            if dj is not None: nat['draft_to_fit'] = pose_metric.draft_drift(dj[0], dj[1], m)
            if vposer: nat['projection'] = pose_metric.projection_drift(res['vposer_mean_joint_deg'], proj, m)
            nat['triggered'] = any(v['triggered'] for v in nat.values()); res['unified']['naturalness'] = nat; res['unified']['joints22'] = np.round(J[:22], 4).tolist()
        from .fixed_contacts import evaluate as fixed_evaluate, add_to_diagnosis
        add_to_diagnosis(res, fixed_evaluate(self.case, V, contacts, J, self.model.faces))
        return res, V

    def locks(self):
        if not hasattr(self, '_locks'):
            pl = _plmod()
            self._locks = pl.load(self.case.hypothesis) if pl.enabled() else None
        return self._locks

    def lock_contacts(self, contacts):
        """plan contact locks: unlabelled contacts (A/B/C docs before the labels) get plan_lock from the hypothesis' labels (draft ids =
        plan contact ids; video ids = review episodes -> their plan contact). No labels / PLAN_CONTACT_LOCKS=0: unchanged."""
        L = self.locks()
        if L is None or any('plan_lock' in c for c in contacts): return contacts
        ep = {}
        if isinstance(self.case, VideoCase):
            A = Path(read(self.case.stage / 'audit_config.json')['output_dir'])
            ep = {e['id']: e.get('old_contact_ids') or [] for e in read(A / 'contact_decisions.json').get('contact_episodes', [])}
        out = []
        for c in contacts:
            ids = [c.get('id')] + ep.get(c.get('episode_id', c.get('id')), [])
            out.append(dict(c, plan_lock=next((L['contacts'][i]['lock'] for i in ids if i in L['contacts']), 'none')))
        return out

    def forbidden_pairs(self):
        """[(entry, object points or None = whole scene, body mask)] active at this keyframe: the A/B/C doc's plan_forbidden, else from the labels
        (draft frame -> frame_specs phase; video frame -> contact_decisions forbidden_episodes / phase alignment)."""
        if not _plmod().forbidden_enabled(): return []
        if hasattr(self, '_fb'): return self._fb
        self._fb = []; L = self.locks()
        if L is None: return self._fb
        pl = _plmod()
        doc = read(self.case.contacts_path); act = doc.get('plan_forbidden')
        if act is None:
            act = []
            if isinstance(self.case, VideoCase):
                dec = read(Path(read(self.case.stage / 'audit_config.json')['output_dir']) / 'contact_decisions.json'); fe = {f['id']: f for f in dec.get('forbidden_episodes', [])}
                fr = self.case.frame; iv = {f['id']: fe[f['id']]['intervals'] if f['id'] in fe else pl.video_intervals(f['phases'], dec.get('phase_alignment', [])) for f in L['forbidden']}
                loc = {f['id']: np.asarray(fe[f['id']]['localizer_points'], float).reshape(-1, 3) if f['id'] in fe else pl.localizers(f, dec, self.case.stage, self.case.hypothesis)[0] for f in L['forbidden']}
            else:
                fr = self.case.frame - 1; iv = {f['id']: pl.draft_intervals(f['phases'], self.case.scene_dir) for f in L['forbidden']}
                loc = {f['id']: pl.localizers(f, None, None, self.case.hypothesis)[0] for f in L['forbidden']}
            act = pl.annotate_contacts_doc(dict(contacts=[]), L, fr, iv, self.scene.vertices, None, loc)['plan_forbidden']
        for f in act:
            P = np.asarray(f['object_points_world'], float) if f.get('object_points_world') else None
            self._fb.append((f, P, pl.body_mask(f['body_parts'], self.model.lbs_weights.shape[0])))
        return self._fb

    def draft_fit(self):
        """(draft keyframe joints [22,3], its first VPoser fit joints [22,3]) or None (video keyframes: no VPoser fit of the draft; non-keyframes)."""
        if not hasattr(self, '_dj'):
            self._dj = None
            try:
                from .naturalness import draft_pose, fit_pose
                self._dj = (draft_pose(self.case)[1], fit_pose(self.case)[1])
            except (FileNotFoundError, KeyError, StopIteration, ValueError): pass
        return self._dj

    def _sib(self, P, d, nn, ins):
        sib = {}
        for q in np.unique(self.part[nn[ins]]):
            m = ins & (self.part[nn] == q); k = np.argmax(np.where(m, d, -1))
            sib[q] = dict(max_cm=round(float(d[k]) * 100, 1), points=int(m.sum()), deepest_scene_point=np.round(P[k], 3).tolist())
        return sib

    def _sdf(self, sd): return {q: round(float(sd[self.part == q].max()) * 100, 1) for q in np.unique(self.part[sd > .01])}


def floor_feet(contacts, floor_z):
    """Feet whose sole contact target is on the floor (the floor check applies only to them: a sole in a tub or on a tread is not)."""
    out = set()
    for c in contacts:
        t = c.get('target_position_world') or c.get('target_world'); f = c['body_part']
        if t is not None and 'sole' in f and abs(t[2] - floor_z) <= .03: out.add('left' if f.startswith('left') else 'right')
    return out


def failures(res, contacts):
    """Deterministic gate (policy.json, provenance there): list of failed criteria (empty = pass).
    a diagnosis with the unified metric (ABC_UNIFIED_METRIC=1) is gated by pose_metric.gate instead.
    Forbidden pairs only fail in explicit historical strict-policy replay.
    Since they use the ordinary scene collision gate by default."""
    fb = [f"forbidden contact {x['id']} violated: object part {-x['min_clearance_cm']} cm inside {'/'.join(x['body_parts'])}" for x in res.get('forbidden_contacts', []) if x['violated']] if _plmod().forbidden_enabled() else []
    if 'unified' in res: return list(res['unified']['gate']['failures']) + fb
    g = POLICY['gate']; out = []
    deep = [k for k, v in res['scene_in_body_by_part'].items() if v['max_cm'] > g['scene_in_body_cm']]
    if deep: out.append(f"scan points up to {res['scene_in_body_max_cm']} cm inside the body ({', '.join(deep)})")
    sdf = {k: v for k, v in res['scene_sdf_depth_by_part_cm'].items() if v > g['scene_sdf_cm']}
    if sdf: out.append(f'scene SDF penetration {sdf}')
    feet = floor_feet(contacts, res['floor_z'])
    fl = {k: v for k, v in res['below_floor_by_part_cm'].items() if any(k.startswith(s) for s in feet) and any(x in k for x in ('ankle', 'foot')) and v > g['feet_below_floor_cm']}
    if fl: out.append(f'feet below the floor {fl}')
    for c in contacts:
        f = c['body_part']; e = res['contact_error_cm'][f]
        seat = c.get('contact_type') == 'support' and 'sole' not in f
        if e > (g['seat_support_contact_cm'] if seat else g['contact_cm']): out.append(f'{f} contact {e} cm from its target')
    return out + fb + (res.get('fixed_contacts') or {}).get('failures', [])
