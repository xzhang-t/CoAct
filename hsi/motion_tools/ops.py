"""Geometry-side motion tools (gvhmr env, compute node), called by motion_tools.call:
  python -m motion_tools.ops TOOL REQUEST.json      REQUEST = {"stage_dir", "out", "kf_override", "kf_contacts", "args": {...}}
Prints the result as the last stdout line (JSON) and writes <out>/result.json.
Poses are given as a SOURCE: {"pose": npz} | {"keyframe": f} | {"draft": f} | {"motion": npz, "frame": f} (draft frames, 1-based).
Every tool reads the case from its own files (motion_score.common.KCase; A/B/C commands and diagnostics of the nearest draft keyframe,
keyframe_repair.common.Case), so nothing is case-specific here.
"""
import json, sys
from pathlib import Path
import numpy as np
from motion_score.common import KCase, read, dump
from keyframe_repair.common import Case, Diagnoser, failures, body_model, realize, BODY_JOINTS, POLICY
from keyframe_repair import stages


class Session:
    def __init__(self, req):
        self.kc = KCase(req['stage_dir'], {int(k): v for k, v in (req.get('kf_override') or {}).items()}, {int(k): v for k, v in (req.get('kf_contacts') or {}).items()})
        self.out = Path(req['out']); self.out.mkdir(parents=True, exist_ok=True); self._cases = {}; self._model = None; self._diag = None

    def template(self, frame):
        """Case of the draft keyframe nearest to frame: its A/B/C commands, body model, scene and diagnostics are reused."""
        need = ('optimized.npz', 'contacts.json', 'stage_A_command.json', 'stage_B_command.json', 'post_b_request.json')   # keyframe_repair.common.Case
        ok = [k for k in self.kc.kf_draft if all((self.kc.stage / f'optimization/kf_{k:04d}' / n).exists() for n in need)]   # KCase may hold fallback keyframes
        if not ok: raise ValueError(f'{self.kc.stage}: no keyframe with a complete A/B/C record ({need})')
        k = min(ok, key=lambda x: (abs(x - frame), x))
        if k not in self._cases: self._cases[k] = Case(self.kc.stage, k)
        return self._cases[k]

    @property
    def model(self):
        if self._model is None: self._model = body_model(self.template(self.kc.kf_draft[0]))
        return self._model

    def diagnoser(self):
        if self._diag is None: self._diag = Diagnoser(self.template(self.kc.kf_draft[0]))
        return self._diag

    # ---- poses -----------------------------------------------------------------------------------------------------------------
    def pose(self, src, name):
        """SOURCE -> (frame, npz path) in the keyframe input layout (vposer_input.npz keys, verts_world recomputed with the case model)."""
        f = int(src.get('frame') or src.get('keyframe') or src.get('draft') or 0)
        if 'pose' in src:
            z = dict(np.load(src['pose'], allow_pickle=True)); f = f or int(np.asarray(z.get('draft_frame', z.get('frame_index', 0))).reshape(-1)[0])
        elif 'keyframe' in src:
            if f not in self.kc.kf_draft: raise ValueError(f'frame {f} is not a draft keyframe {self.kc.kf_draft}')
            z = dict(np.load(self.kc.keyframe_npz(f), allow_pickle=True))
        elif 'draft' in src:
            d = np.load(self.kc.draft, allow_pickle=True); from scipy.spatial.transform import Rotation as R; i = f - 1
            z = dict(global_orient=R.from_matrix(d['global_rotations'][i]).as_rotvec()[None],
                     body_pose=R.from_matrix(d['local_rotations'][i, 1:22]).as_rotvec().reshape(1, 63), transl=np.zeros((1, 3)))
            z['_pelvis'] = d['world_joints'][i, 0]
        elif 'motion' in src:
            m = np.load(src['motion'], allow_pickle=True); i = f - 1
            z = {k: np.asarray(m[k][i]).reshape(1, -1) for k in ('global_orient', 'body_pose', 'transl', 'left_hand_pose', 'right_hand_pose') if k in m.files}
            if 'betas' in m.files and np.ndim(m['betas']) == 2 and len(m['betas']) == len(m['transl']): z['betas'] = m['betas'][i:i + 1]
        else: raise ValueError(f'bad pose source {src}')
        if not f: raise ValueError(f'pose source {src} needs a frame')
        t = self.template(f); base = dict(np.load(t.kf / 'vposer_input.npz', allow_pickle=True)) if (t.kf / 'vposer_input.npz').exists() else dict(np.load(t.selected, allow_pickle=True))
        out = {k: v for k, v in base.items() if k not in ('verts_world',)}
        for k in ('global_orient', 'body_pose', 'transl', 'betas', 'left_hand_pose', 'right_hand_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'expression'):
            if k in z: out[k] = np.asarray(z[k], np.float32).reshape(1, -1)
        if '_pelvis' in z:   # draft: place the pelvis joint where the draft has it (case body shape)
            _, J = realize(self.model, out); out['transl'] = (np.asarray(z['_pelvis']) - J[0]).reshape(1, 3).astype(np.float32)
        V, J = realize(self.model, out); out.update(verts_world=V[None].astype(np.float32), faces=self.model.faces.astype(np.int32), joints22=J[:22], draft_frame=np.array(f))
        p = self.out / f'{name}.npz'; np.savez_compressed(p, **out); return f, p

    # ---- contacts ----------------------------------------------------------------------------------------------------------------
    def contacts(self, f, args, name='contacts'):
        """Draft contacts at frame f (the keyframe's own contacts.json, else every keyframe contact whose active interval covers f,
        nearest keyframe first), then the requested edits: drop_contacts [body_part], contact_revisions [{body_part, new_target_world, reason}]."""
        if args.get('contacts'): doc = read(args['contacts'])
        elif f in self.kc.kf_draft: doc = read(self.kc.contacts_json(f))
        else:
            doc = read(self.kc.contacts_json(self.template(f).frame)); seen, cs = set(), []
            for k in sorted(self.kc.kf_draft, key=lambda x: abs(x - f)):
                for c in read(self.kc.contacts_json(k))['contacts']:
                    ai = c.get('active_interval') or {}; b = ai.get('frame_index_base', 1)
                    if c['body_part'] in seen or 'frame_start' not in ai or not (ai['frame_start'] - b + 1 <= f <= ai['frame_end'] - b + 1): continue
                    seen.add(c['body_part']); cs.append(dict(c, draft_frame=f))
            doc = dict(doc, contacts=cs, draft_frame=f, source=f'motion_tools: draft contacts active at frame {f}')
        doc['contacts'] = [c for c in doc['contacts'] if c['body_part'] not in set(args.get('drop_contacts') or [])]
        for r in args.get('contact_revisions') or []:
            c = next((c for c in doc['contacts'] if c['body_part'] == r['body_part']), None)
            if c is None: raise ValueError(f"contact_revisions: no {r['body_part']} contact at frame {f} ({[c['body_part'] for c in doc['contacts']]})")
            c['original_target_position_world'] = c['target_position_world']; c['target_position_world'] = list(map(float, r['new_target_world']))
            if 'target_world' in c: c['target_world'] = c['target_position_world']
            c['revision'] = dict(source='motion_tools agent', reason=r.get('reason', ''))
        p = self.out / f'{name}.json'; dump(p, doc); return p, doc['contacts']

    def check(self, path, contacts, tag):
        (self.out / 'diag').mkdir(exist_ok=True); z = np.load(path, allow_pickle=True); res, _ =self.diagnoser()(z, contacts, tag, self.out / 'diag', vposer=True)
        res.pop('joints_world', None); res['gate_failures'] = failures(res, contacts); return res


# ---- tools ---------------------------------------------------------------------------------------------------------------------
def score_poses(S, a):
    from hsi.keyframe_repair.scoring import evaluate
    rows=[];frame=None;diag=None;case=None
    ids=[r['id'] for r in a['candidates']]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Nonempty unique candidate IDs required')
    for i,row in enumerate(a['candidates']):
        f,p=S.pose(row['source'],f'candidate_{i}')
        if frame is not None and f!=frame:raise ValueError('score_poses compares candidates of one frame')
        frame=f;cp,cs=S.contacts(f,row,name=f'contacts_{i}')
        if diag is None:
            from keyframe_repair.common import FrameCase
            case=FrameCase(S.kc.stage,f,p,S.out/'frame_inputs',row['source']) if f not in S.kc.kf_draft else S.template(f)
            diag=Diagnoser(case)
        md=S.out/'diagnostics';md.mkdir(exist_ok=True)
        res,_=diag(dict(np.load(p,allow_pickle=True)),cs,f'candidate_{i}',md)
        rows.append(dict(id=row['id'],path=str(p),contacts=str(cp),metrics=res))
    result=evaluate(case,rows,diag.model,S.out/'scoring',vlm=a.get('vlm',True))
    result.update(frame=frame,candidates=[{k:v for k,v in c.items() if k!='metrics'} for c in rows])
    return result


def diagnose_pose(S, a):
    f, p = S.pose(a['source'], 'pose'); cp, cs = S.contacts(f, a)
    return dict(frame=f, pose=str(p), contacts=str(cp), contact_parts=[c['body_part'] for c in cs], diagnosis=S.check(p, cs, 'pose'))


def vposer_fit(S, a):
    from hsi.vposer_fit_keep_joints import vposer_fit_keep_joints, expand
    f, p = S.pose(a['source'], 'input'); z = dict(np.load(p, allow_pickle=True)); t = S.template(f)
    requested=expand(a.get('keep_joints') or [])
    kept=[j for j in requested if j not in ('left_wrist','right_wrist')]
    if a.get('reuse_fit'):
        from hsi.vposer_fit_keep_joints import reuse_fitted_pose
        fitted=dict(np.load(a['reuse_fit'],allow_pickle=True))
        from hsi.arm_polish import context as polish_context
        out,rep=reuse_fitted_pose(z,fitted,kept,str(t.model_path),t.gender,keep_root=a.get('keep_root',False),arm_polish=polish_context(t.hypothesis,f,S.out/'arm_polish',draft=p) if getattr(t,'hypothesis',None) else None)
        rep['fit_source']=str(Path(a['reuse_fit']).resolve())
    else:
        # arm polish of free arms at a plan keyframe (context None elsewhere)
        from hsi.arm_polish import context as polish_context
        polish = polish_context(t.hypothesis, f, S.out / 'arm_polish', draft=p) if getattr(t, 'hypothesis', None) else None
        out, rep = vposer_fit_keep_joints(z, kept, str(t.model_path), t.gender, t.vposer, keep_root=a.get('keep_root', False), arm_polish=polish)
    rep['wrist_policy']='Both wrists retain this five-target fit; requested fixed wrist rotations are excluded'
    rep['requested_keep_joints']=requested
    res = dict(z, **out)
    np.savez_compressed(S.out / 'pose.npz', **res); dump(S.out / 'vposer_report.json', rep); cp, cs = S.contacts(f, a)
    from hsi.vposer_fit_diagnostics import inspect,summary
    try:
        numeric=inspect(p,S.out/'pose.npz',S.model,t.scene_mesh,t.scene_sdf,cp,S.out/'fit_regression.json',floor_z=t.floor_z)
        numeric=summary(numeric)
    except Exception as e:
        numeric=dict(status='needs_numeric_retry',error=f'{type(e).__name__}: {e}',whole_draft_retry_allowed=False)
        dump(S.out/'fit_regression.json',numeric)
    small = {k: v for k, v in rep.items() if len(json.dumps(v, default=float)) < 2000}
    return dict(frame=f, pose=str(S.out / 'pose.npz'), report=small, fit_regression=numeric,
                fit_regression_report=str(S.out/'fit_regression.json'), diagnosis=S.check(S.out / 'pose.npz', cs, 'vposer'))


def abc_optimize(S, a):
    """Draft A/B/C of the nearest keyframe replayed on this pose (collision-first A, B with frozen joints + agent B params, C VPoser)."""
    if a.get('free_root'):
        raise ValueError('free_root is not supported; use the standard fixed-root B/C policy')
    f, p = S.pose(a['source'], 'input'); t = S.template(f); cp, cs = S.contacts(f, a); st = a.get('stages', 'ABC')
    b = dict(w_pen=a.get('w_pen', 50.), support_root_shift_m=a.get('support_root_shift_m', 0.), w_scene_in_body=a.get('w_scene_in_body', 0.))
    if a.get('w_self') is not None:b['w_self']=a['w_self']
    sp = POLICY['b_param_space']
    for k in ('support_root_shift_m', 'w_scene_in_body', 'w_pen', *(['w_self'] if 'w_self' in b else [])):
        lo, hi = sp[k]
        if not np.isfinite(float(b[k])) or not lo <= float(b[k]) <= hi: raise ValueError(f'{k}={b[k]} outside policy range [{lo}, {hi}]')
    freeze = [j for j in (a.get('freeze_joints') or []) if j in BODY_JOINTS or j.startswith('@')]
    preserve=list(dict.fromkeys(a.get('preserve_joints') or []));pw=float(a.get('preserve_weight',600.))
    if any(j not in BODY_JOINTS for j in preserve):raise ValueError('preserve_joints requires named body joints')
    if not np.isfinite(pw) or not 0<=pw<=1000:raise ValueError('preserve_weight must be 0..1000')
    outs, res = {}, {}
    a_npz = stages.stage_a(t, S.out, p, cp) if 'A' in st else p
    if 'A' in st: outs['A'] = a_npz
    if 'B' in st:
        r = stages.stage_bc(t, S.out / 'bc', a_npz, cp, freeze, stages.agent_flags(b) if a.get('w_self') is not None or a.get('w_pen') or b['support_root_shift_m'] or b['w_scene_in_body'] else [],preserve_joints=preserve,preserve_weight=pw)
        outs['B'] = r['B']; outs['C'] = r['C'] if 'C' in st else None
    outs = {k: v for k, v in outs.items() if v}
    for k, v in outs.items(): res[k] = S.check(v, cs, k)
    last = list(outs)[-1]; final = S.out / 'pose.npz'; z = dict(np.load(outs[last], allow_pickle=True)); V, J = realize(S.model, z)
    np.savez_compressed(final, **dict(z, joints22=J[:22], draft_frame=np.array(f)))
    from scipy.spatial.transform import Rotation
    input_params=np.load(p,allow_pickle=True);reference=Rotation.from_rotvec(input_params['body_pose'].reshape(21,3));motion={};root_motion={}
    for k,path in outs.items():
        params=np.load(path,allow_pickle=True);actual=Rotation.from_rotvec(params['body_pose'].reshape(21,3))
        motion[k]=dict(zip(BODY_JOINTS,np.degrees((reference.inv()*actual).magnitude()).tolist()))
        shift=(params['transl']-input_params['transl']).reshape(3)*100
        rotation=Rotation.from_rotvec(input_params['global_orient'].reshape(3)).inv()*Rotation.from_rotvec(params['global_orient'].reshape(3))
        root_motion[k]=dict(translation_cm=float(np.linalg.norm(shift)),translation_xyz_cm=shift.tolist(),orientation_deg=float(np.degrees(rotation.magnitude())))
    return dict(frame=f, template_keyframe=t.frame, contacts=str(cp), b_params=b, freeze_joints=freeze,
                root_change_from_input=root_motion,
                preserve_joints=preserve,preserve_weight=pw if preserve else None,joint_change_from_input_deg=motion,stage_outputs={k: str(v) for k, v in outs.items()},
                pose=str(final), diagnosis_by_stage=res)


TOOLS = dict(score_poses=score_poses, diagnose_pose=diagnose_pose, vposer_fit=vposer_fit, abc_optimize=abc_optimize)

if __name__ == '__main__':
    req = read(sys.argv[2]); S = Session(req); res = TOOLS[sys.argv[1]](S, req.get('args') or {})
    dump(S.out / 'result.json', res); print(json.dumps(res, default=float), flush=True)
