"""Shared numerical fit decision, optional composite and post-ABC comparison.

No case-specific policies, new latent solves, pre-ABC quality rejection or VLM
review. Both draft initialization and automatic repair call these same helpers.
"""
import hsi_paths
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from .common import ROOT, PY, BODY_JOINTS, read, dump


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


SOURCE_CONTACT_CM, SOURCE_JOINT_DEG = 10., 60.   # fit breaks the pose: a contact moved > 10 cm, or the root / a body joint turned > 60 deg
# ankles/feet/wrists are not checked: the authored IK leaves their rotations free (input_rotation_weights 0), so the fit changing them is
# normal
SOURCE_SKIP = ('left_ankle', 'right_ankle', 'left_foot', 'right_foot', 'left_wrist', 'right_wrist')


def fit_broke_pose(source, pure, report):
    """Reasons the five-point fit changed the source posture (empty = fit kept it)."""
    from scipy.spatial.transform import Rotation as R
    out = []
    worst = max([m for m in report.get('metrics', []) if m.get('kind') == 'contact' and m.get('substantial')], key=lambda m: m['after_cm'], default=None)
    if worst and worst['after_cm'] > SOURCE_CONTACT_CM: out.append(f"{worst['id']} {worst['measure']} {worst['after_cm']} cm after the fit")
    a, b = np.load(source, allow_pickle=True), np.load(pure, allow_pickle=True)
    for key, names in (('global_orient', ['root']), ('body_pose', BODY_JOINTS)):
        ch = np.degrees((R.from_rotvec(np.asarray(b[key], float).reshape(-1, 3)) * R.from_rotvec(np.asarray(a[key], float).reshape(-1, 3)).inv()).magnitude())
        ch[[i for i, n in enumerate(names) if n in SOURCE_SKIP]] = 0
        i = int(np.argmax(ch))
        if ch[i] > SOURCE_JOINT_DEG: out.append(f'{names[i]} turned {ch[i]:.0f} deg by the fit')
    return out


def prepare(source, pure, report_path, context, model_path, gender, out, *, raw_fit=None, source_candidate=False, hypothesis=None):
    """Keep pure fit; ask the current Director backend only for substantial regressions.
    hypothesis: draft hypothesis dir -> the 'fixed' composite gets the arm polish (arm_polish.context, draft = source) like every VPoser fit."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    report = read(report_path)
    if report.get('status') != 'completed': raise ValueError('Fit comparison needs a local numerical retry')
    signature=hashlib.sha256(json.dumps(dict(source=sha(source),pure=sha(pure),report=sha(report_path),context=context,
        contacts=sha(report['contacts']),model=str(model_path),gender=gender,raw=sha(raw_fit) if raw_fit else None),sort_keys=True).encode()).hexdigest()
    saved=out/'prepared.json'
    if saved.exists():
        previous=read(saved)
        if previous.get('signature')==signature and all(Path(c['path']).exists() for c in previous['candidates']): return previous
        raise ValueError('Prepared fit inputs changed; use a fresh comparison directory')
    from hsi.arm_polish import protected
    # polished free arms (npz arm_protect of the fit) are soft-preserved through B/C; the source (draft) pose has none
    pure_row = dict(id='pure', path=str(pure), keep_joints=[], preservation=dict(mode='soft', weight=600), arm_protect=protected(raw_fit) or protected(pure))
    result = dict(source=str(source), pure=str(pure), report=str(report_path), candidates=[pure_row],signature=signature)
    # the five-point VPoser fit can land in a wrong minimum (root turned 146 deg, left palm 36 cm off) and every A/B/C candidate then
    # inherits the wrong posture. The source (authored/IK) pose itself is one more fit candidate -- always for keyframe repair
    # (source_candidate=True), and for the first fit only when the fit broke the pose; its A/B/C still ends with the VPoser-guided C, and
    # the shared score picks among all final outputs.
    broken = fit_broke_pose(source, pure, report)
    if source_candidate or broken:
        # the source pose file (initial_pose/frame_*.npz) has only SMPL-X parameters; the optimizer input needs the adapter metadata of the
        # pure input (T_cam2world, scene_mesh_path, draft_frame, face/eye/jaw). Same merge as the 'fixed' candidate below: pure input,
        # source pose.
        src_np, pure_np = dict(np.load(source, allow_pickle=True)), dict(np.load(pure, allow_pickle=True))
        merged = dict(pure_np, **{k: src_np[k] for k in ('body_pose', 'global_orient', 'transl', 'betas', 'left_hand_pose', 'right_hand_pose') if k in src_np})
        for k in ('arm_protect', 'arm_polished'): merged.pop(k, None)   # the draft's arms are not the polished ones
        if 'vertices' in src_np and 'verts_world' in pure_np: merged['verts_world'] = src_np['vertices']
        elif 'verts_world' in pure_np:
            # (beanbag h1 vf98: every source candidate died in stage A "Input reconstruction mismatch: 0.22 m"): a source pose without
            # 'vertices' kept the PURE fit's verts_world next to the source parameters; recompute them from the merged parameters.
            import smplx
            from .common import realize
            V, _ = realize(smplx.SMPLX(str(model_path), gender=gender, use_pca=False, flat_hand_mean=True).eval(), merged)
            merged['verts_world'] = np.asarray(V, np.float32).reshape(np.asarray(pure_np['verts_world']).shape)
        source_input = out/'source_input.npz'; np.savez_compressed(source_input, **merged)
        result['candidates'].append(dict(id='source', path=str(source_input), source_pose=str(source), keep_joints=[], preservation=dict(mode='soft', weight=600), trigger=broken or ['always (keyframe repair)']))
    if not report.get('consider_fixed_joints'):
        result.update(status='completed', reason='No substantial numerical regression; retain pure fit' + (' (+ source pose)' if len(result['candidates']) > 1 else '') + '.')
        dump(out/'prepared.json', result); return result
    source_pose = dict(np.load(source, allow_pickle=True))
    payload = dict(report={k:v for k,v in report.items() if k not in ('before','after')}, context=context,
        source_rotations={j:np.asarray(source_pose['body_pose']).reshape(21,3)[i].tolist() for i,j in enumerate(BODY_JOINTS)},
        source_sha256=sha(source), fit_sha256=sha(pure), contacts_sha256=sha(report['contacts']))
    request = dict(input=payload, out=str(out))
    dump(out/'decision_request.json', request)
    with (out/'decision.log').open('a') as log:
        subprocess.run([PY['agent'], '-m', 'hsi.director.fit_candidates', str(out/'decision_request.json')],
                       cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, check=True)
    decision = read(out/'decision.json')
    from hsi.director.fit_candidates import validate
    validate(decision, report); result['decision'] = decision
    if decision['keep_joints']:
        from hsi.vposer_fit_keep_joints import reuse_fitted_pose, _record_fit, PARAMETERS
        fitted = dict(np.load(raw_fit or pure, allow_pickle=True))
        current = dict(np.load(pure, allow_pickle=True))
        if raw_fit:
            # The canonical latent engine's saved raw output has no reuse wrapper.
            # Attest only its exact matching adapter input; never an arbitrary pose.
            if any(not np.array_equal(np.asarray(fitted[k],np.float32),np.asarray(current[k],np.float32)) for k in PARAMETERS):
                raise ValueError('First-fit raw solver output differs from the adapter input')
            # an arm-polished first fit keeps the solver's own output next to it; the composite starts from that and is polished once below
            # (never a polish on top of a polish)
            pre = Path(raw_fit).with_name(Path(raw_fit).stem + '_before_arm_polish.npz')
            if pre.exists(): fitted = dict(np.load(pre, allow_pickle=True))
            fitted = _record_fit(fitted, source_pose)
        # the fixed composite is polished like the first fit
        polish = None
        if hypothesis is not None:
            from hsi.arm_polish import context as polish_context
            polish = polish_context(hypothesis, context['frame'], out/'fixed_arm_polish', draft=source)
        composed, fit_report = reuse_fitted_pose(source_pose, fitted, decision['keep_joints'], str(model_path), gender, keep_root=False, arm_polish=polish)
        fixed = out/'fixed_fit.npz'
        # Keep frame/scene metadata from this run; fitted hand/face/shape win.
        np.savez_compressed(fixed, **{k: v for k, v in dict(current, **composed).items() if k not in ('arm_protect', 'arm_polished') or k in composed})
        dump(out/'vposer_report.json', fit_report)
        result['candidates'].append(dict(id='fixed', path=str(fixed), keep_joints=fit_report['keep_joints'], arm_protect=protected(fixed),
            preservation=decision['preservation'], fit_report=str(out/'vposer_report.json')))
    result.update(status='completed', reason=decision['reason'])
    dump(out/'prepared.json', result); return result


def protection(candidate, freeze=()):
    """Actual kept rotations, not authored/affected joints, define B/C protection."""
    kept = candidate['keep_joints']; policy = candidate['preservation']
    hard = kept if policy['mode'] == 'hard' else []
    arms = [j for j in candidate.get('arm_protect') or [] if j not in hard]
    return dict(freeze_joints=list(dict.fromkeys([*freeze, *hard])),
                preserve_joints=list(dict.fromkeys((kept if policy['mode'] == 'soft' else []) + arms)), preserve_weight=policy.get('weight',600))


def run_candidate(case, candidate, contacts, directory, *, freeze=(), extra=(), a_output=None):
    """Same shared A/B/C as abc_optimize. Reuse completed stages on technical retry."""
    from . import stages
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    signature = dict(input=sha(candidate['path']), contacts=sha(contacts), protection=protection(candidate,freeze),
                     extra=list(extra), A=sha(case.kf/'stage_A_command.json'), B=sha(case.kf/'stage_B_command.json'),
                     config=sha(ROOT/'hsi/abc_config.json'))
    receipt = directory/'execution.json'
    if receipt.exists() and read(receipt) != signature: raise ValueError('Candidate inputs changed; use a fresh comparison directory')
    dump(receipt, signature)
    A = Path(a_output) if a_output is not None else directory/'stage_A.npz'
    if a_output is None and not (A.exists() and A.with_suffix('.metrics.json').exists()):
        A = stages.stage_a(case, directory, Path(candidate['path']), Path(contacts))
    # EXPERIMENT (REPAIR_FREE_ARM_PROTECT=1; first officer h0 vf152: the author put the left hand on the thigh, the 'source' candidate had
    # NO arm protection -- video keyframes get no arm polish -- and B/C lifted it 0.66 -> 0.95 m): a candidate without its own polished-arm
    # protection gets the unified draft/video rule arm_polish.free_arm_protection(contacts, B input).
    if os.environ.get('REPAIR_FREE_ARM_PROTECT', '0') == '1' and not candidate.get('arm_protect'):
        from hsi.arm_polish import free_arm_protection
        _, _keep = free_arm_protection(read(contacts).get('contacts') or [], A)
        if _keep: candidate = dict(candidate, arm_protect=_keep['joints']); dump(directory/'free_arm_protection.json', _keep)
    p = protection(candidate,freeze)
    outputs = stages.stage_bc(case, directory/'bc', A, Path(contacts), p.pop('freeze_joints'), extra, resume=True, arm_protect=[], **p)   # protection already holds this candidate's arms
    return dict(A=str(A), **{k:str(v) for k,v in outputs.items()})


def search_fits(case, prepared, contacts, variants, out, workers):
    """Paired repair search: identical contact sets/parameters for BOTH fits.

    A is shared across B parameter variants of the same fit/contact set. The
    holder-slot scheduler starts each B/C as soon as that A is available.
    """
    from . import stages
    from hsi.compute_pool import pipeline
    out=Path(out);fits={c['id']:c for c in prepared['candidates']};errors={}
    def run_a(item):
        _,key=item;cname,fit_id=key;directory=out/f'opt_{cname}'/fit_id
        try:
            path=directory/'stage_A.npz'
            if not (path.exists() and path.with_suffix('.metrics.json').exists()):
                path=stages.stage_a(case,directory,Path(fits[fit_id]['path']),contacts[cname])
            return key,path
        except Exception as e:
            errors[str(key)]=str(e);dump(directory/'FAILED.json',dict(error=str(e)));return key,None
    def run_bc(name,a_npz):
        cname,fit_id,vname=name;freeze,extra=variants[vname]
        if a_npz is None:return name,{}
        try:
            outputs=run_candidate(case,fits[fit_id],contacts[cname],out/f'opt_{cname}'/fit_id/vname,
                                  freeze=freeze,extra=extra,a_output=a_npz)
            return name,{k:Path(v) for k,v in outputs.items()}
        except Exception as e:
            errors[str(name)]=str(e);return name,{}
    _,done=pipeline([(c,f) for c in contacts for f in fits],
        [(c,f,v) for c in contacts for f in fits for v in variants],lambda name:name[:2],run_a,run_bc,workers)
    runs=[(c,f+'__'+v,outputs,contacts[c]) for (c,f,v),outputs in done.items()]
    dump(out/'fit_candidates/abc_search.json',dict(errors=errors,
         candidates=[dict(contact_set=c,variant=v,outputs={k:str(p) for k,p in outputs.items()}) for c,v,outputs,_ in runs]))
    return runs,errors


def compare(case, prepared, out, *, pure_output=None, diagnoser=None):
    """Score only actual final ABC outputs; never select by pre-ABC loss."""
    from .common import Diagnoser
    from .scoring import evaluate
    from hsi.pose_scoring import select_best
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    diag = diagnoser or Diagnoser(case); rows=[]; paths={}
    for candidate in prepared['candidates']:
        cid=candidate['id']
        if cid=='pure' and pure_output is not None:
            final=Path(pure_output); outputs=dict(reused=str(final))
        else:
            outputs=run_candidate(case,candidate,case.contacts_path,out/cid)
            final=Path(outputs.get('C') or outputs['B'])
        metrics,_=diag(dict(np.load(final,allow_pickle=True)),read(case.contacts_path)['contacts'],cid,out)
        rows.append(dict(id=cid,path=str(final),metrics=metrics,contacts=str(case.contacts_path)))
        paths[cid]=dict(final=str(final),stages=outputs,keep_joints=candidate['keep_joints'],
                        preservation=candidate['preservation'])
    scored=evaluate(case,rows,diag.model,out/'scores')
    if not scored['complete']: raise RuntimeError('Fit candidate scoring incomplete; retry scoring only: '+str(scored.get('error')))
    for row in rows: row['pose_score']=scored['scores'][row['id']]
    chosen,selection=select_best(rows)
    compact={cid:{k:v for k,v in s.items() if k in ('dimensions','overall','complete','passed','physical_pass','visual_pass','failures')} for cid,s in scored['scores'].items()}
    result=dict(selection,chosen=chosen['id'],pose=chosen['path'],candidates=paths,scores=compact,score_report=str(out/'scores/scores.json'))
    dump(out/'comparison.json',result); return result


def finish_first_frame(stage, frame):
    """Finish only the optional candidate work; never rerun the baseline fit/ABC."""
    from .common import Case
    work=Path(stage)/'optimization'/f'kf_{frame:04d}'; folder=work/'fit_candidates'
    request=folder/'request.json'; status=folder/'status.json'
    if not request.exists(): return dict(status='not_requested',complete=True,changed=False)
    if status.exists() and read(status).get('complete'): return dict(read(status),changed=False)
    try:
        req=read(request)
        if read(req['report_path']).get('status')!='completed':
            from .common import body_model
            from hsi.vposer_fit_diagnostics import inspect
            case=Case(stage,frame)
            inspect(req['source'],req['pure'],body_model(case),case.scene_mesh,case.scene_sdf,case.contacts_path,
                    req['report_path'],floor_z=case.floor_z)
        prepared=prepare(**req)
        if len(prepared['candidates'])==1:
            result=dict(complete=True,changed=False,status='pure_only',decision=prepared.get('decision'),reason=prepared['reason'])
        else:
            case=Case(stage,frame); rec=read(work/'run.json')
            pure=Path(rec['candidates'].get('C') or rec['candidates'].get('B') or '')
            if not pure.is_file(): raise RuntimeError('Pure-fit B/C incomplete; resume its local execution before comparing')
            result=compare(case,prepared,folder/'optimization',pure_output=pure)
            chosen=Path(result['pose']);shutil.copy2(chosen,work/'optimized.npz')
            shutil.copy2(chosen.with_suffix('.metrics.json'),work/'optimized.metrics.json')
            import trimesh
            selected=np.load(chosen,allow_pickle=True)
            trimesh.Trimesh(selected['verts_world'][0],selected['faces'],process=False).export(work/'optimized.ply')
            result.update(complete=True,changed=result['chosen']!='pure')
            rec.update(first_fit_candidates=result,selected_pose=str(chosen),selected_fit_candidate=result['chosen'])
            metrics=read(chosen.with_suffix('.metrics.json'))
            rec.update(penetration_final=metrics.get('after'),contacts_final=metrics.get('rich_contacts',{}).get('after',[]),
                       self_collision=metrics.get('self_collision'),knee_guard=metrics.get('knee_guard'),vposer=metrics.get('vposer'))
            post_b=chosen.parent/'post_b_vposer/run.json'
            if result['chosen']=='fixed' and post_b.exists():
                rec['pure_fit_post_B']=rec.get('post_B');rec['post_B']=read(post_b)
            dump(work/'run.json',rec)
    except Exception as e:
        result=dict(complete=False,changed=False,status='needs_fit_candidate_retry',error=f'{type(e).__name__}: {e}',
                    whole_draft_retry_allowed=False)
    dump(status,result);return result


def finish_stage(stage):
    """Director continuation before gate/repair. Historical runs have no requests."""
    stage=Path(stage); rows={}
    for request in sorted((stage/'optimization').glob('kf_*/fit_candidates/request.json')):
        frame=int(request.parents[1].name[3:]);rows[str(frame)]=finish_first_frame(stage,frame)
    changed=any(r.get('changed') for r in rows.values())
    path=stage/'optimization/optimized_keyframes.npz'
    if rows and path.exists():
        data=dict(np.load(path,allow_pickle=True));different=False
        for i,frame in enumerate(data['draft_frames']):
            pose=np.load(stage/'optimization'/f'kf_{int(frame):04d}'/'optimized.npz',allow_pickle=True)
            for key in data:
                if key in pose and key not in ('faces','draft_frames','T_cam2world','scene_mesh_path') and data[key].ndim and len(data[key])==len(data['draft_frames']):
                    different=different or not np.array_equal(data[key][i],pose[key][0])
                    data[key][i]=pose[key][0]
        if different:np.savez_compressed(path,**data)
        changed=changed or different
        summary_path=stage/'optimization/summary.json'
        if summary_path.exists():
            summary=read(summary_path)
            summary['keyframes']=[read(stage/'optimization'/f'kf_{int(r["draft_frame"]):04d}'/'run.json') for r in summary['keyframes']]
            dump(summary_path,summary)
    result=dict(complete=all(r.get('complete') for r in rows.values()),changed=changed,frames=rows)
    dump(stage/'optimization/fit_candidates_status.json',result);return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    hsi_paths.require_compute()
    print(json.dumps(finish_stage(a.stage)))
