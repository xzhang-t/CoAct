"""Automatic repair of one failed DRAFT keyframe. Runs end to end without stopping:
  0 diagnose the selected optimized keyframe (stop if it passes the gate)
  per attempt (at most 2; the second gets the first attempt's candidates and the judge's feedback):
  1 the draft author (model call) reviews the evidence and authors a new initialization (+ modified joints, optional contact revisions)
  2 FK/IK realization -> 3 original five-point VPoser fit (keep joints/root only when explicitly requested)
  4 collision-first A, then B/C: unfrozen default variants + the author's explicit b_params variant, x contact sets
  5' degenerate candidates are discarded (policy garbage); the output never ranks worse than the selected keyframe (kept_original)
  5 diagnose every A/B/C output; deterministic ranking; judge (model call) picks among the top 4 or rejects
Writes <out>/{summary.json, report.md, repaired.npz} and everything else under <out>/attempt_NN; never touches the case.
  scripts/exec.sh bash hsi/keyframe_repair/run.sh <stageabc>/<case>/hypothesis_XXXX <draft frame> [out dir]
The author/judge agent defaults to the one recorded for this draft's authoring; WORKFLOW_AGENT overrides it.
an attempt whose
author call / realization / VPoser fit fails, a contact set or variant whose A/B/C fails for any reason, and a candidate that cannot be
diagnosed (pose outside the SDF crop) each cost only themselves (FAILED.json / candidates_dropped.json / attempts[].error); a naturalness-only
gate failure (geometry passes, VLM verdict rejects) enters the flow through --param-search (--reuse-verdict = the gate's verdict).
"""
import hsi_paths
import argparse, json, os, shutil, subprocess, time, traceback
from pathlib import Path
import numpy as np
from .common import ROOT, PY, POLICY, JOINTS, BODY_JOINTS, Case, FrameCase, VideoCase, Diagnoser, read, dump, failures, realize as fk, unified, phase_name
from . import agents, stages

MAX_ATTEMPTS, JUDGE_TOP = POLICY['max_attempts'], POLICY['judge_top']


def save_render_npz(model, src, dst):
    z = dict(np.load(src, allow_pickle=True)); V, J = fk(model, z)
    np.savez_compressed(dst, verts_world=V[None], faces=model.faces.astype(np.int32), joints22=J[:22]); return dst


def render(case, out_dir, poses):
    cmd = [PY['agent'], str(Path(__file__).with_name('render.py')), '--scene', case.scene_mesh, '--camera', str(case.camera_path), '--out', str(out_dir)]
    for n, p in poses.items(): cmd += ['--pose', f'{n}={p}']
    env = dict(os.environ, PYOPENGL_PLATFORM='egl')
    from hsi.compute_pool import run as run_compute
    if env.get('GATE_ONLY_FRAME') and env.get('GATE_RENDER_IN_WORKER')=='1':
        with (Path(out_dir)/'render.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
    else:run_compute(case,cmd,Path(out_dir)/'render.log',env)
    return {n: Path(out_dir) / f'{n}_sheet.png' for n in poses}


def evidence_sheets(case, ev, model):
    """the evidence sheet render (EGL) failing no longer kills the repair: the author gets the
    diagnosis + scene points without the sheet; evidence/render_error.json records the error."""
    try: return [render(case, ev, {'selected': save_render_npz(model, case.selected, ev / 'selected.npz')})['selected']]
    except Exception as e:
        dump(ev / 'render_error.json', dict(error=f'{type(e).__name__}: {e}'[:2000], traceback=traceback.format_exc()[-4000:]))
        print('WARNING keyframe_repair: evidence sheet render failed; the author runs without the sheet:', str(e)[:300], flush=True); return []


def scene_points(case, V):
    import trimesh
    scn = trimesh.load(case.scene_mesh, process=False); near = np.all(np.abs(scn.vertices - V.mean(0)) < np.r_[.9, .9, .8], 1)
    idx = np.nonzero(near)[0][::max(1, near.sum() // 900)]
    return [dict(world=np.round(scn.vertices[i], 3).tolist(), normal=np.round(scn.vertex_normals[i], 2).tolist()) for i in idx]


def score(res, contacts):
    """Rank key: number of failed criteria, then summed excess (cm). a unified diagnosis (ABC_UNIFIED_METRIC=1) uses
    pose_metric.gate (n_failures, excess_cm; soft_cm via soft)."""
    if 'unified' in res: g = res['unified']['gate']; return g['n_failures'], g['excess_cm'], list(g['failures'])
    fails = failures(res, contacts); ex = max(0., res['scene_in_body_max_cm'] - 3) + max(res['below_floor_by_part_cm'].values(), default=0.)
    ex += sum(max(0., e - 2.) for e in res['contact_error_cm'].values())
    return len(fails), round(ex, 2), fails


def rank(c):
    if c.get('pose_score'):
        from hsi.pose_scoring import rank_key
        return rank_key(c['pose_score'])
    return (int(c.get('natural_rejected', 0)), c['n_failures'], c['excess_cm'], c.get('soft_cm', 0.))


def soft(res):
    if 'unified' not in res: return {}
    g = res['unified']['gate']; return {'soft_cm': g['soft_cm'], **({'natural_rejected': True} if g.get('natural_rejected') else {})}


def drop_reason(e):
    """why a candidate could not be diagnosed: 'outside SDF' for a pose that left the scene SDF crop (align3d/scene_sdf.py query
    ValueError), else the error itself."""
    return 'outside SDF' if isinstance(e, ValueError) and 'scene SDF bounds' in str(e) else f'{type(e).__name__}: {str(e)[-300:]}'


def collect(diag, case, attempt, runs_done, nat_verdict, natp, ad):
    """diagnose every A/B/C output of an attempt; an output
    that cannot be diagnosed (pose outside the SDF crop, missing file, unreadable contacts) is dropped with its reason instead of ending the
    repair. runs_done: (contact set, variant or None, {stage: npz}, contacts path). Returns (candidates, dropped)."""
    cands, dropped = [], []
    for cname, vname, outs, cpath in runs_done:
        for s_, p in outs.items():
            cid = f'a{attempt}_{cname}_{vname}_{s_}' if vname else f'a{attempt}_{cname}_A'
            try:
                cdoc = read(cpath)['contacts']; z = dict(np.load(p, allow_pickle=True)); res, _ = diag(z, cdoc, cid, ad)
                if nat_verdict: from .naturalness import apply as _nat; _nat(res, nat_verdict, case, p)
                reference=natp[vname.split('__',1)[0]] if isinstance(natp,dict) else natp
                n, ex, fails = score(res, cdoc); g = garbage(res, z, reference)
                cands.append(dict(id=cid, path=str(p), contacts=str(cpath), contact_set=cname, variant=vname, stage=s_, n_failures=n, excess_cm=ex, **soft(res),
                                  failures=fails, garbage=g, metrics={k: v for k, v in res.items() if k != 'joints_world'}))
            except Exception as e: dropped.append(dict(id=cid, path=str(p), reason=drop_reason(e))); print('DROP', cid, dropped[-1]['reason'], flush=True)
    return cands, dropped


def config_variants(prop, bp):
    """Configured B variants plus the author's explicit B parameters.

    modified_joints describes authoring; it never implicitly freezes rotations.
    """
    import abc_config
    conf = abc_config.load(abc_config.path() or abc_config.DEFAULT); out = {}
    for k, v in abc_config.safe_variants(conf, repair=True).items():
        _, fb, fz = abc_config.variant_flags(abc_config.clamp_variant(v, conf, BODY_JOINTS)[0])
        out[k] = (fz, fb)
    cv, notes = abc_config.clamp_variant({'B': dict(scene_in_body=float(bp['w_scene_in_body']) > 0, w_scene_in_body=bp['w_scene_in_body'], w_pen=bp['w_pen'],
                                                    support_root_shift_m=bp['support_root_shift_m'], freeze_joints=bp['freeze_joints'], **({'w_self':bp['w_self']} if 'w_self' in bp else {}))}, conf, BODY_JOINTS)
    _, fb, fz = abc_config.variant_flags(cv); out['agent'] = (fz, fb); return out, notes


def garbage(res, z, natural_pose):
    """Degenerate-candidate rules (policy garbage): list of reasons, empty = usable."""
    from scipy.spatial.transform import Rotation as R
    g = POLICY['garbage']; out = []
    ch = np.degrees((R.from_rotvec(np.asarray(z['body_pose']).reshape(21, 3)) * R.from_rotvec(natural_pose).inv()).magnitude())
    if ch.max() > g['max_joint_change_deg']: out.append(f"joint changed {ch.max():.0f} deg from the attempt input")
    if max(res['contact_error_cm'].values(), default=0) > g['max_contact_error_cm']: out.append(f"contact {max(res['contact_error_cm'].values()):.1f} cm off")
    if res['scene_in_body_max_cm'] > g['max_scene_in_body_cm']: out.append(f"{res['scene_in_body_max_cm']} cm inside the scan")
    return out


MOVE_CM, MOVE_DEG = 5., 15.   # key-joint movement (pelvis frame / local rotation) allowed by redraft's A/B/C before the redraft itself is kept


def redraft(a, case, out, ad, prop, keep, nat, d0, diag, contacts0, model):
    """the agent's pose (VPoser with
    optional keep joints) -> one A/B/C pass: collision-first A (rigid, <= 10 cm / 10 deg), B with the author's explicit b_params.freeze_joints
    (C inherits B's --freeze_joints). Keeping a rotation after fitting does not imply freezing it in optimization. The optimized pose is used when it scores better (failures, excess) AND the key
    joints moved <= MOVE_CM relative to the pelvis and <= MOVE_DEG in local rotation; otherwise the re-drafted pose. No judge."""
    from scipy.spatial.transform import Rotation as R
    from hsi.vposer_fit_keep_joints import expand
    # the author's pose carries the DRAFT body's betas; a video keyframe must be optimized on the VIDEO body (the motion fit applies the
    # pose to the GVHMR betas: the repaired vf121/127/152 came out 6-7 cm off). Swap in the keyframe's own betas (its A/B/C pose) before
    # A/B/C.
    if type(case).__name__ == 'VideoCase' and getattr(case, 'selected', None):
        from hsi.keyframe_repair.common import realize
        zv = dict(np.load(nat, allow_pickle=True)); ref = np.load(case.selected, allow_pickle=True)
        if 'betas' in ref.files and not np.allclose(np.asarray(zv['betas']).ravel()[:10], np.asarray(ref['betas']).ravel()[:10], atol=1e-5):
            zv['betas'] = np.asarray(ref['betas'], np.float32).reshape(np.asarray(zv['betas']).shape)
            V, _ = realize(model, zv); zv['verts_world'] = V[None].astype(np.float32)
            nat = ad / 'natural_video_betas.npz'; np.savez_compressed(nat, **zv); print('REDRAFT video betas swapped in', nat, flush=True)
    zn = dict(np.load(nat, allow_pickle=True)); dn, _ = diag(zn, contacts0, 'redraft', out); dn['failures'] = failures(dn, contacts0)
    res = dict(status='redrafted', frame=case.frame, kept_joints=keep, author_modified_joints=prop['modified_joints'], proposal=str(ad / 'proposal.json'),
               natural=str(nat), diagnosis_before=d0, diagnosis_redraft=dn)
    if a.no_optimize:
        res.update(pose=str(nat), chosen='redraft', reason='--no-optimize'); dump(out / 'summary.json', res); print('REDRAFT', nat, flush=True); return
    cset = cpath = freeze = flags = dropped = None
    try:
        sets = stages.contact_sets(case, ad, prop)
        cset = 'revised' if 'revised' in sets else 'original'; cpath = sets[cset]; cs = read(cpath)['contacts']
        keepj = expand(keep); bp = prop['b_params']; freeze = expand(bp['freeze_joints'])
        flags, dropped = stages.supported(case, stages.agent_flags(bp))
        a_npz = stages.stage_a(case, ad / 'opt', nat, cpath); bc = stages.stage_bc(case, ad / 'opt' / 'bc', a_npz, cpath, freeze, flags)
    except Exception as e:
        # the optional A/B/C after a good re-authored pose failing (CalledProcessError of the replayed kf command, a missing snapshot /
        # command file, ...) returns the re-authored pose itself; the error is in summary.json.
        err = f'{type(e).__name__}: {e}'[:2000]; shutil.copy2(nat, out / 'redrafted.npz')
        res.update(pose=str(out / 'redrafted.npz'), chosen='redraft', reason='A/B/C failed: ' + err, abc_error=err, abc_traceback=traceback.format_exc()[-4000:],
                   abc_logs=sorted(str(p) for p in (ad / 'opt').rglob('*.log')) if (ad / 'opt').exists() else [], contacts=str(cpath) if cpath else None, contact_set=cset,
                   freeze_joints=freeze, b_flags=flags, b_flags_unsupported_dropped=dropped)
        dump(out / 'summary.json', res); print('REDRAFT redraft A/B/C failed:', err[:300], flush=True); return
    final_abc=bc.get('C',bc['B'])
    zo = dict(np.load(final_abc, allow_pickle=True)); do, _ = diag(zo, cs, 'redraft_abc', out); do['failures'] = failures(do, cs)
    _, Jn = fk(model, zn); _, Jo = fk(model, zo); names = list(JOINTS)
    idx = [names.index(j) for j in keepj if j in names]
    # pelvis frame (root rotation removed): A's rigid move / turn is reported as root_move, not as key-joint movement
    rel = lambda J, z: R.from_rotvec(np.asarray(z['global_orient']).reshape(3)).inv().apply(J[:22] - J[0])
    move_cm = {names[k]: round(float(np.linalg.norm(rel(Jo, zo)[k] - rel(Jn, zn)[k])) * 100, 1) for k in idx}
    rot_deg = {names[k]: round(float(np.degrees((R.from_rotvec(np.asarray(zo['body_pose']).reshape(21, 3)[k - 1]) * R.from_rotvec(np.asarray(zn['body_pose']).reshape(21, 3)[k - 1]).inv()).magnitude())), 1) for k in idx if k > 0}
    root = dict(shift_cm=round(float(np.linalg.norm(Jo[0] - Jn[0])) * 100, 1),
                rot_deg=round(float(np.degrees((R.from_rotvec(np.asarray(zo['global_orient']).reshape(3)) * R.from_rotvec(np.asarray(zn['global_orient']).reshape(3)).inv()).magnitude())), 1))
    sn, so = score(dn, contacts0)[:2], score(do, cs)[:2]
    ok_move = max(move_cm.values(), default=0) <= MOVE_CM and max(rot_deg.values(), default=0) <= MOVE_DEG
    better = so < sn
    chosen = 'optimized' if better and ok_move else 'redraft'
    reason = ('optimized: better (failures, excess) %s < %s and key joints kept' % (so, sn) if chosen == 'optimized' else
              'redraft: ' + '; '.join(x for x in [None if better else f'A/B/C not better {so} vs {sn}', None if ok_move else f'key joints moved (max {max(move_cm.values(), default=0)} cm / {max(rot_deg.values(), default=0)} deg)'] if x))
    if True:   # draft, non-keyframe and video cases: the shared score picks redraft vs optimized
        from .scoring import evaluate
        from hsi.pose_scoring import select_best
        scored=evaluate(case,[dict(id='redraft',path=str(nat),metrics=dn,contacts=str(case.contacts_path)),
                              dict(id='optimized',path=str(final_abc),metrics=do,contacts=str(cpath))],model,out/'scores')
        if not scored['complete']:
            res.update(status='needs_score_retry',pose=str(nat),chosen='redraft',reason='Score incomplete; retry scoring only',scores=scored)
            dump(out/'summary.json',res);return
        pick,selection=select_best([dict(id=k,pose_score=v) for k,v in scored['scores'].items()]);chosen=pick['id']
        reason='Shared penetration/contact/VPoser/VLM score; joint movement retained as diagnostics'
        res.update(selection,pose_scores=scored,status='redrafted' if selection['quality_passed'] else 'best_effort')
    pose = final_abc if chosen == 'optimized' else nat; shutil.copy2(pose, out / 'redrafted.npz')
    res.update(pose=str(out / 'redrafted.npz'), chosen=chosen, reason=reason, optimized=str(final_abc), stage_a=str(a_npz), stage_b=str(bc['B']), contacts=str(cpath if chosen=='optimized' else case.contacts_path), contact_set=cset if chosen=='optimized' else 'original',
               freeze_joints=freeze, b_flags=flags, b_flags_unsupported_dropped=dropped, diagnosis_optimized=do, score_redraft=sn, score_optimized=so, key_joint_move_cm=move_cm, key_joint_rot_deg=rot_deg, root_move=root,
               limits=dict(move_cm=MOVE_CM, move_deg=MOVE_DEG))
    dump(out / 'summary.json', res); print('REDRAFT', chosen, reason, flush=True)


def repair_damaged(score, baseline):
    """a repair candidate whose VLM AND VPoser
    scores are both below their pass scores while the pose before the repair was NOT both below them."""
    from hsi import abc_config
    psc = abc_config.load()['pose_scoring']; vp, pp = float(psc['vlm_pass_score']), float(psc.get('vposer_pass_score', 60.))
    low = lambda s: bool(s) and (s.get('dimensions') or {}).get('vlm') is not None and s['dimensions']['vlm'] < vp and (s['dimensions'].get('vposer') or 0) < pp
    return low(score) and not low(baseline)


NECK_TWIST_MAX_DEG = 35.


def head_twist_deg(path, ref_path):
    """rotation angle of chest->head (neck*head local rotations) of a
    candidate against the repair input pose. Installed galaxy repairs: normal 6-13 deg; the author-seed candidates 44-69 (chosen 67 / 61)."""
    from scipy.spatial.transform import Rotation as Rot
    def ch(p):
        b = np.load(p, allow_pickle=True)['body_pose'].reshape(-1, 21, 3)[0]
        return Rot.from_rotvec(b[11]) * Rot.from_rotvec(b[14])
    return float(np.degrees((ch(ref_path).inv() * ch(path)).magnitude()))


def rewrite_gate(case, model, best, baseline_score, d0=None):
    """re-author a draft keyframe only when the pose the repair would keep (the best valid
    parameter-search candidate, else the selected pose) has its trunk turned > policy.rewrite.trunk_twist_deg against the draft pose of the
    same frame (pelvis->neck axis or right_hip->left_hip axis) AND its VLM score is below pose_scoring.vlm_pass_score; OR its remaining scene penetration beyond allowances (worst limb group) > rewrite.severe_penetration_cm;
    OR its self collision beyond the allowed overlap > rewrite.severe_self_collision_cm."""
    from hsi import abc_config
    cfg = POLICY.get('rewrite') or {}; limit = float(cfg.get('trunk_twist_deg', 45.)); psc = abc_config.load()['pose_scoring']
    vlm_pass = float(psc['vlm_pass_score']); vposer_pass = float(psc.get('vposer_pass_score', 60.))
    path = Path(best['path']) if best else Path(case.selected); score = (best or {}).get('pose_score') or baseline_score or {}
    vlm = (score.get('dimensions') or {}).get('vlm'); vposer = (score.get('dimensions') or {}).get('vposer')
    _, J = fk(model, dict(np.load(path, allow_pickle=True))); J = np.asarray(J).reshape(-1, 3)
    Jd = np.load(case.scene_dir / 'planned_motion.npz')['world_joints'][case.draft_frame - 1]
    def ang(u, v): u, v = u / np.linalg.norm(u), v / np.linalg.norm(v); return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))
    up, hips = ang(J[12] - J[0], Jd[12] - Jd[0]), ang(J[1] - J[2], Jd[1] - Jd[2])
    # four independent triggers
    twisted = max(up, hips) > limit; low = vlm is not None and vlm < vlm_pass
    both_low = bool(cfg.get('low_scores_trigger', True) and low and vposer is not None and vposer < vposer_pass)
    unified = (best or {}).get('unified') or (d0 or {}).get('unified') or {}
    limbs = {k: float(v.get('depth_cm', 0.)) for k, v in (unified.get('limbs') or {}).items()}
    worst = max(limbs.items(), key=lambda kv: kv[1], default=(None, 0.)); severe_cm = float(cfg.get('severe_penetration_cm', 8.))
    flipped = twisted and (low or not cfg.get('require_vlm_below_pass', True)); severe = worst[1] > severe_cm
    sc = (((best or {}).get('pose_score') or {}).get('raw') or {}).get('self_collision') or unified.get('self_collision') or \
         ((baseline_score or {}).get('raw') or {}).get('self_collision') or {}
    self_cm = float(sc.get('max_excess_depth_cm', 0.) or 0.); self_limit = float(cfg.get('severe_self_collision_cm', 5.)); self_severe = self_cm > self_limit
    # worst contact error = normal gap, plus the tangential offset of contacts that may not slide
    contact_limit = float(cfg.get('severe_contact_cm', 10.)); worst_contact = (None, 0.)
    for c in unified.get('contacts') or []:
        e = max(float(c.get('normal_gate_cm', c.get('normal_gap_cm', 0.)) or 0.), float(c.get('tangential_cm', 0.) or 0.) if float(c.get('tangential_tol_cm', 0.) or 0.) < contact_limit else 0.)
        if e > worst_contact[1]: worst_contact = (c.get('feature') or c.get('id'), e)
    contact_severe = worst_contact[1] > contact_limit
    # any limb bone axis still crossing the scan on the kept pose (pose_metric.limb_crossings: hits within 10 cm of a contact target of that
    # limb and on a joint centre are already excluded) -- no extra depth threshold judged on the pose the repair KEEPS: a search candidate
    # that does not rank better than the selected pose is not kept (kf104: the best candidate had no crossing, the kept selected pose still
    # crossed the ladder)
    kept_unified = unified
    if best and baseline_score and best.get('pose_score'):
        from hsi.pose_scoring import rank_key
        if not rank_key(best['pose_score']) < rank_key(baseline_score): kept_unified = (d0 or {}).get('unified') or unified
    crossings = [x for x in (kept_unified.get('limb_crossings') or []) if isinstance(x, dict)]
    crossing = bool(cfg.get('limb_crossing_trigger', True) and crossings)
    rewrite = flipped or both_low or severe or self_severe or contact_severe or crossing
    why = ([f"trunk turned {max(up, hips):.0f} deg (> {limit:.0f}) and VLM {vlm} < {vlm_pass:.0f}"] if flipped else []) + \
          ([f"VLM {vlm} < {vlm_pass:.0f} and VPoser {round(vposer, 1)} < {vposer_pass:.0f}"] if both_low else []) + \
          ([f"{worst[0]} still {worst[1]:.1f} cm inside the scene after the search (> {severe_cm:.0f})"] if severe else []) + \
          ([f"self collision still {self_cm:.1f} cm beyond the allowed overlap after the search (> {self_limit:.0f})"] if self_severe else []) + \
          ([f"{worst_contact[0]} contact still {worst_contact[1]:.1f} cm off after the search (> {contact_limit:.0f})"] if contact_severe else []) + \
          ([f"limb still passes through the scan after the search: " + ', '.join(sorted({f"{x.get('limb')} {x.get('bone')}" for x in crossings}))] if crossing else [])
    reason = ('; '.join(why) if rewrite else
              f"no rewrite: trunk turned {max(up, hips):.0f} deg (limit {limit:.0f}), VLM {vlm} (pass {vlm_pass:.0f}), VPoser {vposer if vposer is None else round(vposer, 1)} (pass {vposer_pass:.0f}), worst remaining penetration "
              f"{worst[1]:.1f} cm ({worst[0]}; limit {severe_cm:.0f}), self collision {self_cm:.1f} cm (limit {self_limit:.0f}), worst contact {worst_contact[1]:.1f} cm ({worst_contact[0]}; limit {contact_limit:.0f}), no limb crossing; keep the best existing candidate")
    return dict(rewrite=bool(rewrite), reason=reason, trunk_up_change_deg=round(up, 1), hip_axis_change_deg=round(hips, 1), vlm=vlm, vposer=vposer, vposer_pass_score=vposer_pass,
                flipped=bool(flipped), low_scores=both_low, severe_penetration=bool(severe), worst_limb=worst[0], worst_penetration_cm=round(worst[1], 2), severe_penetration_cm=severe_cm,
                severe_self_collision=bool(self_severe), self_collision_excess_cm=round(self_cm, 2), severe_self_collision_cm=self_limit,
                limb_crossing=crossing, limb_crossings=crossings,
                severe_contact=bool(contact_severe), worst_contact=worst_contact[0], worst_contact_cm=round(worst_contact[1], 2), severe_contact_cm=contact_limit,
                trunk_twist_limit_deg=limit, vlm_pass_score=vlm_pass, evaluated_pose=str(path), policy='policy.json rewrite')


def reuse_source(a, out):
    """settings of the duplicated keyframe's finished repair (--reuse-from): winning preset -> KEYFRAME_REUSE_PRESETS (tried first by
    search_policy.order); a chosen authored candidate -> its attempt's proposal.json (replaces the author call). Recorded in reuse.json."""
    src = getattr(a, 'reuse_from', None)
    if not src or not (Path(src)/'summary.json').exists(): return None
    s = read(Path(src)/'summary.json'); ch = (s.get('chosen') or {}).get('id') or ''; info = dict(source=str(src), duplicate_status=s.get('status'), chosen=ch)
    if ch.startswith('params_'):
        info['presets'] = [ch[len('params_'):].split('/')[0]]; os.environ['KEYFRAME_REUSE_PRESETS'] = ','.join(info['presets'])
    elif ch and s.get('status') in ('repaired', 'best_effort', 'failed_best_effort'):
        props = sorted(Path(src).glob('attempt_*/proposal.json'))
        if props: info['proposal'] = str(props[-1])
    dump(Path(out)/'reuse.json', info); print('REUSE_FROM', info, flush=True)
    return info


def main(a):
    if getattr(a, 'param_search', False): os.environ['ABC_UNIFIED_METRIC'] = '1'   # before the Diagnoser: unified gate + config replays
    if a.video_chain: case = VideoCase(a.video_chain, a.frame)
    elif (Path(a.stage_dir) / f'optimization/kf_{a.frame:04d}/optimized.npz').exists() and not a.source: case = Case(a.stage_dir, a.frame)
    else:   # a non-keyframe (or an explicit --source): FrameCase, inputs prepared by motion_tools.ops.Session
        from motion_tools.ops import Session
        src = json.loads(a.source) if a.source else {'draft': a.frame}
        out0 = Path(a.out or Path(a.stage_dir).resolve() / f'keyframe_repair/frame_{a.frame:04d}').resolve(); out0.mkdir(parents=True, exist_ok=False)
        S = Session(dict(stage_dir=a.stage_dir, out=str(out0 / 'frame_inputs')))
        f, pose = S.pose(dict(src, frame=a.frame) if 'pose' not in src and 'keyframe' not in src and 'draft' not in src else src, 'pose')
        if f != a.frame: raise ValueError(f'--source gives frame {f}, not --frame {a.frame}')
        case = FrameCase(a.stage_dir, a.frame, pose, out0 / 'frame_inputs', src); a.out = str(out0)
    # same agent as the one that authored this draft (agent_backend's record) unless WORKFLOW_AGENT is set explicitly
    if not os.environ.get('WORKFLOW_AGENT'):
        if not case.draft_agent: raise ValueError('no recorded draft author (authoring/*/model_calls/agent.json); set WORKFLOW_AGENT')
        os.environ['WORKFLOW_AGENT'] = case.draft_agent
    out = Path(a.out or case.default_out).resolve(); out.mkdir(parents=True, exist_ok=True)
    from . import search_policy
    search_mode = search_policy.resolve(getattr(a, 'search_mode', None))
    search_policy.record(out, search_mode)
    from .fit_candidates import sha
    identity=dict(selected=sha(case.selected),contacts=sha(case.contacts_path),source=getattr(a,'source',None),
                  keep_joints=getattr(a,'keep_joints',None),keep_root=getattr(a,'keep_root',False),
                  config=sha(ROOT/'hsi/abc_config.json'),policy=sha(Path(__file__).with_name('policy.json')),search_mode=search_mode)
    checkpoint=out/'resume_inputs.json'
    if checkpoint.exists() and read(checkpoint)!=identity: raise ValueError('Repair inputs changed; use a new repair directory')
    dump(checkpoint,identity)
    dump(out / 'inputs.json', dict(stage_dir=str(case.stage), frame=case.frame, selected=str(case.selected), contacts=str(case.contacts_path), hypothesis=str(case.hypothesis),
                                   gender=case.gender, agent=os.environ['WORKFLOW_AGENT'], draft_agent=case.draft_agent, model=str(case.model_path), scene=case.scene_mesh, policy=POLICY, started=time.strftime('%Y-%m-%d %H:%M:%S')))
    diag = Diagnoser(case); contacts0 = read(case.contacts_path)['contacts']; model = diag.model
    d0, V0 = diag(dict(np.load(case.selected, allow_pickle=True)), contacts0, 'selected', out); d0['failures'] = failures(d0, contacts0)
    dump(out / 'diagnosis_selected.json', d0)
    # with the param search, a passing geometry whose naturalness drift is triggered goes on to param_search, whose VLM verdict decides
    # (keep_vposer -> pass_no_repair below; revert_to_draft_joints -> revert variant + rejection ranking; needs_redraft -> re-authoring)
    shared_score = True   # draft, non-keyframe and video cases all use the shared score (video used the judge + 2 attempts before)
    nat_trig = bool(a.param_search and (shared_score or ((d0.get('unified') or {}).get('naturalness') or {}).get('triggered')))
    if not d0['failures'] and not a.author_only and not nat_trig:
        dump(out / 'summary.json', dict(status='pass_no_repair', diagnosis=d0)); print('PASS', case.frame); return
    for f in case.neighbours():   # evidence only -- a neighbour without optimized.npz (A/B/C preserved / unfinished) or outside the SDF crop is skipped
        p = case.neighbour_npz(f)
        if not p.exists(): d0.setdefault('neighbours_skipped', {})[f'kf_{f:04d}'] = 'no optimized.npz'; continue
        try: d0.setdefault('neighbouring_keyframes', {})[f'kf_{f:04d}'] = diag(dict(np.load(p, allow_pickle=True)), contacts0, f'kf{f}', out, vposer=False)[0]['joints_world']
        except Exception as e: d0.setdefault('neighbours_skipped', {})[f'kf_{f:04d}'] = drop_reason(e)
    try: ph = case.phase()
    except Exception as e: ph = {}; print(f'WARN planned phase unavailable: {type(e).__name__}: {e}', flush=True)   # case.json unreadable -> no phase, repair goes on
    d0['planned_phase'] = {k: ph.get(k) for k in ('phase', 'phase_name', 'posture', 'targets')}
    ev = out / 'evidence'; ev.mkdir(exist_ok=True); sheets = evidence_sheets(case, ev, model)
    pts = scene_points(case, V0)
    # (director tools): --hint = a request from the caller, given to the author like feedback
    feedback = dict(note='no previous attempt: request from the director', director_request=a.hint) if a.hint else None; history = []; chosen = None; all_valid = []
    baseline_score=None
    base_rank = rank(dict(zip(('n_failures', 'excess_cm'), score(d0, contacts0)[:2]), **soft(d0))); nat_verdict = None
    reuse = reuse_source(a, out)
    if a.param_search and not isinstance(case, FrameCase):
        # bounded A/B/C parameter search on the keyframe's own input first (param_search.py); a passing result ends the repair, otherwise
        # its best joins the fallback pool of the re-authoring.
        from . import param_search
        if a.reuse_verdict and Path(a.reuse_verdict).exists():   # the gate's naturalness verdict of this keyframe (director abc_keyframes -> gate_all): no second VLM call
            (out / 'param_search/naturalness_vlm').mkdir(parents=True, exist_ok=True); shutil.copy2(a.reuse_verdict, out / 'param_search/naturalness_vlm/verdict.json')
        cache=out/'param_search_result.json'
        ps=read(cache) if cache.exists() and read(cache).get('status') not in ('needs_score_retry','needs_search_retry') else param_search.search(case, out / 'param_search', diag=diag, d0=d0, sheets=sheets, search_mode=search_mode)
        dump(cache,ps)
        if ps['status'] == 'pass_no_search' and not d0['failures']:   # geometry passes and the naturalness VLM kept VPoser (no rejection): nothing to repair
            dump(out / 'summary.json', dict(status='pass_no_repair', diagnosis=d0, naturalness_vlm=((d0.get('unified') or {}).get('naturalness') or {}).get('vlm'), param_search=str(out / 'param_search/summary.json')))
            print('PASS', case.frame, 'naturalness kept', flush=True); return
        if ps['status'] in ('needs_score_retry','needs_search_retry'):
            dump(out/'summary.json',dict(status=ps['status'],frame=case.frame,error=ps.get('error'),param_search=str(out/'param_search/summary.json'),whole_redraft_allowed=False));return
        b = ps.get('best'); nat_verdict = ps.get('naturalness_vlm')
        base_rank = rank(dict(zip(('n_failures', 'excess_cm'), score(d0, contacts0)[:2]), **soft(d0)))
        if ps['status'] == 'repaired':
            shutil.copy2(b['path'], out / 'repaired.npz')
            from .fixed_contacts import evaluate as fixed_evaluate
            checked_v, checked_j = fk(model, dict(np.load(b['path'], allow_pickle=True)))
            fixed_report = fixed_evaluate(case, checked_v, read(b['contacts'])['contacts'] if b.get('contacts') else contacts0, checked_j, model.faces)
            quality_passed=not fixed_report or fixed_report['passed']
            dump(out / 'summary.json', dict(status='repaired_params' if quality_passed else 'best_effort', execution_status='completed',quality_passed=bool(quality_passed),continue_pipeline=True,
                 remaining_issues=[] if quality_passed else fixed_report.get('failures',[]),frame=case.frame, fixed_contacts=fixed_report, contact_pose_contacts=fixed_report if (fixed_report or {}).get('policy') == 'contact_pose_repair_v2' else None, chosen=dict(id='params_' + b['id'], path=b['path'], contacts=b.get('contacts') or str(case.contacts_path),contact_set='low_confidence' if b.get('contacts') else 'original', failures=b['failures'],
                 params=b['params'], flags=b['flags'],pose_score=b.get('pose_score')), param_search=str(out / 'param_search/summary.json'), selected_before=dict(failures=d0['failures'], rank=base_rank)))
            print('REPAIR repaired_params', b['id'], out, flush=True); return
        if b and not b['garbage']: all_valid.append(dict(id='params_' + b['id'], path=b['path'], contacts=b.get('contacts') or str(case.contacts_path), contact_set='low_confidence' if b.get('contacts') else 'original', variant=b['id'], stage=b.get('stage','C'),
                                                          n_failures=b['n_failures'], excess_cm=b['excess_cm'], soft_cm=b['soft_cm'], natural_rejected=b['natural_rejected'], failures=b['failures'], garbage=[], metrics={},pose_score=b.get('pose_score')))
        if shared_score and ps.get('pose_scores'):
            from hsi.pose_scoring import rank_key
            baseline_score=ps['pose_scores']['scores']['selected'];base_rank=rank_key(baseline_score)
        # a damaged best candidate leaves the pool; the rewrite gate below then judges the pose the repair falls back to (the selected one)
        if b and repair_damaged(b.get('pose_score'), baseline_score):
            all_valid = [c for c in all_valid if c['id'] != 'params_' + b['id']]
            dump(out / 'damaged_candidates.json', dict(params=[dict(id=b['id'], pose_score=(b.get('pose_score') or {}).get('dimensions'),
                 selected=(baseline_score or {}).get('dimensions'), reason='VLM and VPoser fell below their pass scores; reverting to the selected pose')]))
            print('REPAIR_DAMAGED', case.frame, b['id'], flush=True); b = None
    # One bounded keyframe redraft for every case.
    attempts = 1 if shared_score else MAX_ATTEMPTS
    if a.param_search and not a.author_only and not isinstance(case, (FrameCase, VideoCase)):
        gate = rewrite_gate(case, model, (b if b and not b['garbage'] else None) if 'b' in dir() else None, baseline_score, d0)
        dump(out / 'rewrite_gate.json', gate)
        if not gate['rewrite']: attempts = 0; print('REWRITE_SKIPPED', case.frame, gate['reason'], flush=True)
    for attempt in range(1, attempts + 1):
        ad = out / f'attempt_{attempt:02d}'; ad.mkdir(exist_ok=True); prop = None
        try:
            if attempt == 1 and not (ad/'proposal.json').exists() and (reuse or {}).get('proposal'):
                dump(ad/'proposal.json', read(reuse['proposal'])); dump(ad/'proposal_reused.json', dict(source=reuse['proposal'], duplicate_repair=reuse['source'],
                     note='redundant keyframe: the duplicated keyframe\'s chosen rewrite proposal replaces a new author call (same contacts, near-identical pose)'))
                print('REUSE_PROPOSAL', case.frame, reuse['proposal'], flush=True)
            prop = read(ad/'proposal.json') if (ad/'proposal.json').exists() else agents.author(ad / 'author', case, d0, sheets + (feedback or {}).get('_sheets', []), pts, {k: v for k, v in (feedback or {}).items() if k != '_sheets'} or None)
            dump(ad / 'proposal.json', prop)
            init=ad/'candidate_0000/initial.npz'
            if not init.exists(): init = stages.realize_proposal(case, ad, prop)
            # Authored position guides do not certify the realized local rotations.
            # Start with the true latent fit; restoration is an explicit tool option.
            keep = [j for j in (a.keep_joints or '').split(',') if j]
            nat=ad/'natural.npz'
            if not (nat.exists() and (ad/'naturalize/report.json').exists()):
                nat = stages.naturalize(case, ad, init, keep, model, keep_root=getattr(a, 'keep_root', False))
            keep = read(ad / 'naturalize/report.json')['keep_joints']
        except Exception as e:
            # the author call failing, or a proposal that cannot be realized (author_pose_reinitialization 'Expected one contact for
            # binding' / 'Nonfinite initialization', the VPoser keep-joints fit) costs this attempt only: recorded, the error goes to the
            # author as feedback, the next attempt / the fallback pool (param search best) decide
            err = f'{type(e).__name__}: {str(e)[-300:]}'; dump(ad / 'FAILED.json', dict(stage='author' if prop is None else 'realize/naturalize', error=repr(e)))
            verdict = dict(choice=None, accepted=False, reason=f'attempt failed before A/B/C: {err}', remaining_issues='', feedback_for_author=f'Your previous proposal could not be realized ({err}); author a different initialization.')
            dump(ad / 'verdict.json', verdict); history.append(dict(attempt=attempt, proposal=str(ad / 'proposal.json') if prop else None, b_params=(prop or {}).get('b_params'), top=[], verdict=verdict, discarded=[], error=err))
            if prop: feedback = dict(previous_proposal=prop, candidates=[], judge=verdict, _sheets=[])
            print('ATTEMPT FAILED', attempt, err, flush=True); continue
        if a.author_only:   # (director tool redraft_keyframe): re-drafted pose + ONE A/B/C pass that keeps the key joints, no judge
            redraft(a, case, out, ad, prop, keep, nat, d0, diag, contacts0, model); return
        # Same numerical Director choice as the original first fit, before ANY
        # ABC search on this repair initialization. No extra latent solve or VLM.
        from .fit_candidates import prepare as prepare_fits
        try:
            fit_report=ad/'naturalize/fit_regression.json'
            if not fit_report.exists() or read(fit_report).get('status')!='completed':
                from hsi.vposer_fit_diagnostics import inspect
                inspect(init,nat,model,case.scene_mesh,case.scene_sdf,case.contacts_path,fit_report,floor_z=case.floor_z)
            prepared=prepare_fits(init,nat,fit_report,dict(frame=case.frame,phase=ph,authored_proposal=prop),
                                  case.model_path,case.gender,ad/'fit_candidates',source_candidate=True,
                                  # arm polish of the fixed fit -- draft keyframes only (a VideoCase frame is a video frame, not a plan
                                  # keyframe)
                                  hypothesis=case.hypothesis if type(case).__name__ in ('Case','FrameCase') else None)
            fits={c['id']:c for c in prepared['candidates']}
        except Exception as e:
            dump(out/'summary.json',dict(status='needs_fit_candidate_retry',frame=case.frame,error=str(e),
                 whole_draft_retry_allowed=False,fit_candidates=str(ad/'fit_candidates')));return
        cands, runs = [], []
        bp = prop['b_params']
        # Default B variants stay free; freezing is a separate explicit choice.
        variants = {v: ([], x) for v, x in stages.VARIANTS.items()}
        variants['agent'] = (bp['freeze_joints'], stages.agent_flags(bp))
        if unified(): variants, notes = config_variants(prop, bp); dump(ad / 'b_variants.json', dict(variants=variants, agent_clamp_notes=notes))
        sets = stages.contact_sets(case, ad, prop)
        from hsi.compute_pool import parallelism
        from .fit_candidates import search_fits
        if search_mode == 'efficient':
            from .efficient_search import repair as efficient_repair
            try: cands, dropped = efficient_repair(case,prepared,sets,variants,ad,diag,d0,attempt)
            except Exception as e:
                dump(out/'summary.json',dict(status='needs_search_retry',frame=case.frame,error=str(e),whole_draft_retry_allowed=False));return
        else:
            done,errors=search_fits(case,prepared,sets,variants,ad,parallelism(case,'param',6))
            if errors:
                dump(out/'summary.json',dict(status='needs_fit_candidate_retry',frame=case.frame,
                     error='Candidate ABC execution incomplete: '+json.dumps(errors),whole_draft_retry_allowed=False));return
            natp = {f:np.asarray(np.load(candidate['path'],allow_pickle=True)['body_pose']).reshape(21,3) for f,candidate in fits.items()}
            selection_runs = [(c,v,{'C':outs['C']} if 'C' in outs else {'B':outs['B']} if 'B' in outs else {},cp) for c,v,outs,cp in done] if shared_score else done
            cands, dropped = collect(diag, case, attempt, selection_runs, None if shared_score else nat_verdict, natp, ad)
        if dropped: dump(ad / 'candidates_dropped.json', dropped)
        for name, p in (('initialization', init), ('natural', nat)):   # evidence onlya failure here (pose outside the SDF crop) never ends the repair
            try: res, _ = diag(dict(np.load(p, allow_pickle=True)), contacts0, f'a{attempt}_{name}', ad, vposer=True); dump(ad / f'diagnosis_{name}.json', res)
            except Exception as e: dump(ad / f'diagnosis_{name}.json', dict(error=drop_reason(e)))
        cands.sort(key=rank); dump(ad / 'candidates.json', cands)
        valid = [c for c in cands if not c['garbage']]; all_valid += valid
        if not valid:
            verdict = dict(choice=None, accepted=False, reason='every candidate was discarded as degenerate (policy garbage rules)' + (' or could not be diagnosed' if dropped else ''), remaining_issues='',
                           feedback_for_author='All optimized candidates were degenerate: ' + '; '.join(f"{c['id']}: {c['garbage']}" for c in cands[:6])
                           + ('; not diagnosable: ' + '; '.join(f"{x['id']}: {x['reason']}" for x in dropped[:6]) if dropped else ''))
            sh = {}; top = []
        elif shared_score:
            from .scoring import evaluate
            from hsi.pose_scoring import rank_key
            scored=evaluate(case,[dict(id=c['id'],path=c['path'],contacts=c['contacts'],metrics=c['metrics']) for c in valid]+
                            [dict(id='selected',path=str(case.selected),metrics=d0)],model,ad/'scores')
            if not scored['complete']:
                dump(out/'summary.json',dict(status='needs_score_retry',frame=case.frame,error=scored['error'],scores=str(ad/'scores/scores.json'),whole_redraft_allowed=False));return
            baseline_score=scored['scores']['selected'];base_rank=rank_key(baseline_score)
            for c in valid:c['pose_score']=scored['scores'][c['id']]
            valid.sort(key=rank);top=valid[:JUDGE_TOP];pick=top[0];sh={}
            accepted=bool(pick['pose_score']['passed'] and rank(pick)<=base_rank)
            verdict=dict(choice=pick['id'] if accepted else None,accepted=accepted,
                reason='Shared penetration/contact/VPoser/VLM score',remaining_issues='; '.join(pick['failures']+pick['pose_score']['raw']['vlm']['issues']),feedback_for_author='')
            if accepted:chosen=pick
            dump(ad/'candidates.json',cands)
        else:
            top = valid[:JUDGE_TOP]; rd = ad / 'renders'; rd.mkdir()
            sh = render(case, rd, {c['id']: save_render_npz(model, c['path'], rd / f"{c['id']}.npz") for c in top})
            verdict = agents.judge(ad / 'judge', phase_name(case), [dict(id=c['id'], contact_set=c['contact_set'], stage=c['stage'], variant=c['variant'],
                                   failures=c['failures'], metrics=c['metrics']) for c in top], [sh[c['id']] for c in top], case=case)
            # fallback guard: an accepted choice must not rank worse than the selected keyframe it replaces
            if verdict['accepted']:
                pick = next(c for c in cands if c['id'] == verdict['choice'])
                if rank(pick) > base_rank: verdict = dict(verdict, accepted=False, overridden=f'judge choice ranks worse than the selected keyframe {base_rank}')
                else: chosen = pick
        dump(ad / 'verdict.json', verdict); history.append(dict(attempt=attempt, proposal=str(ad / 'proposal.json'), b_params=bp, top=[c['id'] for c in top], verdict=verdict,
                                                              discarded=[c['id'] for c in cands if c['garbage']], undiagnosed=[x['id'] for x in dropped]))
        if chosen: break
        feedback = dict(previous_proposal=prop, candidates=[{k: c[k] for k in ('id', 'contact_set', 'variant', 'stage', 'failures', 'garbage', 'metrics')} for c in (top or cands[:JUDGE_TOP])],
                        judge=verdict, _sheets=[sh[c['id']] for c in top[:2] if c['id'] in sh])
    if a.author_only:   # every re-draft attempt failed before a pose existed (author / realization): recorded, no pose to return
        dump(out / 'summary.json', dict(status='failed', frame=case.frame, attempts=history)); raise RuntimeError('redraft: every attempt failed: ' + '; '.join(str(h.get('error')) for h in history))
    selection={}
    if shared_score:
        from .scoring import evaluate
        from hsi.pose_scoring import select_best
        if baseline_score is None:
            scored=evaluate(case,[dict(id='selected',path=str(case.selected),metrics=d0)],model,out/'selection_scores')
            baseline_score=scored['scores']['selected']
            if not scored['complete']:
                dump(out/'summary.json',dict(status='needs_score_retry',frame=case.frame,error=scored['error'],whole_redraft_allowed=False));return
        original=dict(id='selected',path=str(case.selected),contacts=str(case.contacts_path),contact_set='original',failures=d0['failures'],pose_score=baseline_score)
        # the authored draft pose is one more candidate
        from .common import draft_pose
        dp=draft_pose(case,out/'draft_candidate')
        if dp is not None and not any(c['id']=='draft' for c in all_valid):
            dd,_=diag(dict(np.load(dp,allow_pickle=True)),contacts0,'draft',out/'draft_candidate');dd['failures']=failures(dd,contacts0)
            ds=evaluate(case,[dict(id='draft',path=str(dp),metrics=dd)],model,out/'draft_candidate/scores')
            if ds['complete']:all_valid.append(dict(id='draft',path=str(dp),contacts=str(case.contacts_path),contact_set='original',variant='draft',stage='draft',
                                                     failures=dd['failures'],garbage=[],metrics=dd,pose_score=ds['scores']['draft']))
            else:dump(out/'draft_candidate/score_incomplete.json',dict(error=ds.get('error')))
        damaged=[c['id'] for c in all_valid if repair_damaged(c.get('pose_score'),baseline_score)]   # revert instead of a damaged repair
        if damaged:dump(out/'damaged_candidates.json',dict(final=damaged,selected=(baseline_score or {}).get('dimensions')))
        # a candidate whose head (chest->head) rotated > NECK_TWIST_MAX_DEG against the input pose is damaged too
        twisted={c['id']:round(head_twist_deg(c['path'],case.selected),1) for c in all_valid if c['id'] not in damaged and c['id']!='draft' and c.get('path')}
        twisted={k:v for k,v in twisted.items() if v>NECK_TWIST_MAX_DEG}
        if twisted:damaged=damaged+list(twisted);dump(out/'neck_twisted_candidates.json',dict(limit_deg=NECK_TWIST_MAX_DEG,twist_deg=twisted))
        chosen,selection=select_best([original,*[c for c in all_valid if c['id'] not in damaged]]);status=selection['status']
    elif chosen: status = 'repaired'
    else:
        best = min(all_valid, key=rank) if all_valid else None
        # never output something worse than the input: keep the selected keyframe unless a valid candidate strictly beats it
        if best is not None and rank(best) < base_rank: chosen, status = best, 'failed_best_effort'
        else: chosen, status = dict(id='selected', path=str(case.selected), contact_set='original', failures=d0['failures']), 'kept_original'
    shutil.copy2(chosen['path'], out / 'repaired.npz')
    summary = dict(selection,status=status, frame=case.frame, chosen=chosen, attempts=history, selected_before=dict(failures=d0['failures'], rank=base_rank, scene_in_body_max_cm=d0['scene_in_body_max_cm'],
                   contact_error_cm=d0['contact_error_cm']), contact_revision_used=chosen['contact_set'] == 'revised')
    from .fixed_contacts import evaluate as fixed_evaluate
    checked_v, checked_j = fk(model, dict(np.load(chosen['path'], allow_pickle=True)))
    summary['fixed_contacts'] = fixed_evaluate(case, checked_v, read(chosen.get('contacts') or case.contacts_path)['contacts'], checked_j, model.faces)
    if (summary['fixed_contacts'] or {}).get('policy') == 'contact_pose_repair_v2': summary['contact_pose_contacts'] = summary['fixed_contacts']
    if summary['fixed_contacts'] and not summary['fixed_contacts']['passed'] and status == 'repaired':
        status = summary['status'] = 'best_effort' if shared_score else 'failed_best_effort'
        if shared_score:
            summary['quality_passed']=False
            summary['remaining_issues']+=summary['fixed_contacts'].get('failures',[])
    dump(out / 'summary.json', summary)
    remaining=summary.get('remaining_issues',chosen['failures'])
    lines = [f'# Keyframe repair kf {case.frame}: {status}', '', f"Chosen: `{chosen['id']}` ({chosen['path']})", '',
             f"Before: {', '.join(d0['failures'])}", f"After: {', '.join(remaining) or 'all criteria pass'}", '']
    for h in history:
        lines += [f"## Attempt {h['attempt']}", f"- author B variant: {json.dumps(h['b_params'])}", f"- discarded as degenerate: {h['discarded'] or 'none'}",
                  f"- judge: {h['verdict']['reason']}", f"- remaining: {h['verdict']['remaining_issues']}", '']
    if summary['contact_revision_used']: lines += ['**The chosen candidate uses author-revised contact targets (contacts_revised.json); review before adopting.**']
    (out / 'report.md').write_text('\n'.join(lines) + '\n'); print('REPAIR', status, chosen['id'], out, flush=True)


if __name__ == '__main__':
    hsi_paths.require_compute()
    p = argparse.ArgumentParser(); p.add_argument('--stage-dir'); p.add_argument('--video-chain', help='video chain dir: --frame is then the video frame (abc/vf_XXXX)'); p.add_argument('--frame', type=int, required=True); p.add_argument('--out')
    p.add_argument('--author-only', action='store_true', help='stop after the re-drafted pose (author -> FK/IK -> VPoser keep-joints); no A/B/C')
    p.add_argument('--hint', help='request passed to the author (director)')
    p.add_argument('--source', help='pose SOURCE JSON for a non-keyframe, e.g. {"motion": npz} (frame = --frame) or {"draft": f}; default the draft at --frame')
    p.add_argument('--no-optimize', action='store_true', help='--author-only without the A/B/C pass (debug)')
    p.add_argument('--param-search', action='store_true', help='bounded A/B/C parameter search (param_search.py, abc_config.json) before re-authoring; implies ABC_UNIFIED_METRIC=1')
    p.add_argument('--search-mode', choices=('efficient','high'), help='Default efficient: at least two parallel presets per batch; high: all existing presets')
    p.add_argument('--keep-joints', help='Explicit local rotations / groups to restore after fitting; default: none. Does not freeze B/C.')
    p.add_argument('--keep-root', action='store_true', help='Explicitly restore the authored root after fitting; default: use the fitted root')
    p.add_argument('--reuse-from', help='repair dir (summary.json) of the keyframe this REDUNDANT keyframe duplicates (select_keyframes_contact '
                   'redundant): its winning parameter preset is tried first, and its chosen rewrite proposal replaces a new author call')
    p.add_argument('--reuse-verdict', help='naturalness_vlm/verdict.json of this keyframe from the gate (director gate_all); reused by --param-search instead of a second VLM call')
    main(p.parse_args())
