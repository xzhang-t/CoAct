"""Bounded A/B/C parameter search for one keyframe that fails the unified gate. No hand-tuning: every number comes from hsi/abc_config.json.
  0 diagnose the selected keyframe with the unified metric (align3d/pose_metric.py); stop if it passes
  1 variants = config safe_variants (always) + 1-2 model-proposed variants inside config search_space (agents.param_author; clamped, recorded)
  2 A/B/C on the keyframe's OWN input and contacts: its recorded A/B commands with the config defaults (stages.config_command) + the variant
    flags; one A per distinct A setting, then independent B/C per variant (6 workers by default, bounded by the shared compute pool)
  3 unified metric on every C output; degenerate ones dropped (run.garbage); rank by pose_metric.rank_key
  4 the judge (model call) decides ONLY when 2+ top candidates are close (metric.close); otherwise the top-ranked one is taken
  5 a candidate replaces the selected keyframe only if it ranks strictly better; else kept_original
Writes <out>/{summary.json, candidates.json, best.npz (when better)}; never touches the case.
  scripts/exec.sh bash hsi/keyframe_repair/run.sh ... --param-search (inside keyframe_repair.run, before re-authoring) or
  scripts/exec.sh bash hsi/keyframe_repair/param_search.sh <stage dir> <frame> <out> [--no-agent] [--video-chain <chain>]
"""
import hsi_paths
import argparse, os, shutil, time
from pathlib import Path
import numpy as np
os.environ['ABC_UNIFIED_METRIC'] = '1'   # this tool is the unified-metric search by definition
from .common import ROOT, BODY_JOINTS, Case, VideoCase, Diagnoser, read, dump, failures, phase_name
from . import agents, stages, naturalness
import abc_config, pose_metric
from hsi.compute_pool import pipeline


def diagnose_outputs(diag, case, contacts, vlm, variants, done, a_out, groups, inp, out, *, diagnostic_stages=True):
    """unified diagnosis of every variant's C output (+ its
    B / A for the table); a variant whose output cannot be diagnosed (pose outside the SDF crop: align3d/scene_sdf.py query ValueError;
    missing file) is dropped with its reason, the others are kept. Returns (candidate rows, {variant: A/B diagnoses}, {variant: reason})."""
    from .run import drop_reason
    cands, diag_ab, dropped = [], {}, {}
    for name, o in done.items():
        if not o: continue
        try:
            final=o.get('C',o['B'])
            res, _ = diag(dict(np.load(final, allow_pickle=True)), contacts, f'{name}_final', out); naturalness.apply(res, vlm, case, final)
            natp = np.asarray(np.load(variants[name].get('input', inp), allow_pickle=True)['body_pose']).reshape(21, 3)
            cands.append(dict(_row(name, variants[name], final, res, natp),stage='C' if 'C' in o else 'B'))
        except Exception as e: dropped[name] = drop_reason(e); print('DROP', name, dropped[name], flush=True); continue
        if not diagnostic_stages: continue
        try:
            rb, _ = diag(dict(np.load(o['B'], allow_pickle=True)), contacts, f'{name}_B', out, vposer=False)
            diag_ab[name] = dict(B=dict(rank=list(pose_metric.rank_key(rb['unified'])), failures=rb['unified']['gate']['failures']))
        except Exception as e: diag_ab[name] = dict(B=dict(error=drop_reason(e)))   # table only
    for fa, p in a_out.items():
        if p is None: continue
        try: ra, _ = diag(dict(np.load(p, allow_pickle=True)), contacts, 'A', out, vposer=False); row = dict(rank=list(pose_metric.rank_key(ra['unified'])), failures=ra['unified']['gate']['failures'])
        except Exception as e: row = dict(error=drop_reason(e))   # table only
        for n in groups[fa]: diag_ab.setdefault(n, {})['A'] = row
    return cands, diag_ab, dropped


def _row(name, v, path, res, natp):
    from .run import garbage
    z = dict(np.load(path, allow_pickle=True)); u = res['unified']; g = garbage(res, z, natp)
    return dict(id=name, path=str(path), source=v.get('source'), params={k: v.get(k) for k in ('A', 'B')}, flags=v.get('flags'), clamp_notes=v.get('clamp_notes', []),
                rationale=v.get('rationale'), rank=list(pose_metric.rank_key(u)), natural_rejected=bool(u['gate'].get('natural_rejected')), n_failures=u['gate']['n_failures'], excess_cm=u['gate']['excess_cm'], soft_cm=u['gate']['soft_cm'],
                failures=u['gate']['failures'], garbage=g, unified=u, legacy=dict(scene_in_body_max_cm=res['scene_in_body_max_cm'], contact_error_cm=res['contact_error_cm']))


def input_signature(case, pose, contacts):
    """Content identity for local stage retries, including scene and solver inputs."""
    import hashlib
    files = [Path(pose), Path(contacts), abc_config.path() or abc_config.DEFAULT]
    files += [case.kf/n for n in ('stage_A_command.json','stage_B_command.json','post_b_request.json')]
    for name in ('scene_mesh','scene_sdf','model_path'):
        value = getattr(case, name, None)
        if value: files.append(Path(value))
    files += list((ROOT/'align3d').glob('*.py')) + list(Path(__file__).parent.glob('*.py'))
    files += list((case.kf.parent/'source_snapshot').glob('*.py'))
    files += [ROOT/'hsi'/n for n in ('stageab_settings.py','post_b_vposer.py')]
    result = {'environment':{k:os.environ.get(k) for k in ('ABC_CONFIG','ABC_UNIFIED_METRIC','SUPPORT_REGION_ALLOW_CM','PLAN_CONTACT_LOCKS','SCENE_COLLISION_DEVICE')}}
    for p in files:
        # Large immutable assets are identified by path/stat; pose/contact/code
        # files use content hashes. No cross-run cache is inferred from this.
        if p.is_file() and p.name == 'abc_config.json':   # semantic content, documentation fields do not count
            result[str(p.resolve())] = abc_config.semantic_sha256(p)
        elif p.is_file() and p.stat().st_size < 16_000_000:
            result[str(p.resolve())] = hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.exists():
            s = p.stat(); result[str(p.resolve())] = [s.st_size, s.st_mtime_ns]
        else: result[str(p.resolve())] = None
    return result


def search(case, out, diag=None, d0=None, agent=None, n_agent=None, sheets=None, search_mode=None):
    from . import search_policy
    mode = search_policy.resolve(search_mode)
    search_policy.record(out, mode)
    if mode == 'high':
        result = search_high(case, out, diag, d0, agent, n_agent, sheets)
    else:
        if agent or n_agent:
            raise ValueError('Explicit parameter-author variants require --search-mode high')
        from .efficient_search import parameters
        try: result = parameters(case, out, diag or Diagnoser(case), d0)
        except Exception as e:
            result = dict(status='needs_search_retry', error=str(e), whole_draft_retry_allowed=False)
    result['search_mode'] = mode
    dump(Path(out)/'summary.json', result)
    return result


def search_high(case, out, diag=None, d0=None, agent=None, n_agent=None, sheets=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    conf = abc_config.load(abc_config.path() or abc_config.DEFAULT); M = conf['metric']; sel = conf['selection']
    shared_score = True   # draft, non-keyframe and video cases
    agent = not shared_score if agent is None else agent
    n_agent = sel['max_agent_variants'] if n_agent is None else n_agent
    diag = diag or Diagnoser(case); contacts = read(case.contacts_path)['contacts']
    if d0 is None or 'unified' not in d0:
        d0, _ = diag(dict(np.load(case.selected, allow_pickle=True)), contacts, 'selected', out); d0['failures'] = failures(d0, contacts)
    # drift over threshold -> one naturalness VLM look; its verdict ranks candidates
    warnings = []
    try: vlm = None   # score_poses is the ONLY VLM; the separate naturalness VLM (naturalness.check / agents.natural_check) is retired
    except Exception as e:   # the VLM look failing (transport, render) leaves naturalness undecided; the geometry decides
        vlm = None; warnings.append(f'naturalness VLM check failed: {type(e).__name__}: {str(e)[-300:]}'); print('WARN', warnings[-1], flush=True)
    naturalness.apply(d0, vlm, case, case.selected)
    dump(out / 'diagnosis_selected.json', d0); base = list(pose_metric.rank_key(d0['unified']))
    info = dict(frame=case.frame, kf=str(case.kf), config=str(abc_config.path() or abc_config.DEFAULT), config_sha256=abc_config.sha256(abc_config.path()), selected_rank=base,
                selected_failures=d0['unified']['gate']['failures'], naturalness=d0['unified'].get('naturalness'), started=time.strftime('%Y-%m-%d %H:%M:%S'), warnings=warnings)
    if vlm and vlm['verdict'] == 'needs_redraft':
        dump(out / 'summary.json', dict(info, status='needs_redraft', naturalness_vlm=vlm)); print('NEEDS_REDRAFT', case.frame, vlm['reason'], flush=True)
        return dict(info, status='needs_redraft', naturalness_vlm=vlm)
    if d0['unified']['gate']['passed'] and not d0['unified']['gate'].get('natural_rejected'):
        passed=True
        if shared_score:
            from .scoring import evaluate
            initial=evaluate(case,[dict(id='selected',path=str(case.selected),metrics=d0)],diag.model,out/'initial_score')
            info['selected_score']=initial['scores']['selected'];passed=info['selected_score']['passed']
            if not initial['complete']:
                summary=dict(info,status='needs_score_retry',error=initial['error']);dump(out/'summary.json',summary);return summary
        if passed:
            dump(out / 'summary.json', dict(info, status='pass_no_search')); print('PASS', case.frame, flush=True); return dict(info,status='pass_no_search')
    safe = abc_config.safe_variants(conf, repair=False); variants = {}
    crossing = bool(((d0 or {}).get('unified') or {}).get('limb_crossings'))   # crossing presets only for a limb crossing
    for k, v in safe.items():
        if v.get('crossing_only') and not crossing: continue
        cv, notes = abc_config.clamp_variant(v, conf, BODY_JOINTS); variants[k] = dict(source='safe', A=cv['A'], B=cv['B'], clamp_notes=notes, rationale=v.get('why'))
    if agent and n_agent > 0:
        if sheets is None:
            from .run import render, save_render_npz
            ev = out / 'evidence'; ev.mkdir(exist_ok=True); sheets = [render(case, ev, {'selected': save_render_npz(diag.model, case.selected, ev / 'selected.npz')})['selected']]
        prop = agents.param_author(out / 'author', case, d0, sheets, conf, safe, n_agent)
        for i, pv in enumerate(prop['variants']):
            cv, notes = abc_config.clamp_variant(pv, conf, BODY_JOINTS)
            variants[f'agent{i + 1}'] = dict(source='agent', name=pv.get('name'), A=cv['A'], B=cv['B'], clamp_notes=notes, rationale=pv['rationale'])
        info['author_diagnosis'] = prop['diagnosis']
    cmdA = read(case.kf / 'stage_A_command.json'); inp = Path(cmdA[cmdA.index('--input_npz') + 1])
    if vlm and vlm['verdict'] == 'revert_to_draft_joints':   # the VLM's joints take the draft's local rotations and stay fixed in B
        try:
            rp, chk = naturalness.revert_input(case, inp, vlm['joints'], out / 'revert_input.npz', diag.model)
            variants['revert_draft_joints'] = dict(source='vlm', A={}, B={'freeze_joints': list(vlm['joints'])}, input=str(rp), revert_check_deg=chk, rationale=vlm['reason'])
        except Exception as e:   # a draft without the needed planned_motion keys / input keys drops only this variant (warning), not the search
            warnings.append(f'revert_draft_joints variant dropped: {type(e).__name__}: {str(e)[-300:]}'); print('WARN', warnings[-1], flush=True)
    groups = {}
    for name, v in variants.items():
        fa, fb, fz = abc_config.variant_flags(v, ()); v['flags'] = dict(A=fa, B=fb, freeze_joints=fz); groups.setdefault((tuple(fa), v.get('input', str(inp))), []).append(name)
    dump(out / 'variants.json', variants)
    a_out = {}
    def runA(item):
        i, (fa, src) = item; d = out / f'A_{i}'
        try: return (fa, src), stages.stage_a(case, d, Path(src), case.contacts_path, list(fa))
        except Exception as e: dump(d / 'FAILED.json', dict(error=repr(e))); return (fa, src), None   # any error of this A group (config_command / replay), not only the optimizer exit
    from hsi.compute_pool import parallelism
    workers=parallelism(case,'param',6)
    def runBC(name,a):
        v = variants[name]
        if a is None: return name, None
        try: return name, stages.stage_bc(case, out / name, a, case.contacts_path, v['flags']['freeze_joints'], v['flags']['B'])
        except Exception as e: dump(out / name / 'FAILED.json', dict(error=repr(e))); return name, None   # any error of this variant (post_b_request read, extra-flag removal), not only the optimizer exit
    # One shared A per distinct setting. Each B/C starts as soon as its own A
    # completes; unrelated A groups are not a barrier. Every stage is a separate
    # Python process, bounded across hypotheses by the holder-slot pool.
    key_for=lambda name:(tuple(variants[name]['flags']['A']),variants[name].get('input',str(inp)))
    a_out,done=pipeline(groups,list(variants),key_for,runA,runBC,workers)
    cands, diag_ab, dropped = diagnose_outputs(diag, case, contacts, vlm, variants, done, a_out, groups, inp, out)   # undiagnosable outputs dropped, not the search
    if dropped: dump(out / 'candidates_dropped.json', dropped)
    for c in cands: c['stages_A_B'] = diag_ab.get(c['id'])
    cands.sort(key=lambda c: tuple(c['rank'])); dump(out / 'candidates.json', cands)
    valid = [c for c in cands if not c['garbage']]
    verdict = None
    if shared_score and valid:
        from .scoring import evaluate
        from hsi.pose_scoring import rank_key as score_rank
        rows=[dict(id=c['id'],path=c['path'],metrics=c['unified']) for c in valid]
        rows.append(dict(id='selected',path=str(case.selected),metrics=d0))
        scored=evaluate(case,rows,diag.model,out/'scores')
        info['pose_scores']=scored
        if not scored['complete']:
            summary=dict(info,status='needs_score_retry',error=scored['error']);dump(out/'summary.json',summary);return summary
        base=score_rank(scored['scores']['selected']);info['selected_rank']=list(base)
        for c in valid:
            c['pose_score']=scored['scores'][c['id']];c['rank']=list(score_rank(c['pose_score']))
        valid.sort(key=lambda c:tuple(c['rank']));best=valid[0];how='shared penetration/contact/VPoser/VLM score'
    elif not valid: best, how = None, 'no usable candidate' + (f'; not diagnosable: {dropped}' if dropped else '')
    else:
        close = [c for c in valid[:sel['judge_top']] if pose_metric.close(c['unified'], valid[0]['unified'], M)]
        best, how = valid[0], f"top-ranked (rank {valid[0]['rank']}); no other candidate within metric.close"
        if len(close) > 1:
            from .run import render, save_render_npz
            rd = out / 'renders'; rd.mkdir(exist_ok=True)
            sh = render(case, rd, {c['id']: save_render_npz(diag.model, c['path'], rd / f"{c['id']}.npz") for c in close})
            verdict = agents.judge(out / 'judge', phase_name(case), [dict(id=c['id'], stage=c.get('stage','C'), variant=c['id'], contact_set='original', failures=c['failures'],
                                   metrics=dict(unified={k: c['unified'][k] for k in ('limbs', 'contacts', 'depth_max_cm', 'depth_raw_max_cm', 'feet_below_floor_cm')},
                                                vposer_mean_joint_deg=c['unified'].get('vposer_mean_joint_deg'))) for c in close], [sh[c['id']] for c in close])
            if verdict['accepted']: best = next(c for c in close if c['id'] == verdict['choice']); how = f"judge among close {[c['id'] for c in close]}: {verdict['reason']}"
            else: how = f"judge rejected the close set {[c['id'] for c in close]}; top-ranked kept by the metric"
    better = best is not None and tuple(best['rank']) < tuple(base)
    status = ('repaired' if best['n_failures'] == 0 else 'improved') if better else 'kept_original'   # better implies best is not None
    if better: shutil.copy2(best['path'], out / 'best.npz')
    if better and best['n_failures'] == 0 and best.get('natural_rejected'): status = 'improved'
    if better and shared_score and not best['pose_score']['passed']: status = 'improved'
    summ = dict(info, status=status, naturalness_vlm=vlm, chosen=None if best is None else dict(id=best['id'], params=best['params'], flags=best['flags'], source=best['source'], rank=best['rank'],
                failures=best['failures'], path=str(out / 'best.npz') if better else None), how=how, judge=verdict,
                table=[dict(id=c['id'], source=c['source'], params=c['params'], rank=c['rank'], failures=len(c['failures']), garbage=c['garbage'], natural_rejected=c['natural_rejected'],
                            depth_max_cm=c['unified']['depth_max_cm'], depth_raw_max_cm=c['unified']['depth_raw_max_cm'],
                            limbs={k: v['depth_cm'] for k, v in c['unified']['limbs'].items() if v['depth_cm'] > 0},
                            contacts={r['feature']: [r['normal_gap_cm'], r['tangential_cm']] for r in c['unified']['contacts']},
                            vposer_mean_joint_deg=c['unified'].get('vposer_mean_joint_deg')) for c in cands],
                dropped=dropped, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    dump(out / 'summary.json', summ); print('PARAM_SEARCH', case.frame, status, summ['chosen'] and summ['chosen']['id'], how, flush=True)
    return dict(summ, best=best)


if __name__ == '__main__':
    hsi_paths.require_compute()
    p = argparse.ArgumentParser(); p.add_argument('--stage-dir'); p.add_argument('--video-chain'); p.add_argument('--frame', type=int, required=True); p.add_argument('--out', required=True)
    p.add_argument('--no-agent', action='store_true', help='safe variants only (no model call)'); p.add_argument('--agent-variants', type=int)
    p.add_argument('--search-mode', choices=('efficient','high'), help='Default efficient: batches of at least two; high: exhaustive presets')
    p.add_argument('--reuse-verdict', help='naturalness_vlm/verdict.json of an earlier run of this keyframe (no second VLM call)')
    a = p.parse_args(); case = VideoCase(a.video_chain, a.frame) if a.video_chain else Case(a.stage_dir, a.frame)
    if not os.environ.get('WORKFLOW_AGENT'):
        if not case.draft_agent: raise ValueError('no recorded draft author; set WORKFLOW_AGENT')
        os.environ['WORKFLOW_AGENT'] = case.draft_agent
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    if a.reuse_verdict:   # a recorded naturalness verdict of the same keyframe (the 1-call cap holds across reruns)
        (out / 'naturalness_vlm').mkdir(); shutil.copy2(a.reuse_verdict, out / 'naturalness_vlm/verdict.json')
    search(case, out, agent=False if a.no_agent else True if a.agent_variants is not None else None, n_agent=a.agent_variants, search_mode=a.search_mode)
