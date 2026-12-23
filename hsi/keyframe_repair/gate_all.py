"""Gate EVERY draft keyframe with the same Case + Diagnoser + failures as repair.
its only model call is the shared score_poses VLM (one per pose, cached in the stage's pose_score_cache and reused by repair). Each frame runs in
an isolated worker; completed rows are checkpointed for identical inputs/config.
  scripts/exec.sh bash -c 'PYTHONPATH=... python -m hsi.keyframe_repair.gate_all <stage dir> <out.json>'
out.json = {"<frame>": {"pass": bool, "failures": [...], "scene_in_body_max_cm": x}}
with ABC_UNIFIED_METRIC=1 the gate is the unified metric (abc_config.json 'metric'); entries add rank, unified, legacy_failures.
the naturalness VLM failing keeps the
geometry result (natural_error; passed = geometry only); a keyframe without operational contacts (A/B/C 'preserved_no_operational_contacts':
empty contacts.json, no post_b_request.json) is gate_skipped 'no contacts' (passed True); any other per-keyframe error -> passed False +
error, so the director repairs it (passed None was never repaired)."""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
from .common import Case, Diagnoser, read, failures, unified


def no_contacts(kd):
    """True for a keyframe A/B/C preserved without operational contacts (contacts.json with an empty 'contacts' list)."""
    try: return (kd / 'contacts.json').exists() and not read(kd / 'contacts.json').get('contacts')
    except Exception: return False


st, out = Path(sys.argv[1]), Path(sys.argv[2]); res = {}
if not os.environ.get('GATE_ONLY_FRAME'):
    from .gate_execution import run_all
    run_all(st,out)
    sys.exit(0)
for kd in sorted((st / 'optimization').glob('kf_[0-9][0-9][0-9][0-9]')):
    f = int(kd.name[3:])
    if f != int(os.environ['GATE_ONLY_FRAME']): continue
    try:
        try: c = Case(st, f)
        except Exception as e:
            if no_contacts(kd) and not read(kd/'contacts.json').get('draft_collision_repair_required'): res[str(f)] = dict(passed=True, gate_skipped='no contacts', failures=[], action='none'); print(f'kf{f}', res[str(f)], flush=True); continue
            raise
        cs = read(c.contacts_path)['contacts']
        D = Diagnoser(c); r, _ = D(dict(np.load(c.selected, allow_pickle=True)), cs, 'gate', tempfile.mkdtemp(), vposer=unified())   # unified: VPoser projection drift too
        fl = failures(r, cs); row = res[str(f)] = dict(passed=not fl, failures=fl, scene_in_body_max_cm=r.get('scene_in_body_max_cm'))
        if r.get('fixed_contacts') is not None:row['fixed_contacts'] = r['fixed_contacts']
        if r.get('contact_pose_contacts') is not None:row['contact_pose_contacts'] = r['contact_pose_contacts']
        if 'unified' in r:   # (ABC_UNIFIED_METRIC=1): unified metric gate (pose_metric.py) + rank key + the old gate for comparison
            import pose_metric; u = r['unified']; legacy = dict(r); legacy.pop('unified')
            row.update(rank=list(pose_metric.rank_key(u)), unified=u, legacy_failures=failures(legacy, cs))
            # /04: the shared score_poses (geometry gate + its VLM) decides; no separate naturalness VLM
            try:
                import os
                from .scoring import evaluate
                if not os.environ.get('WORKFLOW_AGENT') and c.draft_agent: os.environ['WORKFLOW_AGENT'] = c.draft_agent
                natural_root=Path(os.environ.get('GATE_NATURALNESS_ROOT',str(out.parent/f'{out.stem}_naturalness')))
                scored=evaluate(c,[dict(id='selected',path=str(c.selected),metrics=r)],D.model,natural_root/f'kf_{f:04d}'/'scores')
                v=scored['scores']['selected'];row['pose_score']=v
                from hsi.pose_scoring import rank_key
                row['rank']=list(rank_key(v));row['passed']=bool(v['passed'])
                if not scored['complete']:
                    row.update(error=scored['error'] or 'VLM score incomplete',action='local_gate_retry',whole_redraft_allowed=False)
                elif not v['visual_pass']:
                    row['failures'].append('VLM pose score below configured review level')
            except Exception as e:   # a failed VLM look (transport, render) must not lose the computed geometry gate: passed = geometry only
                row.update(passed=False,error=f'{type(e).__name__}: {str(e)[-400:]}',action='local_gate_retry',whole_redraft_allowed=False)
            if not row.get('error'):row['action'] = 'repair' if not row['passed'] else 'none'
    except Exception as e: res[str(f)] = dict(passed=False, error=f'{type(e).__name__}: {str(e)[-400:]}', action='repair')   # an ungated keyframe is repaired, not silently skipped
    print(f'kf{f}', res[str(f)], flush=True)
out.write_text(json.dumps(res, indent=1, default=str))
