"""Numerical-only Director decision shared by first fits and repair fits.

This is a bounded tool-composition decision, not a visual reviewer or pose author.
The selected workflow backend receives no images and can propose at most one
composite. Geometry, A/B/C and final scoring remain in the existing common tools.
"""
import hashlib
import json
import math
import os
from pathlib import Path

JOINTS = ('left_hip right_hip spine1 left_knee right_knee spine2 left_ankle '
          'right_ankle spine3 left_foot right_foot neck left_collar right_collar '
          'head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist').split()
AUTOMATIC_JOINTS = set(JOINTS) - {'neck', 'head', 'left_wrist', 'right_wrist'}
RULE = '''You are the workflow Director choosing tools for ONE five-target fit.
Use the supplied numerical source-to-fit comparison and phase plan. This is NOT
a VLM review or a request to author a pose. A substantial regression is only a
hint: source rotations may themselves be wrong, and A/B/C may fix the deviation.
Choose no keeps when evidence does not support restoring an input rotation.
Otherwise choose the smallest justified subset of named body joints, one
composite at most. Ancestor chains and modified_joints are NOT keep lists.
For each joint cite supplied substantial-regression indices, explain why its
SOURCE rotation follows the plan, and why this particular joint is needed.
Do not restore wrists, neck/head, root, fingers, shape or any contact target.
Both valid candidates receive A/B/C before comparison by the common four scores.
Use soft preservation through B/C (weight 600, configurable 0..1000) when small
motion is acceptable; choose hard only with an explicit reason.
Return English JSON only:
{"keep_joints":[], "reason":"...", "joint_reasons":{},
 "preservation":{"mode":"soft","weight":600,"reason":"..."}}.
For a nonempty list, joint_reasons must map EVERY selected joint to
{"regression_indices":[0],"source_rotation_evidence":"...","why_needed":"..."}.
Do not change optimizer parameters or propose more candidates.'''


def validate(decision, report):
    if not isinstance(decision, dict): raise ValueError('Expected a decision object')
    keep = decision.get('keep_joints')
    if not isinstance(keep, list) or any(not isinstance(j, str) for j in keep):
        raise ValueError('keep_joints must be a list of named joints')
    if len(set(keep)) != len(keep) or not set(keep) <= AUTOMATIC_JOINTS:
        raise ValueError('Use unique named body joints; wrists, neck/head and root are excluded')
    if not isinstance(decision.get('reason'), str) or not decision['reason'].strip():
        raise ValueError('A decision reason is required, including when declining keeps')
    reasons = decision.get('joint_reasons')
    if not isinstance(reasons, dict) or set(reasons) != set(keep):
        raise ValueError('Every kept joint needs its own evidence; no additional joints')
    regressions = report.get('substantial_regressions', [])
    if keep and (report.get('status') != 'completed' or not report.get('consider_fixed_joints') or not regressions):
        raise ValueError('Automatic keeps require a completed substantial numerical regression')
    for reason in reasons.values():
        if not isinstance(reason,dict): raise ValueError('Joint evidence must be an object')
        ids = reason.get('regression_indices')
        if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < len(regressions) for i in ids):
            raise ValueError('Cite valid substantial-regression indices')
        for key in ('source_rotation_evidence', 'why_needed'):
            if not isinstance(reason.get(key), str) or not reason[key].strip(): raise ValueError('Missing '+key)
    preservation = decision.get('preservation', {})
    if not isinstance(preservation,dict): raise ValueError('preservation must be an object')
    if preservation.get('mode') not in ('soft', 'hard'): raise ValueError('preservation.mode must be soft or hard')
    weight = preservation.get('weight', 600)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1000:
        raise ValueError('preservation.weight must be finite and within 0..1000')
    if keep and not str(preservation.get('reason', '')).strip(): raise ValueError('Explain the preservation choice')
    return decision


def decide(request, folder, invoke=None):
    report = request['report']
    if report.get('status') != 'completed': raise ValueError('Numerical comparison incomplete; retry diagnostics locally')
    if not report.get('consider_fixed_joints'):
        return dict(keep_joints=[], reason='No substantial numerical regression.', joint_reasons={},
                    preservation=dict(mode='soft', weight=600), model_called=False)
    if not report.get('substantial_regressions'): raise ValueError('Regression flag has no supporting measurements')
    if invoke is None:
        from hsi.canonical_motion.model_stages import invoke
    folder = Path(folder)
    signature = hashlib.sha256(json.dumps(dict(rule=RULE, request=request,
        agent=os.environ.get('WORKFLOW_AGENT'), model=os.environ.get('OPUS_MODEL') or os.environ.get('CODEX_MODEL')),
        sort_keys=True).encode()).hexdigest()
    # A transport/JSON failure resumes only this decision, never the latent fit.
    base = folder/signature; attempt = 0; dest = base
    while dest.exists() and not (dest/'output.json').exists():
        attempt += 1; dest = folder/(signature+f'_retry{attempt}')
    cached=(dest/'output.json').exists()
    result = invoke(dest, RULE+'\nCURRENT INPUT:\n'+json.dumps(request), [],
                    lambda d: validate(d, report), resume=True, max_new_tokens=2400)
    return dict(validate(result, report), model_called=not cached, decision_path=str(dest/'output.json'), input_sha256=signature)


if __name__ == '__main__':
    import sys
    path = Path(sys.argv[1]); request = json.loads(path.read_text())
    result = decide(request['input'], Path(request['out'])/'model')
    (Path(request['out'])/'decision.json').write_text(json.dumps(result, indent=2)+'\n')
