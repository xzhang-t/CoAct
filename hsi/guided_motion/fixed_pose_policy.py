"""Route fixed-contact pose errors to local repair without certifying the draft.

policy: repair the affected poses first; re-author the whole
motion only for an evidenced strategy conflict. Historical validations have no
policy marker and retain their original meaning. This module does no model calls.
"""
import copy
import math
import hashlib
import json
from hsi.guided_motion.plan_check import check_plan

VERSION = 'fixed_contact_pose_repair_v1'
CONTACT_VERSION = 'contact_pose_repair_v2'
SOFT_M, HARD_M = .06, .12   # unchanged representative-contact tolerances

def rejected(validation):
    return validation.get('next_action') == 'reject_hypothesis'


def require_not_rejected(validation):
    if rejected(validation):
        raise ValueError('Plan rejected by author declaration and numerical contact failures; retain evidence and stop this hypothesis.')


REVIEW_INSTRUCTION = '''
FIXED CONTACT REPAIR POLICY:
Fixed contacts are mandatory, not exempt from quality checks. An active fixed
contact whose body feature misses its target is a failed POSE, not by itself a
failed interaction strategy. Keep its identity, body feature, phase and original
target. Prefer repairing the affected poses; error magnitude or the number of
affected frames alone is never evidence that the entire motion must be rewritten.
Do not turn numerical soft warnings into visual failures. For every failure
finding add "scope": "fixed_contact_pose" | "contact_pose" | "scene_body_collision" | "strategy_conflict" | "other", and
"contact_ids": [plan contact ids]. Use fixed_contact_pose only for a local pose
problem involving the listed active fixed contacts. Other problems keep scope other.
Also return "strategy_conflict": {"confirmed": bool, "frames": [selected frames],
"evidence": str, "why_pose_repair_insufficient": str}. Confirm a conflict only
when the action/phase/contact mechanism itself must change; explain why changing
the affected poses while retaining the fixed requirements cannot address it.
A missed or strained contact alone does not justify confirmation. An uncertain
strategy conflict remains unconfirmed. A fixed_contact_pose failure still makes
passed=false; the runner separately routes it to pose repair.
ADJUSTABLE CONTACTS : also repair the affected poses first.
Use contact_pose for local fixed/adjustable/mixed-contact pose failures, citing the
active contact IDs. Adjustable targets may be revised from scene evidence only
while preserving the selected plan's contact identity, anatomy, object/surface
side, phase and functional relationship. Do not drop a difficult contact, switch
interaction hypotheses, or move a target merely to hide error. Local repair failure
alone is not a strategy conflict. Whole-motion rewriting requires evidence that
both pose changes and plan-consistent adjustable target revisions are insufficient.
'''


def fixed_records(plan, records, ids):
    locks = {c['id']: c.get('lock', 'adjustable') for c in plan.get('contacts', [])}
    return [dict(c, plan_lock='fixed') for c in records
            if c['frame'] in set(ids) and locks.get(c['contact_id']) == 'fixed']


def normalize_review(review):
    out=copy.deepcopy(review)
    if out.get('passed') is True and (any(f.get('severity')=='failure' for f in out.get('findings',[])) or out.get('strategy_preserved') is False or (out.get('strategy_conflict') or {}).get('confirmed') is True):
        out.update(passed=False,verdict_normalization=dict(original_passed=True,reason='Failure findings / strategy verdict take precedence over contradictory passed=true.'))
    return out


def validate_review(review, ids, fixed, adjustable=None):
    conflict = review['strategy_conflict']
    assert type(conflict['confirmed']) is bool, 'strategy_conflict.confirmed must be bool'
    assert set(conflict['frames']) <= set(ids), 'strategy conflict must cite selected frames'
    if conflict['confirmed']:
        assert conflict['frames'] and conflict['evidence'].strip() and conflict['why_pose_repair_insufficient'].strip(), 'strategy conflict needs evidence and a reason pose repair is insufficient'
    active = {(r['frame'], r['contact_id']) for r in fixed}
    all_active = active | {(r['frame'], r['contact_id']) for r in adjustable or []}
    for finding in review['findings']:
        assert finding['severity'] in ('failure','uncertainty','observation'), 'Unknown review severity'
        if finding['severity'] != 'failure': continue
        assert finding['scope'] in ('fixed_contact_pose', 'contact_pose', 'scene_body_collision', 'strategy_conflict', 'other')
        if finding['scope'] == 'scene_body_collision':
            assert finding.get('severe') is True, 'scene_body_collision failure requires severe=true; only evidenced severe collision triggers single-pose repair'
            assert finding.get('body_parts'), 'scene_body_collision failure requires nonempty body_parts'
            assert isinstance(finding.get('evidence'), str) and finding['evidence'].strip(), 'scene_body_collision failure requires a nonempty evidence field inside that finding, separate from issue; cite the supplied numerical or visible evidence without changing the judgement'
            assert finding.get('collision_kind') in ('whole_limb_pass_through','deep_penetration')
            assert finding['frames'] and set(finding['frames']) <= set(ids)
        if finding['scope'] == 'fixed_contact_pose':
            assert finding['frames'] and finding['contact_ids'], 'fixed pose failure needs frames and contacts'
            assert all((f, cid) in active for f in finding['frames'] for cid in finding['contact_ids']), 'fixed pose finding must name active fixed contacts'
        if finding['scope'] == 'strategy_conflict':
            assert conflict['confirmed'], 'strategy finding needs an evidenced conflict'
        if finding['scope'] == 'contact_pose':
            assert finding['frames'] and finding['contact_ids'], 'contact pose failure needs frames and contacts'
            assert all((f, cid) in all_active for f in finding['frames'] for cid in finding['contact_ids']), 'contact pose finding must name active plan contacts'


def route(checks, review, fixed, drift, frame_specs, ids, draft_sha256, adjustable=None, plan=None, collision=None, moving=None, local_attempt=None, author_infeasibility=None, plan_check_report=None):
    """Return quality and continuation separately. Unrelated gates stay blocking."""
    review=normalize_review(review)
    general = adjustable is not None or collision is not None
    hard = [r for r in fixed + (adjustable or []) if not math.isfinite(r['error_m']) or r['error_m'] >= HARD_M]
    pending = {r['frame'] for r in hard}
    fixed_ids = {r['contact_id'] for r in fixed}
    adjustable_ids = {r['contact_id'] for r in adjustable or []}
    repair_ids = fixed_ids | adjustable_ids
    # Only exempt the *retry*, not the quality verdict, for drift attributable
    # entirely to known active contacts (legacy validations: fixed only).
    bad_drift = [r for r in drift.get('failing_multi_contact', drift.get('worst_multi_contact', [])) if r['drift_m'] > drift.get('limit_m', .10)]
    fixed_drift = bool(bad_drift) and all(r['features'] and all(c['contact_id'] in repair_ids for c in r['features']) for r in bad_drift)
    if fixed_drift: pending.update(r['frame'] for r in bad_drift)
    visual_failures = [x for x in review.get('findings', []) if x.get('severity') == 'failure']
    collision_visual = [x for x in visual_failures if x.get('scope')=='scene_body_collision']
    collision_frames = set((collision or {}).get('severe_frames', [])) | {f for x in collision_visual for f in x['frames']}
    collision_error = (collision or {}).get('status')=='unresolved'
    pending.update(collision_frames)
    moving_bad = (moving or {}).get('failing_body_contacts', [])
    pending.update(r['frame'] for r in moving_bad)
    local_visual = [x for x in visual_failures if x.get('scope') == 'fixed_contact_pose' or (general and x.get('scope') in ('contact_pose','scene_body_collision'))]
    pending.update(f for x in local_visual for f in x['frames'])
    conflict = review.get('strategy_conflict') or {}
    global_conflict = conflict.get('confirmed') is True and bool(conflict.get('frames') and conflict.get('evidence') and conflict.get('why_pose_repair_insufficient'))
    failed = [k for k, ok in checks.items() if not ok]
    local_checks = {'representative_fixed_contact'}
    if general and any(r['contact_id'] in adjustable_ids for r in hard): local_checks.add('representative_anatomical_contact')
    if fixed_drift: local_checks.add('multi_contact_limb_drift')
    if collision_frames and not collision_error: local_checks.add('keyframe_scene_clear_of_body')
    if moving_bad and (moving or {}).get('binding_passed'): local_checks.add('moving_asset_contacts_follow')
    blocking = [k for k in failed if k not in local_checks]
    visual_local_only = bool(local_visual) and len(local_visual) == len(visual_failures)
    visual_ok = (review.get('passed') is True and review.get('strategy_preserved') is True) or visual_local_only
    # Never let a contradictory top-level model verdict erase its failure findings.
    passed = not failed and not visual_failures and not hard and not collision_frames and not collision_error and review.get('passed') is True and review.get('strategy_preserved') is True and not global_conflict
    # A collision report cannot authorize a whole-motion retry, even if a model
    # tries to promote its size/count or repair difficulty to strategy_conflict.
    if collision_frames and visual_failures and all(x.get('scope')=='scene_body_collision' for x in visual_failures): global_conflict=False
    can_repair = bool(pending) and not blocking and visual_ok and not global_conflict and not collision_error
    # A strategy diagnosis is not a record of an attempted local correction.
    # Only a completed same-draft local pass can authorize that escalation.
    exhausted = bool(local_attempt and local_attempt.get('attempted') and local_attempt.get('status') in ('resolved', 'unresolved') and not local_attempt.get('error'))
    redraft = global_conflict and exhausted and not blocking and not collision_frames and not collision_error
    action = 'continue' if passed else ('repair_contact_poses' if general else 'repair_fixed_poses') if can_repair else 'redraft_strategy' if redraft else 'repair_draft_content'
    # the single local content pass is spent (no error) and no strategy conflict authorizes a redraft: asking for repair_draft_content again
    # left the hypothesis draft_local_repair_pending forever (check_draft skips a spent pass) and out of best_effort. Terminal for the draft
    # stage: not fittable on its own, but a best_effort candidate (run.py draft_failed).
    if action == 'repair_draft_content' and exhausted: action = 'local_repair_exhausted'
    requirements = {}
    for p in frame_specs:
        if p['frame'] not in pending: continue
        requirements[str(p['frame'])] = [copy.deepcopy(c) for c in p.get('contacts', []) if c['id'] in fixed_ids]
    result = dict(policy=CONTACT_VERSION if general else VERSION, passed=passed, continuation_allowed=passed or can_repair,
                next_action=action, whole_draft_retry_allowed=bool(redraft),
                local_first_policy='draft_local_first_v1', local_repair_attempt=copy.deepcopy(local_attempt),
                fixed_pose_repairs=dict(status='pending' if pending else 'not_needed', frames=sorted(pending),
                    requirements=requirements, errors=hard, visual_findings=local_visual,
                    original_target_policy='preserve identity, feature, phase, coordinates and directions',
                    hard_contact_m=HARD_M, draft_sha256=draft_sha256),
                strategy_conflict=conflict, blocking_checks=blocking)
    if general:
        locks = {c['id']: c.get('lock','adjustable') for c in (plan or {}).get('contacts',[])}
        result['contact_pose_repairs'] = dict(result['fixed_pose_repairs'],
            requirements={str(p['frame']): [dict(copy.deepcopy(c),plan_lock=locks.get(c['id'],'fixed' if c['id'] in fixed_ids else 'adjustable')) for c in p.get('contacts',[]) if c['id'] in repair_ids] for p in frame_specs if p['frame'] in pending},
            semantic_plan=copy.deepcopy(plan or {}),
            endpoint_requirements=[copy.deepcopy(r) for r in bad_drift] if fixed_drift else [],
            moving_contact_requirements=copy.deepcopy(moving_bad),
            scene_collision=dict(policy='severe_scene_collision_pose_v1',frames=sorted(collision_frames),
                                 numerical=copy.deepcopy(collision or {}),visual_findings=collision_visual) if collision is not None or collision_visual else None,
            original_target_policy='fixed targets immutable; adjustable positions may change only through recorded scene/plan semantic review')
    if collision is not None or collision_visual:
        result.update(scene_collision_policy='severe_scene_collision_pose_v1',severe_scene_collision_frames=sorted(collision_frames),
                      scene_collision_status='unresolved' if collision_error else 'pose_repair_pending' if collision_frames else 'checked')
        if collision_frames or collision_error:
            result.update(passed=False,whole_draft_retry_allowed=False)
            if not can_repair:
                content_checks={'fixed_contacts_declared','plan_contacts_declared','plan_phases_covered','moving_asset_contacts_follow'}
                content_first=bool(blocking) and set(blocking)<=content_checks and not collision_error and not exhausted
                result.update(next_action='repair_draft_content' if content_first else 'blocked_pose_repair',continuation_allowed=False)
    # verify.py passes the same check used before visual review; do not judge twice.
    if plan_check_report is None:
        plan_check_report = check_plan(author_infeasibility, fixed + (adjustable or []), ids, checks, hard_contact_m=HARD_M)
    result['plan_check'] = copy.deepcopy(plan_check_report)
    rejection = plan_check_report['plan_rejection']
    if rejection:
        result.update(status='plan_rejected', passed=False, continuation_allowed=False,
                      next_action='reject_hypothesis', whole_draft_retry_allowed=False,
                      plan_rejection=rejection, reason=rejection['basis'])
        for key in ('fixed_pose_repairs', 'contact_pose_repairs'):
            if key in result: result[key]['status'] = 'not_attempted_plan_rejected'
    return result


def local_repair(validation):
    return ((validation.get('policy') == VERSION and validation.get('next_action') == 'repair_fixed_poses')
            or (validation.get('policy') == CONTACT_VERSION and validation.get('next_action') == 'repair_contact_poses'))


def queue_key(validation):
    return 'contact_pose_repairs' if validation.get('policy') == CONTACT_VERSION else 'fixed_pose_repairs'


def repair_queue(validation):
    return validation[queue_key(validation)]


def repair_scope_sha256(validation):
    """A same-draft contact-only repair cannot resolve a newly queued collision."""
    return hashlib.sha256(json.dumps(dict(policy=validation.get('policy'),queue=repair_queue(validation)),sort_keys=True).encode()).hexdigest()


def diagnosis_key(validation):
    return 'contact_pose_contacts' if validation.get('policy') == CONTACT_VERSION else 'fixed_contacts'


def can_fit(validation):
    from hsi.guided_motion.surface_repair_policy import pending
    if rejected(validation): return False
    if pending(validation) or validation.get('next_action') in ('repair_draft_content', 'repair_draft_stage', 'blocked_pose_repair'): return False
    failed = any(x.get('severity') == 'failure' for x in validation.get('visual', {}).get('findings', []))
    return (validation.get('passed') is True and not failed) or (local_repair(validation) and validation.get('continuation_allowed') is True and validation.get('whole_draft_retry_allowed') is False)


def require_redraft_allowed(validation):
    require_not_rejected(validation)
    from hsi.guided_motion.surface_repair_policy import require_redraft_allowed as require_surface
    require_surface(validation)
    if validation.get('passed') is True:
        raise ValueError('The draft passed; repair the failing downstream stage, never rewrite the motion.')
    if validation.get('whole_draft_retry_allowed') is False:
        raise ValueError('The recorded draft verdict forbids whole-motion redraft; resume its local repair.')
    if validation.get('local_first_policy'):
        conflict=validation.get('strategy_conflict') or {};attempt=validation.get('local_repair_attempt') or {}
        if not (validation.get('next_action')=='redraft_strategy' and validation.get('whole_draft_retry_allowed') is True
                and conflict.get('confirmed') is True and conflict.get('frames') and conflict.get('evidence') and conflict.get('why_pose_repair_insufficient')
                and attempt.get('attempted') and attempt.get('status') in ('resolved','unresolved') and not attempt.get('error')):
            raise ValueError('Whole-motion redraft requires an evidenced strategy conflict after a completed local repair attempt.')
    if validation.get('scene_collision_policy')=='severe_scene_collision_pose_v1' and (validation.get('severe_scene_collision_frames') or validation.get('scene_collision_status')=='unresolved') and validation.get('whole_draft_retry_allowed') is False and not validation.get('passed'):
        raise ValueError('Severe scene/body collision requires affected-pose repair only; whole-motion redraft is disabled for this failure.')
    if local_repair(validation):
        raise ValueError('Contact pose errors require local keyframe repair (plan-consistent position revisions allowed only for adjustable contacts); no evidenced strategy conflict authorizes whole-motion redraft.')


def evaluate_points(requirements, contacts, point, hard_m=HARD_M, vertices=None):
    """Check original fixed targets independently of revised/relaxed contact loss.

    With vertices supplied, back/gluteal use the shared anatomical surface query.
    point(feature) supplies the other body features used by draft verification.
    Missing/changed contact records remain failures even if a body is nearby.
    """
    rows = []
    for req in requirements:
        matches = [c for c in contacts if c.get('id') == req['id']]
        target = req['target_world']
        if req.get('target_body_feature'):
            target = [a + b for a, b in zip(point(req['target_body_feature']), req.get('offset_world', [0, 0, 0]))]
        hit=None
        if vertices is not None:
            import body_contact_surface
            record=dict(matches[0]) if len(matches)==1 else dict(body_part=req['feature'])
            if body_contact_surface.enabled(record):
                record['target_position_world']=target
                if record.get('allowed_surface_region') and math.dist(record['allowed_surface_region']['center_world'],target)>1e-7:
                    record.pop('allowed_surface_region')
                hit=body_contact_surface.query(vertices,record)
        error = float(hit['distance']) if hit is not None else math.dist(point(req['feature']), target)
        kept = len(matches) == 1 and matches[0].get('body_part') == req['feature']
        if kept:
            t = matches[0].get('target_position_world', matches[0].get('target_world'))
            kept = t is not None and math.dist(t, req.get('_exported_target_world', req['target_world'])) <= 1e-7
        rows.append(dict(contact_id=req['id'], feature=req['feature'], error_m=error,
                         target_preserved=kept, passed=kept and math.isfinite(error) and error < hard_m))
        if hit is not None:rows[-1].update(position_constraint=hit['position_constraint'],body_surface_version=hit['surface_version'],
            body_point_world=hit['point'].tolist(),original_point_error_m=float(hit['original_point_error']))
    failures = [f"fixed contact {r['contact_id']}: " + ('original target missing/changed' if not r['target_preserved'] else f"body-to-target {r['error_m'] * 100:.1f} cm") for r in rows if not r['passed']]
    return dict(passed=not failures, contacts=rows, failures=failures,
                excess_cm=sum(max(0., r['error_m'] - hard_m) * 100 for r in rows if math.isfinite(r['error_m'])),
                hard_contact_m=hard_m)


def repair_status(frames, gate, repairs, validation=None):
    """An attempted or best-effort repair is not automatically a passed contact."""
    out = {}
    key = diagnosis_key(validation or {})
    for f in frames:
        g, r = gate.get(str(f), {}), repairs.get(f, repairs.get(str(f), {}))
        fixed = r.get(key) or g.get(key) or {}
        resolved = fixed.get('passed') is True and (r.get('status') in ('repaired', 'repaired_params', 'pass_no_repair') or (not r and g.get('passed') is True))
        out[str(f)] = dict(status='resolved' if resolved else 'unresolved', **{key:fixed},
                           repair_status=r.get('status'), error=r.get('error') or g.get('error'), pose=r.get('pose'))
    return dict(policy=(validation or {}).get('policy',VERSION), status='resolved' if all(r['status'] == 'resolved' for r in out.values()) else 'unresolved', frames=out,
                whole_draft_retry_allowed=False)
