"""Original-target checks for the draft's fixed-contact pose-repair queue."""
import json
from pathlib import Path
from hsi.guided_motion.fixed_pose_policy import local_repair, evaluate_points, repair_queue, CONTACT_VERSION


def requirements(case):
    from .common import VideoCase
    if isinstance(case, VideoCase): return []   # video has its own frame/contact provenance
    p = Path(case.hypothesis) / 'validation.json'
    if not p.exists(): return []
    v = json.loads(p.read_text())
    if not local_repair(v): return []
    q = repair_queue(v)
    selection = json.loads((Path(case.hypothesis) / 'draft_review_selection.json').read_text())
    if q['draft_sha256'] != selection['draft_sha256']:
        raise ValueError('Fixed pose repair belongs to a different draft selection')
    return q['requirements'].get(str(case.draft_frame), [])


def evaluate(case, vertices, contacts, joints=None, faces=None):
    req = requirements(case)
    from . import contact_semantics as semantics
    q = semantics.context(case)
    collision_needed = case.draft_frame in ((q or {}).get('scene_collision') or {}).get('frames', []) if q else False
    if not req and not collision_needed: return None
    from hsi.guided_motion.limb_contacts import feature_point
    registry = json.loads((Path(case.hypothesis) / 'anatomical_patch_definitions.json').read_text()) if req else {}
    # Self-contact targets are re-derived from the draft body by the exporter.
    # Keep that exported input immutable while checking the live body relation.
    baseline = {c['id']: c for c in json.loads(Path(case.contacts_path).read_text())['contacts']}
    for c in req:
        if c.get('target_body_feature') and c['id'] in baseline:
            source = baseline[c['id']]
            c['_exported_target_world'] = source.get('target_position_world', source.get('target_world'))
    def point(feature,target=None):
        if feature in ('back','gluteal') and target is not None:return feature_point(vertices,registry,feature,target=target)
        return feature_point(vertices,registry,feature)
    if q is None: return evaluate_points(req, contacts, point, vertices=vertices)
    import copy, math
    checked = []
    for c in req:
        r = copy.deepcopy(c)
        current = [x for x in contacts if x.get('id') == c['id']]
        original = baseline.get(c['id'])
        if c.get('plan_lock') == 'adjustable' and original and len(current) == 1 and semantics.approved_target(case, original, current[0]):
            r['target_world'] = semantics.target(current[0])
        # Reuse immutable-target checks with the explicitly approved operational
        # target. An unreviewed revision still compares against the original.
        result = evaluate_points([r], contacts, point, vertices=vertices)
        if original and len(current) == 1 and (any(current[0].get(k) != original.get(k) for k in semantics.IDENTITY) or (current[0].get('provenance') or {}).get('plan_hypothesis_id') != (original.get('provenance') or {}).get('plan_hypothesis_id')):
            result['contacts'][0].update(passed=False, target_preserved=False)
        row = result['contacts'][0]; row['plan_lock'] = c.get('plan_lock')
        row['original_point_error_m'] = math.dist(point(c['feature'],c['target_world']), c['target_world'])
        checked.append(row)
    failed = [f"contact {r['contact_id']}: " + ('target/semantics missing or changed without approval' if not r['target_preserved'] else f"body-to-target {r['error_m']*100:.1f} cm") for r in checked if not r['passed']]
    endpoints = []
    moving_rows=[]
    for r in q.get('moving_contact_requirements',[]):
        if r['frame']!=case.draft_frame:continue
        current=next((c for c in contacts if c.get('id')==r['contact_id']),None)
        target=semantics.target(current) if current else r['expected_world']
        error=math.dist(point(r['feature'],target),target)
        ok=current is not None and math.isfinite(error) and error<=.10
        moving_rows.append(dict(contact_id=r['contact_id'],error_m=error,passed=ok))
        if not ok:failed.append(f"moving contact {r['contact_id']}: body-to-target {error*100:.1f} cm")
    for r in q.get('endpoint_requirements', []):
        if r['frame'] != case.draft_frame: continue
        endpoint_target = r['authored_target']
        for c in contacts:
            original = baseline.get(c.get('id'))
            if original and c['body_part'] == r['body_point'] and semantics.approved_target(case, original, c) and semantics.target(c) != semantics.target(original):
                endpoint_target = semantics.target(c)
        # Draft drift uses the endpoint patch mean, not the anatomical skin point.
        real = vertices[registry[r['body_point']]['vertices']].mean(0)
        error = math.dist(real, endpoint_target)
        endpoints.append(dict(limb=r['limb'], error_m=error, passed=math.isfinite(error) and error <= .10))
        if not endpoints[-1]['passed']: failed.append(f"multi-contact {r['limb']} endpoint drift {error*100:.1f} cm")
    from .scene_collision import evaluate as collision_evaluate
    collision = collision_evaluate(case,vertices,joints,faces,q,contacts)
    if collision: failed += collision['failures']
    return dict(policy=CONTACT_VERSION, passed=not failed, contacts=checked, failures=failed,scene_collision=collision,
                endpoints=endpoints, moving_contacts=moving_rows, hard_contact_m=.12, excess_cm=sum(max(0., r['error_m']-.12)*100 for r in checked if math.isfinite(r['error_m'])) + sum(max(0., r['error_m']-.10)*100 for r in endpoints+moving_rows if math.isfinite(r['error_m'])) + (collision or {}).get('excess_cm',0.))


def protected_features(case):
    """Pose repair may not revise a fixed feature's target to make its error vanish."""
    p = Path(case.hypothesis) / 'planner/interaction_plan.json'
    if not p.exists(): return set()
    fixed = {c['id'] for c in json.loads(p.read_text()).get('contacts', []) if c.get('lock') == 'fixed'}
    contacts = json.loads(Path(case.contacts_path).read_text())['contacts']
    return {c['body_part'] for c in contacts if c.get('id') in fixed or c.get('plan_lock') == 'fixed'}


def validate_revisions(case, proposal):
    from .contact_semantics import validate, context
    if context(case) is not None:
        validate(case, proposal)
        return
    protected = protected_features(case)
    from .common import VideoCase
    revs = proposal.get('contact_revisions', [])
    if isinstance(case, VideoCase):   # video contacts are automatic -- moves allowed, fixed never dropped
        bad = [r['body_part'] for r in revs if r.get('action') == 'drop' and r['body_part'] in protected]
        if bad: raise ValueError(f'Fixed plan contacts may be moved on their surface but never dropped: {bad}')
        return
    if any(r.get('action') == 'drop' for r in revs): raise ValueError('Dropping a contact is allowed only for video keyframes')
    bad = [r['body_part'] for r in revs if r['body_part'] in protected]
    if bad: raise ValueError(f'Fixed contact targets must be preserved; repair the pose, do not revise {bad}')


def add_to_diagnosis(res, report):
    if report is None: return
    res['fixed_contacts'] = report
    if report.get('policy') == CONTACT_VERSION: res['contact_pose_contacts'] = report
    if 'unified' in res:
        g = res['unified']['gate']
        g['failures'] += report['failures']
        g['n_failures'] = len(g['failures']); g['passed'] = not g['failures']
        g['excess_cm'] += report['excess_cm']
