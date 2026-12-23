"""Small author + numerical plan check. No model calls or new tolerances."""
import copy
import math


POLICY = 'author_numeric_plan_check_v1'


def validate_author_infeasibility(claim, contact_ids):
    """Optional author declaration; old responses without it retain their meaning."""
    if claim is None: return
    if not isinstance(claim, dict): raise ValueError('plan_infeasibility must be null or an object')
    ids = claim.get('contact_ids')
    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) and x in contact_ids for x in ids):
        raise ValueError('plan_infeasibility must cite existing plan contact_ids')
    if not isinstance(claim.get('reason'), str) or not claim['reason'].strip():
        raise ValueError('plan_infeasibility needs the author reason the required contacts cannot be realised together')


def check_plan(claim, records, ids, checks, *, hard_contact_m, surface_pending=False):
    """Use the existing contact gate, on the saved representative frames only.

    not_rejected is not a feasibility/quality pass. It leaves the normal draft
    review and repair routes in charge. Invalid data/grounding remain pending.
    """
    explicit = (isinstance(claim, dict) and isinstance(claim.get('contact_ids'), list)
                and bool(claim['contact_ids']) and isinstance(claim.get('reason'), str)
                and bool(claim['reason'].strip()))
    cited = claim['contact_ids'] if explicit else []
    measured = [copy.deepcopy(r) for r in records if r['frame'] in ids and r['contact_id'] in cited]
    failures = [r for r in measured if math.isfinite(r['error_m']) and r['error_m'] >= hard_contact_m]
    blocked = [k for k in ('finite', 'bake_mesh', 'keyframe_targets_on_surface') if checks.get(k) is False]
    if surface_pending: blocked.append('surface_dependency')
    result = dict(policy=POLICY, decision='not_rejected', author=copy.deepcopy(claim),
                  evaluated_frames=list(ids), measurements=measured, numerical_failures=failures,
                  hard_contact_m=hard_contact_m, blocked_checks=blocked, plan_rejection=None)
    if blocked:
        result.update(decision='pending', reason='Resolve existing pose-data or surface dependencies before judging the plan.')
    elif not explicit:
        result['reason'] = 'No explicit author declaration of plan infeasibility.'
    elif not failures:
        result['reason'] = 'No finite representative contact failure corroborates the cited author declaration.'
    else:
        reason = 'Author-declared plan infeasibility corroborated by existing representative contact failures'
        result.update(decision='reject', reason=reason,
                      plan_rejection=dict(author=copy.deepcopy(claim), numerical_failures=copy.deepcopy(failures),
                                          hard_contact_m=hard_contact_m, basis=reason))
    return result
