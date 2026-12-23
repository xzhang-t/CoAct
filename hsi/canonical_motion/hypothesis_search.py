"""Contact assignments of a plan and the plan of one assignment."""
import copy
import itertools






def assignments(plan):
    """Full Cartesian product; preferred_hypothesis has no selection privilege."""
    if plan.get('version') == 'interaction_plan_v3':
        from hsi.interaction_planner.modes import mode_assignments
        return mode_assignments(plan)
    contacts = [c for c in plan['contacts'] if c['target_kind'] == 'scene']
    for c in contacts:
        ids = [h['id'] for h in c['hypotheses']]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('Missing or duplicate hypotheses: '+c['id'])
    return [dict(zip([c['id'] for c in contacts], values))
            for values in itertools.product(*[[h['id'] for h in c['hypotheses']] for c in contacts])]


def branch_plan(plan, assignment):
    if plan.get('version') == 'interaction_plan_v3':
        from hsi.interaction_planner.modes import materialize_mode
        return materialize_mode(plan, assignment)
    result = copy.deepcopy(plan)
    for c in result['contacts']:
        if c['id'] not in assignment:
            continue
        selected = next(h for h in c['hypotheses'] if h['id'] == assignment[c['id']])
        c['hypotheses'] = [selected]
        c['preferred_hypothesis'] = selected['id']
        c['locked_hypothesis'] = selected['id']
    return result
