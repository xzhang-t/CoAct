"""Explicit orientation policy for lower-trust Astra-authored initial poses.

This compiles existing contact evidence, not new targets or geometry. Positions
and evidence fields are immutable. Only an explicitly matched old fallback may
recover an authored palm normal from its own original contact record.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

PROFILE = 'astra_initialization_v1_20261018'
HAND_FEET = {'left_palm', 'right_palm', 'left_sole', 'right_sole'}


def vector(value):
    if value is None:
        return None
    if len(value) != 3 or not all(math.isfinite(x) for x in value):
        raise ValueError('Invalid contact orientation vector')
    norm = math.sqrt(sum(x*x for x in value))
    if norm < 1e-8:
        raise ValueError('Zero contact orientation vector')
    return [float(x/norm) for x in value]


def matched_old_normal(contact):
    """Never search nearby frames or unrelated historical contact inventories."""
    provenance = contact.get('provenance', {})
    ref = provenance.get('old_full_contact_ref')
    normal = contact['surface_normal']
    if normal.get('status') != 'old_target_fallback_unverified' or not ref:
        return None, None
    path = Path(ref['file'])
    if not path.is_file():
        return None, dict(status='missing_old_contact_file', file=str(path))
    raw = path.read_bytes()
    matches = [r for r in json.loads(raw).get('records', [])
               if r.get('draft_frame') == ref['frame'] and r.get('id') == ref['id']]
    if len(matches) != 1:
        return None, dict(status='unresolved_old_contact_identity', reference=ref)
    n = vector(matches[0].get('body_orientation', {}).get('authored_patch_normal_world'))
    evidence = dict(reference=ref, sha256=hashlib.sha256(raw).hexdigest(),
                    field='body_orientation.authored_patch_normal_world',
                    status='old_target_fallback_unverified')
    return n, evidence


def compile_contacts(document):
    result = copy.deepcopy(document)
    # A continuation may pass its own compiled contacts (including C's recorded
    # weight adjustments). Preserve those exactly; do not recursively recompile.
    if result.get('optimization_profile') == PROFILE:
        return result
    if result.get('optimization_profile'):
        raise ValueError('Unrecognized contact profile; provide original contacts explicitly')
    reports = []
    for c in result['contacts']:
        opt = c.setdefault('optimization', {})
        previous = copy.deepcopy(opt)
        weights = opt.setdefault('weights', {})
        feature = c['body_part']
        report = dict(id=c['id'], feature=feature, previous_optimization=previous,
                      previous_solver=copy.deepcopy(c.get('solver')))
        if feature not in HAND_FEET:
            weights.update(normal=0., direction=0.)
            c.setdefault('solver',{}).update(normal_constraint_supported=False,direction_constraint_supported=False)
            report.update(normal_enabled=False, direction_enabled=False,
                          reason='Non-hand/foot: position and knee limits retained; no patch orientation')
            reports.append(report)
            continue
        o = c['body_orientation']
        scene_n = vector(c['surface_normal']['world'])
        alignment = o.get('patch_alignment', 'unknown')
        typ = c['contact_type']
        n = None
        evidence = None
        source = None
        # These are body-patch goals, unlike an automatically negated object normal.
        for field in ['predicted_patch_normal_world', 'authored_patch_normal_world']:
            if o.get(field) is not None:
                n = vector(o[field]); source = field
                break
        if n is None:
            n, evidence = matched_old_normal(c)
            if n is not None:
                source = 'matched_old_authored_patch_normal'
        if n is None and scene_n is not None and (typ == 'support' or alignment == 'full_patch'):
            n = [-x for x in scene_n]
            source = 'support_surface_normal_cone'
        # A wrapped object's generic surface normal does not identify the palm face.
        fallback = c['surface_normal'].get('status') == 'old_target_fallback_unverified' or source == 'matched_old_authored_patch_normal'
        tolerance = 20. if alignment == 'full_patch' else 40.
        if typ == 'grasp':
            tolerance = 30. if not fallback else 45.
        if fallback:
            tolerance = max(30., tolerance)
        if n is not None:
            opt['normal_target_world'] = n
            opt['normal_target_source'] = source
            measured_support = source == 'support_surface_normal_cone' and c['surface_normal'].get('independently_measured')
            opt['normal_reliability'] = .25 if fallback else (1. if measured_support else .5)
            opt['normal_tolerance_deg'] = tolerance
            weights['normal'] = max(float(weights.get('normal', 0.)), .02 if typ == 'support' else .01)
        else:
            weights['normal'] = 0.
            opt['normal_reliability'] = 0.
        d = vector(o.get('desired_direction_world') if o.get('desired_direction_world') is not None else o.get('authored_direction_world'))
        mode = o.get('direction_constraint_mode', 'tangent')
        if mode not in ('tangent', 'full_3d'):
            raise ValueError('Unsupported direction_constraint_mode: '+mode)
        # A body normal also defines a tangent plane when the scan normal is absent.
        plane = [-x for x in n] if n is not None else scene_n
        nondegenerate = d is not None
        if mode == 'tangent':
            nondegenerate = d is not None and plane is not None and abs(sum(a*b for a,b in zip(d,plane))) < 1-1e-6
        if nondegenerate:
            weights['direction'] = max(float(weights.get('direction', 0.)), .004 if typ == 'support' else .006)
            opt['direction_reliability'] = .25 if o.get('direction_status') == 'old_target_fallback_unverified' else .5
            tolerance_d = 30. if o.get('direction_status') == 'old_target_fallback_unverified' else 15.
            opt['direction_tolerance_deg'] = min(float(previous.get('direction_tolerance_deg', tolerance_d)), tolerance_d)
            opt['direction_mode'] = mode
        else:
            weights['direction'] = 0.
            opt['direction_reliability'] = 0.
        c.setdefault('solver',{}).update(normal_constraint_supported=n is not None,
                                        direction_constraint_supported=nondegenerate)
        report.update(normal_enabled=n is not None, normal_target_source=source,
                      normal_model='signed angular cone', normal_tolerance_deg=tolerance if n else None,
                      normal_missing_reason=None if n else 'No supported body-patch goal; wrapping grasp/unknown object face is insufficient',
                      direction_enabled=nondegenerate, direction_mode=mode,
                      direction_missing_reason=None if nondegenerate else 'Missing direction or undefined tangent projection',
                      old_normal_evidence=evidence, optimization=copy.deepcopy(opt))
        reports.append(report)
    result['optimization_profile'] = PROFILE
    result['contact_policy_report'] = reports
    return result
