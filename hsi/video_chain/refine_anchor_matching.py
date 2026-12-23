"""Static patch anchors shared by simple and collision motion refinement.

Contact identity comes from saved semantic IDs, or nearby targets on the same
object/surface. Missing surface IDs are not identities. This module only builds
anchors from saved poses; it does not certify scene contact or foot support.
"""
import os
import math
import re
from collections import defaultdict

import numpy as np

VERSION = 'semantic_or_distance_v1'
DEFAULT_DISTANCE = .03
HAND_PARTS = {'left_palm', 'right_palm', 'left_hand', 'right_hand'}


def part(record):
    return record.get('body_part') or record.get('feature') or ''


def episode_id(record):
    return record.get('episode_id') or (record.get('motion_relation') or {}).get('episode_id')


def target(record):
    for key in ('target_world', 'target_position_world'):
        value = record.get(key)
        if value is not None:
            try:
                value = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                return None
            return value if value.shape == (3,) and np.isfinite(value).all() else None
    return None


def semantic_ids(record):
    ids = record.get('old_contact_ids') or []
    if isinstance(ids, str):
        ids = [ids]
    return {str(x) for x in [*ids, record.get('replan_contact_id'),
                            record.get('plan_contact'), record.get('contact_id')] if x}


def static_contact(record, moving=None):
    relation = record.get('motion_relation') or {}
    if moving and moving(record):
        return False
    if record.get('moving_object_id') or record.get('moving_surface_id') or record.get('moving') is True:
        return False
    if relation.get('video') not in (None, 'fixed', 'sliding', 'unknown'):
        return False
    if record.get('continuity') not in (None, 'fixed', 'sliding', 'unknown'):
        return False
    if record.get('selected_for_use') is False or record.get('constraint_eligible') is False:
        return False
    if record.get('decision') in ('remove', 'release') or record.get('existence') in ('absent', 'released'):
        return False
    names = ' '.join(str(record.get(k) or '').lower() for k in ('surface_id', 'object_id'))
    if 'pedal' in names: return False
    # a belt contact is static when the re-plan agent called it 'fixed' (planted on a stationary belt); intermittent / sliding stay
    # unanchored.
    if 'belt' in names: return (record.get('replan_continuity') or (record.get('motion_relation') or {}).get('video') or record.get('continuity')) == 'fixed'
    return True


def match(left, right, distance=DEFAULT_DISTANCE, moving=None):
    """Return an auditable reason; explicit identity conflicts veto both routes."""
    if not part(left) or part(left) != part(right):
        return False, 'different_body_part'
    if not static_contact(left, moving) or not static_contact(right, moving):
        return False, 'not_static_active_contact'
    for key in ('object_id', 'surface_id'):
        if left.get(key) and right.get(key) and left[key] != right[key]:
            return False, 'conflicting_' + key
    li, ri = semantic_ids(left), semantic_ids(right)
    if li and ri and not li.intersection(ri):
        return False, 'conflicting_contact_identity'
    le, re_ = episode_id(left), episode_id(right)
    if le and le == re_:
        return True, 'semantic_episode'
    if li.intersection(ri):
        return True, 'semantic_contact'
    same_object = left.get('object_id') and left.get('object_id') == right.get('object_id')
    same_surface = left.get('surface_id') and left.get('surface_id') == right.get('surface_id')
    lt, rt = target(left), target(right)
    if (same_object or same_surface) and lt is not None and rt is not None:
        if np.linalg.norm(lt - rt) < distance:
            return True, 'target_distance'
        return False, 'targets_too_far'
    return False, 'insufficient_identity_or_target'


def enrich(contact, episodes):
    """Add source provenance without changing supplied coordinates or identities."""
    source = episodes.get(episode_id(contact), {})
    result = dict(contact)
    for key in ('object_id', 'surface_id', 'old_contact_ids', 'replan_contact_id',
                'plan_contact', 'continuity', 'moving_object_id', 'moving_surface_id'):
        if not result.get(key) and source.get(key):
            result[key] = source[key]
    return result


def compile_anchors(vertices, keyframes, contacts, episodes, registry,
                    surface_contact=lambda e: False, moving=None,
                    distance=DEFAULT_DISTANCE):
    """Return patch anchors, no-slip spans, dropped feet and a JSON report.

    contacts maps frame -> saved A/B/C contact records. All arrays describe the
    immutable input fit. Source episodes and contact targets are never mutated.
    """
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError('anchor match distance must be finite and positive')
    n = len(vertices)
    kf = sorted({int(k) for k in keyframes if 0 <= int(k) < n})
    report = dict(version=VERSION, distance_m=distance, links=[], matches=[],
                  skipped_contacts=[], skipped_episodes=[], bridges=[])
    sources = [dict(e, episode_id=e.get('id')) for e in episodes]
    by_id = {e['id']: e for e in sources if e.get('id')}
    kt = defaultdict(list)
    for frame, rows in sorted(contacts.items()):
        if frame not in kf:
            continue
        counts = {part(c): sum(part(x) == part(c) for x in rows) for c in rows}
        for original in rows:
            c = enrich(original, by_id)
            f, t = part(c), target(c)
            if surface_contact(c):
                continue
            reason = None
            if not static_contact(c, moving):
                reason = 'not_static_active_contact'
            elif t is None:
                reason = 'no_finite_target'
            elif counts[f] != 1:
                reason = 'ambiguous_multiple_contacts_for_part'
            elif not (c.get('body_patch') or {}).get('vertices'):
                reason = 'no_patch_vertices'
            if reason:
                report['skipped_contacts'].append(dict(part=f, frame=frame, reason=reason))
                continue
            kt[f].append((frame, t, c['body_patch']['vertices'], c))

    # Join only consecutive fixed hand episodes. A timeline gap is never filled.
    # Use all their pinned patches on one interpolated path rather than switching
    # from one constant patch to another at a phase boundary.
    groups = []
    for e in sorted(sources, key=lambda e: (part(e), e['active_interval'][0])):
        f = part(e)
        if groups and f in HAND_PARTS and part(groups[-1][-1]) == f:
            previous = groups[-1][-1]
            end = int(previous['active_interval'][1])
            start = int(e['active_interval'][0])
            ok, reason = match(previous, e, distance, moving)
            fixed = previous.get('continuity') == e.get('continuity') == 'fixed'
            consecutive = start == end + 1
            if not consecutive:
                reason = 'gap_or_overlap'
            elif not fixed:
                reason = 'not_two_fixed_episodes'
            elif target(previous) is None or target(e) is None:
                ok, reason = False, 'no_finite_target'
            joined = bool(ok and fixed and consecutive)
            report['links'].append(dict(part=f, episodes=[previous.get('id'), e.get('id')],
                                        matched=joined, reason=reason))
            if joined:
                groups[-1].append(e)
                continue
        groups.append([e])

    anchors, slip, dropped = [], [], []

    def anchor_span(f, start, end, frames, vi, guard=False):
        frames = sorted(set(frames) | {k for k in kf if start <= k <= end})
        if not frames:
            return
        pv = np.stack([vertices[k][vi] for k in frames])
        for fr in range(start, end + 1):
            j = min(max(np.searchsorted(frames, fr, side='right') - 1, 0), len(frames) - 1)
            j2 = min(j + 1, len(frames) - 1)
            w = 0. if j2 == j or fr <= frames[j] else min(1., (fr - frames[j]) / (frames[j2] - frames[j]))
            tv = (1 - w) * pv[j] + w * pv[j2]
            t = tv.mean(0)
            if guard and np.linalg.norm(t - vertices[fr][vi].mean(0)) > .15:
                dropped.append((f, fr))
                continue
            anchors.append((f, fr, t.tolist(), vi, tv))

    def belongs(row, e):
        fr, _, _, c = row
        if not e['active_interval'][0] <= fr <= e['active_interval'][1]:
            return False, 'outside_interval'
        if episode_id(c) and e.get('id') and episode_id(c) != e['id']:
            return False, 'different_episode'
        ok, reason = match(c, e, distance, moving)
        # Legacy episodes can identify an exact surface but store their XYZ
        # only in A/B/C contacts. Within that interval, surface identity is
        # sufficient; it is not sufficient to bridge distinct episodes.
        if not ok and reason in ('insufficient_identity_or_target', 'targets_too_far'):
            if c.get('surface_id') and c.get('surface_id') == e.get('surface_id'):
                return True, 'semantic_surface_interval'
        return ok, reason

    for group in groups:
        e = group[0]
        f = part(e)
        start, end = max(0, int(e['active_interval'][0])), min(n - 1, int(group[-1]['active_interval'][1]))
        if surface_contact(e):
            continue
        # any single registry part name, side prefix optional, multi-word (left_palm, back, right_thigh_surface)
        if not static_contact(e, moving) or not re.fullmatch(r'(?:(?:left|right)_)?[a-z]+(?:_[a-z]+)*', f) or f.endswith('s') or end < start:
            report['skipped_episodes'].append(dict(episode=e.get('id'), reason='inactive_moving_or_invalid'))
            continue
        ks = []
        for row in kt.get(f, []):
            for source in group:
                ok, reason = belongs(row, source)
                if ok:
                    ks.append(row)
                    report['matches'].append(dict(part=f, frame=row[0], episode=source.get('id'), reason=reason))
                    break
        vi = ks[0][2] if ks else (registry.get(f) or {}).get('vertices')
        if not vi:
            report['skipped_episodes'].append(dict(episode=e.get('id'), reason='no_patch_vertices'))
            continue
        same = bool(ks) and max(np.linalg.norm(k[1] - ks[0][1]) for k in ks) < distance
        foot = any(k in f for k in ('sole', 'foot', 'toe'))
        spans = [(start, end)]
        if foot and len(ks) >= 2 and same and e.get('continuity') in ('fixed', 'sliding'):
            lo, hi = min(k[0] for k in ks), max(k[0] for k in ks)
            anchor_span(f, lo, hi, [k[0] for k in ks], vi)
            spans = [(start, lo - 1), (hi + 1, end)]
        if not foot and (e.get('continuity') in ('fixed', 'sliding') or (e.get('continuity') == 'unknown' and same)):
            if ks:
                anchor_span(f, start, end, [k[0] for k in ks], vi)
            else:
                report['skipped_episodes'].append(dict(episode=e.get('id'), reason='no_matching_keyframe_anchor'))
                if e.get('continuity') == 'fixed' and end > start:
                    slip.append((f, start, end, vi))
        # Existing same-target runs, including unknown-continuity contacts.
        held = {fr for g, fr, *_ in anchors if g == f}
        runs = []
        for k in ks:
            if runs and np.linalg.norm(k[1] - runs[-1][-1][1]) < distance:
                runs[-1].append(k)
            else:
                runs.append([k])
        for run in runs:
            if len(run) < 2:
                continue
            lo, hi = run[0][0], end if run[-1][0] == ks[-1][0] else run[-1][0]
            old = len(anchors)
            anchor_span(f, lo, hi, [k[0] for k in run], vi)
            anchors[old:] = [x for x in anchors[old:] if x[1] not in held]
            held.update(x[1] for x in anchors[old:])
        # Keep the planted-foot speed, minimum duration and 15 cm guard.
        for lo, hi in spans if foot else []:
            if hi - lo + 1 < 5:
                continue
            centre = vertices[lo:hi + 1][:, vi].mean(1)
            slow = np.r_[np.linalg.norm(np.diff(centre, axis=0), axis=1), 9.] < .015
            i = 0
            while i < len(slow):
                if slow[i]:
                    j = i
                    while j + 1 < len(slow) and slow[j + 1]:
                        j += 1
                    if j - i + 1 >= 5:
                        kin = [k for k in kf if lo + i <= k <= lo + j]
                        # ANCHOR_STILL_FROM_EPISODE_KF=1 (test, off by default): a still run of a FIXED contact without a keyframe inside
                        # holds the foot pose of that contact's nearest keyframe
                        if not kin and ks and e.get('continuity') == 'fixed' and os.environ.get('ANCHOR_STILL_FROM_EPISODE_KF') == '1':
                            kin = [min((k[0] for k in ks), key=lambda k: min(abs(k - (lo + i)), abs(k - (lo + j))))]
                            report.setdefault('still_from_episode_kf', []).append(dict(part=f, frames=[lo + i, lo + j], keyframe=kin[0]))
                        if kin:
                            anchor_span(f, lo + i, lo + j, kin, vi, guard=True)
                        else:
                            slip.append((f, lo + i, lo + j, vi))
                    i = j + 1
                else:
                    i += 1

    # Adjacent-keyframe fallback requires uninterrupted, compatible positive
    # episode coverage. Neither null IDs nor nearby targets bridge a release.
    for f, rows in kt.items():
        for left, right in zip(rows, rows[1:]):
            k0, t0, vi, c0 = left
            k1, t1, _, c1 = right
            if any(k0 < k < k1 for k in kf):
                continue
            ok, reason = match(c0, c1, distance, moving)
            if not ok or (f not in HAND_PARTS and np.linalg.norm(t0 - t1) >= distance):
                continue
            covered = True
            for fr in range(k0, k1 + 1):
                active = [e for e in sources if part(e) == f and e['active_interval'][0] <= fr <= e['active_interval'][1]]
                if not active or not all(match(c0, e, distance, moving)[0] and match(c1, e, distance, moving)[0] for e in active):
                    covered = False
                    break
            if not covered:
                report['bridges'].append(dict(part=f, frames=[k0, k1], matched=False, reason='gap_or_conflicting_episode'))
                continue
            held = {fr for g, fr, *_ in anchors if g == f}
            if all(fr in held for fr in range(k0, k1 + 1)):
                continue
            old = len(anchors)
            anchor_span(f, k0, k1, [k0, k1], vi)
            anchors[old:] = [x for x in anchors[old:] if x[1] not in held]
            report['bridges'].append(dict(part=f, frames=[k0, k1], matched=True, reason=reason))
    report['anchor_frames'] = {f: sorted({x[1] for x in anchors if x[0] == f}) for f in sorted({x[0] for x in anchors})}
    report['no_slip'] = [dict(part=f, frames=[lo, hi]) for f, lo, hi, _ in slip]
    report['dropped_feet'] = [dict(part=f, frame=fr) for f, fr in dropped]
    return anchors, slip, dropped, report
