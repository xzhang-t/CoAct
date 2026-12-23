"""Lightweight plan reach pre-check, before the author.

For every phase of a hypothesis plan, the contacts active together at its end must be reachable by ONE body: the closest pair of
measured object samples (object_scene_samples.json) of two simultaneous contacts may not be farther apart than the longest path the
skeleton allows between the two body parts (sum of SMPL-X template bone lengths along the kinematic chain, plus each patch's farthest
vertex from its owning joint). That bound is generous (a fully stretched chain), so only clearly impossible plans are caught; borderline
reach stays with the planner (measured scene points) and the author. No posing, no optimisation, no model call: numpy on a few hundred
points, well under a second.
    check(plan, samples, patches) -> dict(passed, failures=[...], phase_ids=[...], pairs_checked, travelled_pairs_skipped)
A contact held continuously while the body releases a contact it had when the hold began (carried plate, hand sliding on a rail) has
travelled: its pairs are skipped from then on, since its resting samples no longer locate it."""
import functools
import numpy as np
from hsi import body_contact_registry as bcr

SAMPLE_SLACK_M = 0.05   
HANDHELD_MAX_M = 1.0    # objects up to this size touched only by hands can be carried (plate, cup, box); rails / stringers are longer   # measured samples are sparse: their closest pair overestimates the true surface gap by up to ~ the spacing


@functools.lru_cache(maxsize=1)
def _template():
    d = np.load(str(bcr.PATCH_TEMPLATE), allow_pickle=True)
    v = np.asarray(d['v_template'], float); J = np.asarray(d['J_regressor'], float) @ v
    parents = np.asarray(d['kintree_table'])[0].astype(int); parents[0] = -1
    return v, J[:len(parents)], parents, np.asarray(d['weights'], float)[:, :len(parents)]


def _chain(a, b, J, parents):
    """Bone-length sum along the kinematic tree between joints a and b."""
    up = lambda j: [j] + (up(parents[j]) if parents[j] >= 0 else [])
    pa, pb = up(a), up(b); common = next(j for j in pa if j in pb)
    length = lambda path: sum(np.linalg.norm(J[j] - J[parents[j]]) for j in path[:path.index(common)])
    return float(length(pa) + length(pb))


def _part(feature, patches):
    """(owning joint, farthest patch vertex from it) of a registry body part on the template."""
    v, J, _, w = _template(); ids = np.asarray(patches[feature]['vertices'])
    joint = int(np.argmax(w[ids].sum(0)))
    return joint, float(np.linalg.norm(v[ids] - J[joint], axis=1).max())


def span(fa, fb, patches):
    """Upper bound on the distance between body parts fa and fb (m)."""
    _, J, parents, _ = _template(); (ja, ra), (jb, rb) = _part(fa, patches), _part(fb, patches)
    return _chain(ja, jb, J, parents) + ra + rb


def _closest(P, Q):
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    d = ((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return float(np.sqrt(d[i, j])), P[i].tolist(), Q[j].tolist()


def check(plan, samples, patches):
    surfaces = {s['id']: s['object_id'] for s in plan.get('surfaces', [])}
    by_object = {}
    for s in samples: by_object.setdefault(s['object_id'], []).append(s['world'])
    parts = bcr.plan_parts(plan, available=set(patches))
    contacts = {}
    for c in plan.get('contacts', []):
        feature = (parts.get(c['id']) or {}).get('feature')
        objects = {surfaces.get(h.get('surface_id')) for h in c.get('hypotheses', [])} - {None}
        points = [p for o in objects for p in by_object.get(o, [])]
        if c.get('target_kind', 'scene') == 'scene' and feature in patches and points:
            contacts[c['id']] = dict(feature=feature, objects=sorted(objects), points=points)
    failures, checked, seen = [], 0, set()
    # a contact held without a break while the body releases a contact it had when that hold began has travelled with the body (carried
    # object, or a hand sliding along a rail). Its resting samples no longer say where it is, so its pairs are not checked from then on. The
    # phase where the hold begins is still checked against the scan.
    anchor, travelled, skipped = {}, set(), []
    # a small object (samples within HANDHELD_MAX_M) touched only by hands is carried once grabbed -- only the phase where it is first held
    # is measured against its resting pose
    ext = {o: float(np.ptp(np.asarray(p, float), axis=0).max()) for o, p in by_object.items()}
    hand = lambda f: any(k in (f or '') for k in ('palm', 'hand', 'finger', 'wrist'))
    held_by = {}
    for cid, C in contacts.items():
        for o in C['objects']: held_by.setdefault(o, []).append(hand(C['feature']))
    handheld = {o for o, hs in held_by.items() if all(hs) and ext.get(o, 1e9) <= HANDHELD_MAX_M}
    first_held, phase_i = {}, 0
    for phase_i, phase in enumerate(plan.get('phases', [])):
        for c in phase.get('active_contacts_at_end', []):
            for o in (contacts[c]['objects'] if c in contacts else []):
                if o in handheld: first_held.setdefault(o, phase_i)
    for phase_i, phase in enumerate(plan.get('phases', [])):
        active = [c for c in phase.get('active_contacts_at_end', []) if c in contacts]
        carried = {o for t in travelled for o in contacts[t]['objects']}   # objects travelling with the body at the end of the last phase
        for c in list(anchor):
            if c not in active: anchor.pop(c); travelled.discard(c)
        for c in active:
            others = {o for o in active if o != c and not set(contacts[o]['objects']) & set(contacts[c]['objects'])}
            if c not in anchor: anchor[c] = others
            elif anchor[c] - set(active): travelled.add(c)
            # a grip on an object that was being carried at the end of the last phase (hand-over included) is not at its resting pose either
            if set(contacts[c]['objects']) & carried: travelled.add(c)
            if any(o in handheld and first_held.get(o, 1e9) < phase_i for o in contacts[c]['objects']): travelled.add(c)
        for i, a in enumerate(active):
            for b in active[i + 1:]:
                A, B = contacts[a], contacts[b]
                if set(A['objects']) & set(B['objects']) or A['feature'] == B['feature']: continue
                if a in travelled or b in travelled:
                    skipped.append(dict(phase_id=phase['id'], contact_ids=[a, b], travelled=sorted({a, b} & travelled))); continue
                key = tuple(sorted((a, b)))
                if key in seen: continue
                seen.add(key); checked += 1
                gap, pa, pb = _closest(A['points'], B['points']); limit = span(A['feature'], B['feature'], patches)
                if gap - SAMPLE_SLACK_M > limit:
                    failures.append(dict(phase_id=phase['id'], contact_ids=[a, b], features=[A['feature'], B['feature']],
                                         objects=[A['objects'], B['objects']], closest_gap_m=round(gap, 3), body_span_limit_m=round(limit, 3),
                                         closest_points_world=[pa, pb],
                                         text=f"{phase['id']}: {a} ({A['feature']} on {'/'.join(A['objects'])}) and {b} ({B['feature']} on "
                                              f"{'/'.join(B['objects'])}) are active together, but the closest measured points are {gap:.2f} m apart; "
                                              f"the fully stretched body allows at most {limit:.2f} m between these parts"))
    return dict(passed=not failures, failures=failures, phase_ids=sorted({f['phase_id'] for f in failures}), pairs_checked=checked, travelled_pairs_skipped=skipped,
                sample_slack_m=SAMPLE_SLACK_M, method='closest object-sample pair vs SMPL-X template chain length (upper bound)')
