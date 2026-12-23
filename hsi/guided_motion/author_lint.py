"""Pre-bake lint of authored frames + the verify check for contacts on moving assets.

author.py runs lint inside the author's retry loop (a violation goes back to the model as a readable error, like a crash);
verify.py runs moving_asset_contacts on the realized draft. Rules (each is a way an author once wrote a legal-looking but wrong draft):
 (a) mechanism: a part with a motion.controller_id may carry its own object_transforms entry only if it moves the part's centre to
     where the controller puts it (author_lib.mechanism_transforms: level or rigid); the controller must turn about the asset's
     pivot/axis.
 (b) a contact on a moving asset must be bound via surface_asset_id (+ surface_point_local), never a hand-set target_world.
 (c) an ankle-level restraint (plan function restraint at the ankle / instep / front of the ankle) may not be bound to a mid-shank
     feature (shin_surface / calf), and two contacts at the same limb station may not target points > 0.12 m apart.

 (d) body contact registry: a plan contact whose body_region is a registry id must be bound to that id (keyed on registry ids).
"""
import re
import numpy as np
from hsi.contact_surface_assets import matrix_at, contact_world, query_surface
from hsi.guided_motion.limb_contacts import owner, station, SAME_STATION_M

CENTRE_TOL_M = .01        # (a) own entry vs controller: part centre
PIVOT_TOL_M = .01         # (a) controller must keep the asset pivot fixed
ON_MOVING_M = .03         # (b) an unbound target this close to a moving face is "on" it
MOVES_M = .02             # (b) a part "moves" if its centre travels more than this over the clip
SAME_STATION_GAP_M = .12  # (c)
MID_SHANK_M = .10         # (c) station above the ankle that counts as mid-shank
TARGET_TOL_M = .02        # verify: realized target vs the transformed surface point
FOLLOW_TOL_M = .10        # verify: realized body feature vs the target
ANKLE_WORDS = re.compile(r'ankle|instep|dorsum|dorsal|top of the foot|front of the foot', re.I)


def _registry_id(region):
    from hsi import body_contact_registry as bcr
    return bool(bcr.entry(str(region)))


def _moving(parts):
    return {p['id']: p for p in parts if p.get('motion')}


def _travel(part, frames):
    cs = [matrix_at(part, f['frame'], f.get('object_transforms', {}))[:3, 3] for f in frames]
    return float(max(np.linalg.norm(c - cs[0]) for c in cs)) if cs else 0.


def lint(frames, assets=None, plan=None, model=None, registry=None, max_errors=8, geometry=True):
    """List of readable violations (empty = clean). frames: authored pose dicts (before or after binding)."""
    errors = []
    parts = (assets or {}).get('parts', []); moving = _moving(parts); ctrl_ids = {p['motion']['controller_id'] for p in moving.values()}
    # (a) mechanism convention
    bad = {}
    for f in frames:
        ot = f.get('object_transforms', {}) or {}
        for pid, p in moving.items():
            m = p['motion']; cid = m['controller_id']
            if cid not in ot: bad.setdefault((pid, 'missing'), []).append(f['frame']); continue
            t = ot[cid]; R = np.asarray(matrix_at(dict(p, center_world=[0, 0, 0], basis_columns_world=np.eye(3).tolist()), f['frame'], {cid: t}))
            pivot = np.asarray(m['pivot_world'], float); moved = R[:3, :3] @ pivot + R[:3, 3]
            ax_ok = abs(float(np.dot(np.asarray(t['axis'], float) / max(np.linalg.norm(t['axis']), 1e-12), m['axis_world']))) > .999 or abs(float(t['angle_degrees'])) % 360 < 1e-6
            if np.linalg.norm(moved - pivot) > PIVOT_TOL_M or not ax_ok: bad.setdefault((cid, 'pivot'), []).append(f['frame'])
            if pid in ot:
                own = matrix_at(p, f['frame'], {pid: ot[pid]})[:3, 3]; via = matrix_at(p, f['frame'], {cid: t})[:3, 3]
                d = float(np.linalg.norm(own - via))
                if d > CENTRE_TOL_M: bad.setdefault((pid, 'own'), []).append((f['frame'], round(d, 3), round(float(t['angle_degrees']), 1)))
    for (oid, kind), fr in list(bad.items())[:max_errors]:
        if kind == 'missing': errors.append(f'mechanism: frames {fr[:5]}...: object_transforms lacks controller {oid!r} of moving asset part; every frame needs it (author_lib.all_mechanism_transforms)')
        elif kind == 'pivot': errors.append(f'mechanism: controller {oid!r} does not rotate about its asset motion.pivot_world / axis_world (frames {fr[:5]}); use author_lib.mechanism_transforms')
        else: errors.append(f'mechanism: part {oid!r} has its own object_transforms entry that puts it {max(x[1] for x in fr):.2f} m away from where its controller '
                            f'(angle {fr[0][2]} deg at frame {fr[0][0]}) puts it, in {len(fr)} frames (first {[x[0] for x in fr[:4]]}). Controller angle and part motion '
                            f'must be the same mechanism: write both with author_lib.mechanism_transforms(context, controller_id, angle_deg).')
    # (b) contacts on moving assets must be bound
    movers = {pid: p for pid, p in moving.items() if _travel(p, frames) > MOVES_M}
    unbound = {}
    for f in frames:
        ot = f.get('object_transforms', {}) or {}
        for c in f.get('contacts', []):
            if c.get('surface_asset_id') is not None or c.get('target_body_feature'): continue
            named = {str(c.get('surface')), str(c.get('support'))} & (set(moving) | ctrl_ids)
            sup = [x.get('support') for x in f.get('constraints', []) if x.get('body_point') == c['feature'] and x.get('contact')]
            named |= set(sup) & (set(moving) | ctrl_ids)
            near = [pid for pid, p in movers.items() if abs(float(query_surface(p, np.asarray([c['target_world']], float), f['frame'], ot)['signed_distance_m'][0])) < ON_MOVING_M]
            if named or near: unbound.setdefault((c['id'], c['feature'], tuple(sorted(named | set(near)))), []).append(f['frame'])
    for (cid, feat, pids), fr in list(unbound.items())[:max_errors]:
        errors.append(f'moving-asset contact {cid} ({feat}) on {list(pids)} in frames {fr[0]}-{fr[-1]} has a hand-set target_world; bind it with '
                      f'surface_asset_id + surface_point_local (author_lib.asset_contact) so the target follows the part')
    # (c) restraints and same-station pairs
    if model is not None and registry is not None:
        regions = {x['id']: (x.get('function', ''), x.get('body_region', '')) for x in (plan or {}).get('contacts', [])}
        seen = set(); pairs = {}
        for f in frames:
            by = {}
            for c in f.get('contacts', []):
                o = owner(c['feature'])
                if not o or o[1] != 'endpoint' or c['feature'] not in registry: continue
                st = station(model, registry, c['feature']); by.setdefault(o[0], []).append((c, st))
                fn, region = regions.get(c['id'], ('', ''))
                if o[0].endswith('leg') and st > MID_SHANK_M and fn == 'restraint' and ANKLE_WORDS.search(region) and (c['id'], c['feature']) not in seen \
                        and not _registry_id(region):   # registry-id plans -> rule (d)
                    seen.add((c['id'], c['feature']))
                    errors.append(f"restraint: plan contact {c['id']} ({region!r}) is ankle-level but bound to {c['feature']}, which sits {st:.2f} m above the ankle "
                                  f"(mid-shank). Use {o[0].split('_')[0]}_instep at the restraint (author_lib.hook_under / clamp_between).")
            for limb, cs in by.items():
                for i in range(len(cs)):
                    for j in range(i + 1, len(cs)):
                        (a, sa), (b, sb) = cs[i], cs[j]; gap = float(np.linalg.norm(np.subtract(a['target_world'], b['target_world'])))
                        if abs(sa - sb) <= SAME_STATION_M and gap > SAME_STATION_GAP_M: pairs.setdefault((limb, a['feature'], b['feature']), []).append((f['frame'], round(gap, 2)))
        for (limb, fa, fb), fr in (list(pairs.items())[:max_errors] if geometry else []):
            errors.append(f'{limb}: {fa} and {fb} sit at the same limb station but their targets are up to {max(g for _, g in fr):.2f} m apart in {len(fr)} frames '
                          f'(first {fr[0][0]}); a limb is ~0.1 m thick, so this is unsatisfiable. Bind the distal restraint to the foot (instep / sole / heel).')
    # (d) body contact registry: a plan contact whose body_region IS a registry id (registry-native planner) must be realized by exactly
    # that part (bilateral gluteal: or one cheek); old free-text plans are not checked here (rule c keeps their ankle check)
    if plan:
        from hsi import body_contact_registry as bcr
        want = {c['id']: c['body_region'] for c in plan.get('contacts', []) if bcr.entry(str(c.get('body_region')))}
        wrong = {}
        for f in frames:
            for c in f.get('contacts', []):
                if c['id'] in want and c['feature'] not in bcr.allowed_features(want[c['id']]): wrong.setdefault((c['id'], c['feature']), []).append(f['frame'])
        for (cid, feat), fr in list(wrong.items())[:max_errors]:
            errors.append(f"registry: plan contact {cid} is body part {want[cid]!r} ({bcr.entry(want[cid])['description']}) but frames {fr[0]}-{fr[-1]} bind it to "
                          f"{feat!r}; use feature {want[cid]!r} (context.plan_contact_parts)")
    return errors[:max_errors * 3]


def moving_asset_contacts(frames, vertices, registry, assets, feature_point, all_frames=True, ids=None):
    """Verify: every contact on a MOVING asset, every frame: realized target == the asset's transformed surface
    point as rendered (matrix_at, same as the Blender baker) within TARGET_TOL_M, and the realized body feature within FOLLOW_TOL_M of
    it. Unbound contacts on moving parts (rule b) also fail. Returns dict(passed, reasons, rows summary)."""
    parts = {p['id']: p for p in (assets or {}).get('parts', [])}; moving = _moving(parts.values())
    rows = []
    for f in frames:
        ot = f.get('object_transforms', {}) or {}; V = vertices[int(f['frame']) - 1]
        for c in f.get('contacts', []):
            pid = c.get('surface_asset_id')
            if pid not in moving: continue
            q, n = contact_world(moving[pid], c['surface_point_local'], f['frame'], ot); expect = q + float(c.get('surface_clearance_m', 0)) * n
            real = np.asarray(c['target_world'], float)
            body = np.asarray(feature_point(V,registry,c['feature'],target=real) if c['feature'] in ('back','gluteal') else feature_point(V,registry,c['feature']))
            rows.append(dict(frame=int(f['frame']), contact_id=c['id'], feature=c['feature'], asset=pid, target_vs_surface_m=float(np.linalg.norm(real - expect)),
                             body_vs_target_m=float(np.linalg.norm(body - expect)), expected_world=expect.round(3).tolist(), target_world=real.round(3).tolist()))
    unbound = [e for e in lint(frames, assets) if e.startswith('moving-asset contact')]
    reasons = []; failing_body = []; binding_bad = []
    for key, tol, what in [('target_vs_surface_m', TARGET_TOL_M, 'contact target is off the transformed (rendered) surface point'),
                           ('body_vs_target_m', FOLLOW_TOL_M, 'body feature does not follow the moving surface')]:
        badr = [r for r in rows if (not np.isfinite(r[key]) or r[key] > tol) and (key != 'body_vs_target_m' or ids is None or r['frame'] in set(ids))]
        if key == 'body_vs_target_m': failing_body = badr
        else: binding_bad = badr
        if badr:
            w = max(badr, key=lambda r: r[key]); contact_ids = sorted({r['contact_id'] for r in badr})
            reasons.append(f"{what}: {len(badr)} contact-frames over {tol * 100:.0f} cm ({contact_ids}); worst frame {w['frame']} {w['contact_id']} {w[key]:.2f} m "
                           f"(target {w['target_world']} vs surface {w['expected_world']})")
    reasons += unbound
    def mx(k): return max([r[k] for r in rows] or [0.])
    return dict(passed=not reasons, reasons=reasons, binding_passed=not binding_bad and not unbound,
                binding_failures=binding_bad, failing_body_contacts=failing_body,
                evaluated_body_frames=sorted(set(ids)) if ids is not None else [f['frame'] for f in frames],
                intermediate_body_errors_block=False if ids is not None else True,
                n_contact_frames=len(rows), max_target_vs_surface_m=round(mx('target_vs_surface_m'), 4),
                max_body_vs_target_m=round(mx('body_vs_target_m'), 4), worst=sorted(rows, key=lambda r: -r['body_vs_target_m'])[:4],
                tolerances=dict(target_vs_surface_m=TARGET_TOL_M, body_vs_target_m=FOLLOW_TOL_M))
