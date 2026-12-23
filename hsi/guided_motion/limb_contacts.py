"""Which limb endpoint a contact feature drives, its station along the limb, and the limb-drift gate.
shared by runtime.solve_pose (which contact drives a limb endpoint when several do) and
verify.py (realized endpoint vs authored target). Routing is exactly runtime.solve_pose's keyword routing.
"""
import numpy as np

PELVIS = ('gluteal', 'back', 'chest_surface', 'thigh_surface')
LEG = ('sole', 'heel', 'instep', 'calf', 'knee', 'shin')
SAME_STATION_M = .03   # contacts this close in station share the endpoint (mean delta)
DRIFT_HARD_M = .10     # multi-contact limb: realized endpoint vs authored target


_ANCHORS = {}


def feature_point(V, registry, feature, target=None):
    """Contact point of a registry feature in pose V.
    Default: the patch-vertex mean (unchanged). With contact_points.mode == 'surface' (env CONTACT_POINT=surface, or env ABC_CONFIG selecting
    abc_config.json defaults.contact_point 'surface'): the patch's skin anchor (align3d/contact_points.py; palm / sole keep the centroid;
    bilateral gluteal = mean of the two cheek skin points -- authoring has no surface normal, so the lower-cheek rule of the loss is not used)."""
    ids = registry[feature]['vertices']
    try: import contact_points
    except ImportError:
        import sys; sys.path.append(str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'align3d')); import contact_points
    if target is not None:
        import body_contact_surface
        record=dict(body_part=feature,target_position_world=np.asarray(target).tolist(),body_patch=registry[feature])
        if body_contact_surface.enabled(record):return body_contact_surface.query(np.asarray(V),record)['point']
    if contact_points.mode() != 'surface' or feature in contact_points.CENTROID_FEATURES: return V[ids].mean(0)
    if feature not in _ANCHORS: _ANCHORS[feature] = contact_points.anchors(feature, ids, registry)
    return contact_points.point(np.asarray(V), ids, _ANCHORS[feature])


def _registry():
    """hsi/body_contact_registry."""
    try: from hsi import body_contact_registry as bcr
    except ImportError:
        import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2])); from hsi import body_contact_registry as bcr
    return bcr


def owner(feature):
    """None for pelvis features, else (limb, 'mid' | 'endpoint') as runtime.solve_pose routes the contact feedback.
    the body contact registry's routing (registry ids: identical to the keywords below for every legacy feature, test_body_contact_registry;
    new parts abdomen / lower_back -> pelvis, *_achilles -> leg, *_forearm / *_index_tip -> arm); keyword routing for any other name."""
    r = _registry().route(feature)
    if r is not False: return r
    if any(k in feature for k in PELVIS): return None
    side = 'left' if feature.startswith('left_') else 'right'; leg = any(k in feature for k in LEG)
    return side + ('_leg' if leg else '_arm'), ('mid' if ('knee_surface' in feature or 'elbow_surface' in feature) else 'endpoint')


def station(model, registry, feature):
    """Template distance (m) from the limb's distal joint (ankle / wrist) back up the shank / forearm; 0 = on the foot / hand."""
    cache = model.setdefault('_stations', {})
    if feature not in cache:
        v = np.asarray(model['v_template']); J = model['J_regressor'] @ v; limb = owner(feature)[0]; s = 0 if limb.startswith('left') else 1
        mid, dist = (4 + s, 7 + s) if limb.endswith('leg') else (18 + s, 20 + s)
        ax = J[dist] - J[mid]; L = float(np.linalg.norm(ax)); c = v[registry[feature]['vertices']].mean(0)
        cache[feature] = float(max(0., 1 - np.dot(c - J[mid], ax) / L ** 2) * L)
    return cache[feature]


def feature_locations(model, registry):
    """Plain-language location of every leg/arm feature for the author.
    (body contact registry): every registry part -> its registry description + usage (the same text the planner chose the id from);
    names outside the registry keep the generated station text."""
    out = {}; bcr = _registry()
    for f in registry:
        if bcr.enabled() and bcr.entry(f):
            out[f] = bcr.location_text(f); continue
        o = owner(f)
        if not o or o[1] != 'endpoint': continue
        st = station(model, registry, f); joint = 'ankle' if o[0].endswith('leg') else 'wrist'
        out[f] = (f'{registry[f].get("definition", f)}; on the {"foot" if joint == "ankle" else "hand"} (moves rigidly with the {joint})' if st < .02 else
                  f'{registry[f].get("definition", f)}; {st:.2f} m above the {joint} (mid-{"shank" if joint == "ankle" else "forearm"}), NOT at the {joint}')
    return out


def limb_drift(frames, vertices, registry, model, ids, limit=DRIFT_HARD_M):
    """Per frame and limb with endpoint contacts: realized endpoint (its body_point patch) vs the AUTHORED endpoint target, plus each
    contact feature's error. Gate (selected frames): a limb with >= 2 endpoint contacts may not drift > limit; there the authored
    endpoint encodes how the author meant to satisfy them all, and a large drift means the contacts conflict. Single-contact limbs
    only warn (authors often leave the free sole loose while a calf/heel contact places the leg)."""
    rows = []
    for p in frames:
        f = int(p['frame']); V = vertices[f - 1]; by = {}
        for c in p.get('contacts', []):
            o = owner(c['feature'])
            if o and o[1] == 'endpoint': by.setdefault(o[0], []).append(c)
        for con in p['constraints']:
            cs = by.get(con['limb']); bp = con.get('body_point')
            if not cs or bp not in registry: continue
            real = V[registry[bp]['vertices']].mean(0); target = np.asarray(con['target_world'], float)
            feats = []
            for c in cs:
                t = np.asarray(c['target_world'], float)
                if c.get('target_body_feature'): t = feature_point(V, registry, c['target_body_feature']) + np.asarray(c.get('offset_world', [0, 0, 0]))
                pt = feature_point(V, registry, c['feature'],target=t)
                feats.append(dict(contact_id=c['id'], feature=c['feature'], station_m=round(station(model, registry, c['feature']), 3), target_world=t.round(3).tolist(),
                                  realized_world=pt.round(3).tolist(), error_m=round(float(np.linalg.norm(pt - t)), 4)))
            rows.append(dict(frame=f, limb=con['limb'], body_point=bp, authored_target=target.round(3).tolist(), realized_endpoint=real.round(3).tolist(),
                             drift_m=round(float(np.linalg.norm(real - target)), 4), n_endpoint_contacts=len(cs), features=feats))
    sel = [r for r in rows if r['frame'] in set(ids)]; multi = [r for r in sel if r['n_endpoint_contacts'] >= 2]; single = [r for r in sel if r['n_endpoint_contacts'] == 1]
    allmulti = [r for r in rows if r['n_endpoint_contacts'] >= 2]
    conflicts = []
    for r in sorted(multi, key=lambda r: -r['drift_m']):
        if r['drift_m'] <= limit or len(conflicts) >= 6: continue
        fs = r['features']; txt = (f"frame {r['frame']} {r['limb']}: {len(fs)} contacts ({', '.join(x['feature'] + ' ' + str(x['station_m']) + ' m above the distal joint, error ' + format(x['error_m'], '.2f') + ' m' for x in fs)}) "
                                   f"move the same endpoint {r['body_point']}; it ended {r['drift_m']:.2f} m from the authored target")
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                gap = float(np.linalg.norm(np.subtract(fs[i]['target_world'], fs[j]['target_world'])))
                if abs(fs[i]['station_m'] - fs[j]['station_m']) <= SAME_STATION_M and gap > .12:
                    txt += f"; {fs[i]['feature']} and {fs[j]['feature']} sit at the SAME limb station but their targets are {gap:.2f} m apart (a limb is ~0.1 m thick): unsatisfiable"
        conflicts.append(txt + '. Bind each restraint to the feature that actually sits there (registry contact_feature_locations, e.g. instep for an ankle-level restraint).')
    top = lambda rs, n: [dict(r) for r in sorted(rs, key=lambda r: -r['drift_m'])[:n]]
    return dict(limit_m=limit, max_multi_contact_limb_drift_m=max([r['drift_m'] for r in multi] or [0.]), worst_multi_contact=top(multi, 4),
                failing_multi_contact=[dict(r) for r in multi if r['drift_m'] > limit],
                max_single_contact_endpoint_drift_m=max([r['drift_m'] for r in single] or [0.]), worst_single_contact=top(single, 2),
                all_frames_max_multi_contact_limb_drift_m=max([r['drift_m'] for r in allmulti] or [0.]),
                all_frames_drifting=sorted({r['frame'] for r in allmulti if r['drift_m'] > limit}), conflicts=conflicts,
                note='realized limb endpoint vs the authored endpoint target; gate only on selected frames and limbs with >= 2 endpoint contacts')


def body_feature_offsets(model, registry):
    """Template offsets for author_lib: each foot/hand feature relative to its distal joint
    (ankle / wrist) and each pelvis-rigid feature relative to the pelvis joint, in model coordinates [L, U, F]; plus the IK endpoint
    patches (procedural_ik.PATCHES sole/palm) relative to the same joints. Lets author_lib place the sole/palm/pelvis so that a
    chosen feature lands on its target for a given foot/hand/pelvis rotation."""
    from hsi.guided_motion.procedural_ik import PATCHES
    v = np.asarray(model['v_template']); J = model['J_regressor'] @ v
    jid = dict(left_leg=7, right_leg=8, left_arm=20, right_arm=21)
    ends = {f'{s}_{k}': (v[PATCHES[f'{s}_{k}']].mean(0) - J[jid[s + ('_leg' if k == 'sole' else '_arm')]]).round(5).tolist() for s in ('left', 'right') for k in ('sole', 'palm')}
    feats = {}
    for f in registry:
        # registry: the feature's contact point (feature_point: patch mean, or its registry skin point under CONTACT_POINT=surface), so
        # author_lib places the SAME point the runtime feedback and the optimizer use
        c = feature_point(v, registry, f); o = owner(f)
        if o is None:
            if 'gluteal' in f: feats[f] = dict(endpoint='pelvis', offset_LUF=(c - J[0]).round(5).tolist())
            continue
        if o[1] != 'endpoint': continue
        feats[f] = dict(endpoint=o[0].split('_')[0] + ('_sole' if o[0].endswith('leg') else '_palm'), offset_LUF=(c - J[jid[o[0]]]).round(5).tolist(),
                        station_m=round(station(model, registry, f), 3))
    if 'posedirs' in model and 'weights' in model:
        # seated variant of the pelvis-rigid features: buttock skin slides back/up with hip flexion (rest offset is 6-7 cm off when seated)
        from hsi.guided_motion.procedural_ik import solve
        seat = dict(pelvis_world=[0., 0., .55], facing_xy=[0., 1.], pelvis_pitch=0., spine_angles=[0., 0., 0.], head_pitch=0., finger_curl=[0., 0.],
                    constraints=[dict(limb=f'{s}_leg', body_point=f'{s}_sole', target_world=[x, .45, 0.], pole_world=[0., 1., 0.]) for s, x in (('left', -.1), ('right', .1))] +
                                [dict(limb=f'{s}_arm', body_point=f'{s}_palm', target_world=[x, .1, .45], pole_world=[0., -1., 0.], finger_direction=[0., 0., -1.]) for s, x in (('left', -.3), ('right', .3))])
        r = solve(model, seat); Fw = np.array([0., 1., 0.]); Uw = np.array([0., 0., 1.]); base = np.column_stack([np.cross(Uw, Fw), Uw, Fw])   # [L, U, F]
        for f, d in feats.items():
            if d['endpoint'] == 'pelvis': d['offset_LUF_seated'] = (base.T @ (feature_point(r['vertices'], registry, f) - r['joints'][0])).round(5).tolist()
    return dict(frame='model coordinates [L, U, F] of the rest template (offset_LUF_seated: hips/knees ~90 deg); world = rotation_world @ offset', endpoints=ends, features=feats)
