"""author_lib: vetted, case-agnostic helpers for authored draft motion (authored_motion.py may `import author_lib`).

.
Every helper is parameterised by the case's own data (asset ids, sample points, plan contact ids, body features). The two bugs this fixes
were "a different, legal-looking way" of writing the same thing:
  * a moving part whose object_transforms disagreed with its controller (sole targets stayed at the rest pedal while the pedal turned)
    -> mechanism_transforms writes ONE convention for the controller and all its parts; asset_contact derives targets from it;
  * an ankle-level restraint bound to a mid-shank feature (shin_surface) -> hook_under/clamp_between bind instep (+ calf).
All returned values are plain lists/dicts/floats (JSON-safe). Coordinates: metres, world Z up; facing F, U=[0,0,1], anatomical left
L=cross(U,F); model columns [L,U,F]; positive pitches lean forward / point the toes down (runtime convention).
Tiny synthetic usage (made-up ids and numbers):
    import author_lib as lib
    T = lib.mechanism_transforms(context, 'wheel_ctrl', 90.0) # controller + its parts, one convention
    c = lib.asset_contact(context, 'c_foot_step', 'left_sole', 'step_a', lib.face_point(context, 'step_a'), T)
    hook = lib.hook_under(context, 'left', 'c_ankle_bar', [0.0, 1.0, 0.5], facing_xy=[0, 1], toe_pitch_deg=30)
"""
import math
import numpy as np
from hsi.contact_surface_assets import contact_world as _contact_world, rotation as _rotation_rad

U = np.array([0., 0., 1.])
SIDES = ('left', 'right')
LIMB_ORDER = ('left_leg', 'right_leg', 'left_arm', 'right_arm')


# ------------------------------------------------------------------ safe lookup
_NO_ATTR = ('load', 'save', 'savez', 'savez_compressed', 'fromfile', 'tofile', 'loadtxt', 'savetxt', 'memmap', 'ctypeslib')


def get(obj, key, default=None):
    """obj[key] for a dict (default when missing), else the public attribute obj.key (default when missing). authored code
    may not call getattr with a computed name (author.validate_source); this is the vetted replacement. Private (_x) and file-access
    names raise."""
    if isinstance(obj, dict): return obj.get(key, default)
    if not isinstance(key, str) or key.startswith('_') or key in _NO_ATTR: raise ValueError(f'lib.get: attribute {key!r} is not allowed')
    return getattr(obj, key, default)


# ------------------------------------------------------------------ small math
def unit(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v)); return v / n if n > 1e-12 else v


def smoothstep(x):
    """0..1 -> 0..1 with zero slope at both ends (x is clipped)."""
    x = min(1., max(0., float(x))); return x * x * (3. - 2. * x)


def segment(t, a, b):
    """Normalised progress of t inside [a, b] (clipped), e.g. smoothstep(segment(f, 10, 20))."""
    return 1. if b <= a and t >= b else (0. if b <= a else min(1., max(0., (t - a) / float(b - a))))


def lerp(a, b, s):
    return (np.asarray(a, float) * (1. - s) + np.asarray(b, float) * s).tolist()


def catmull_rom(keys, t):
    """Interpolate [(time, value), ...] (values scalars or vectors) through every key; clamped outside the key range."""
    ts = [float(k[0]) for k in keys]; vs = [np.asarray(k[1], float) for k in keys]
    if t <= ts[0]: return vs[0].tolist()
    if t >= ts[-1]: return vs[-1].tolist()
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t); u = (t - ts[i]) / (ts[i + 1] - ts[i])
    p0, p1, p2 = vs[max(i - 1, 0)], vs[i], vs[i + 1]; p3 = vs[min(i + 2, len(vs) - 1)]
    return (0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)).tolist()


def rotation(axis, degrees):
    """3x3 rotation about axis (right hand), degrees -- the same formula the baker and contact_surface_assets use."""
    return _rotation_rad(axis, math.radians(degrees))


def facing_frame(facing_xy):
    """(L, U, F) unit vectors for a horizontal facing direction."""
    F = unit([facing_xy[0], facing_xy[1], 0.]); return np.cross(U, F), U.copy(), F


def body_rotation(facing_xy, pitch_deg=0.):
    """The runtime's world rotation of a part pitched about anatomical left: base @ rot(x, pitch). Positive = forward / toes down."""
    L, Uu, F = facing_frame(facing_xy); return np.column_stack([L, Uu, F]) @ rotation([1, 0, 0], pitch_deg)


def foot_rotation(facing_xy, toe_pitch_deg=0.):
    """foot_rotation_world for a leg constraint (columns L, U, F of the foot); toe_pitch_deg > 0 points the toes down."""
    return body_rotation(facing_xy, toe_pitch_deg).tolist()


# ------------------------------------------------------------------ supplied assets and moving mechanisms
def _assets(context):
    return (context.get('contact_surface_assets') or {}).get('parts', [])


def asset_part(context, part_id):
    for p in _assets(context):
        if p['id'] == part_id: return p
    raise KeyError(f'no contact_surface_assets part {part_id!r}; known: {[p["id"] for p in _assets(context)]}')


def controllers(context):
    """{controller_id: [part ids]} for every supplied asset with motion."""
    out = {}
    for p in _assets(context):
        if p.get('motion'): out.setdefault(p['motion']['controller_id'], []).append(p['id'])
    return out


def rigid_transform(origin, axis, angle_deg=0., translation=(0., 0., 0.)):
    """One object_transforms entry: x -> R(axis, angle) (x - origin) + origin + translation."""
    return dict(origin=[float(x) for x in origin], axis=unit(axis).tolist(), angle_degrees=float(angle_deg), translation=[float(x) for x in translation])


def hinge_transform(pivot, axis, angle_deg):
    """Door / lid / lever / crank rotation about a fixed axis through pivot."""
    return rigid_transform(pivot, axis, angle_deg)


def slide_transform(direction, distance_m, axis=(0., 0., 1.)):
    """Pure translation along direction (drawer, seat carriage, belt patch)."""
    return rigid_transform([0, 0, 0], axis, 0., unit(direction) * float(distance_m))


def mechanism_transforms(context, controller_id, angle_deg, level=True):
    """object_transforms entries for a supplied rotating mechanism (asset motion.type orbit_translation) at crank angle angle_deg.
    THE convention (lint-checked): the controller rotates rigidly by angle_deg about the asset's motion.pivot_world / axis_world
    (translation 0). Each part of this controller gets its own entry that moves its centre to exactly where the controller puts it:
    level=True keeps the part's orientation (pedal treads stay level: angle 0, translation=(R-I)(centre-pivot)); level=False copies the
    controller (rigid with the crank). Body targets on these parts must come from asset_contact with the SAME dict.
    Returns {controller_id: entry, part_id: entry, ...}; merge dicts of several controllers with dict.update."""
    parts = [p for p in _assets(context) if (p.get('motion') or {}).get('controller_id') == controller_id]
    if not parts: raise KeyError(f'no supplied asset has motion.controller_id {controller_id!r}; controllers: {sorted(controllers(context))}')
    m = parts[0]['motion']; pivot = np.asarray(m['pivot_world'], float); axis = unit(m['axis_world']); R = rotation(axis, angle_deg)
    out = {controller_id: rigid_transform(pivot, axis, angle_deg)}
    for p in parts:
        if np.linalg.norm(np.asarray(p['motion']['pivot_world'], float) - pivot) > 1e-6 or abs(float(unit(p['motion']['axis_world']) @ axis)) < .9999:
            raise ValueError(f'parts of controller {controller_id} disagree on pivot/axis ({p["id"]})')
        c = np.asarray(p['center_world'], float)
        out[p['id']] = rigid_transform(pivot, axis, 0., (R - np.eye(3)) @ (c - pivot)) if level else rigid_transform(pivot, axis, angle_deg)
    return out


def all_mechanism_transforms(context, angles_deg, level=True):
    """object_transforms for EVERY supplied controller; angles_deg = {controller_id: degrees} (missing controllers stay at 0)."""
    out = {}
    for cid in controllers(context): out.update(mechanism_transforms(context, cid, float(angles_deg.get(cid, 0.)), level))
    return out


def moving_object_declarations(context, level=True, evidence='supplied contact_surface_assets mechanism; transforms from author_lib.mechanism_transforms'):
    """metadata.moving_objects entries whose ids match the keys of all_mechanism_transforms (no bounds: no scan fragment is moved)."""
    ids = []
    for cid, pids in controllers(context).items(): ids += [cid] + list(pids)
    return [dict(id=i, evidence=evidence) for i in ids]


def angle_schedule(n_frames, start_frame, degrees_per_frame, ramp_frames=0, start_angle=0., stop_frame=None):
    """Per-frame mechanism angle, list index f-1 for frame f: constant start_angle until start_frame, a linear speed ramp over
    ramp_frames, then degrees_per_frame (sign = direction) until stop_frame (inclusive; default the last frame), constant after."""
    stop = n_frames if stop_frame is None else int(stop_frame); a = float(start_angle); out = []
    for f in range(1, n_frames + 1):
        if start_frame < f <= stop:
            k = f - start_frame; a += degrees_per_frame * (min(1., k / float(ramp_frames)) if ramp_frames > 0 else 1.)
        out.append(a)
    return out


def face_point(context, part_id, u=0., v=0.):
    """Local point on the part's contact_face from fractional in-face coordinates u, v in [-1, 1] (0, 0 = face centre). u, v run
    along the two other box axes in increasing axis order. Always inside the finite face, so binding never rejects it."""
    p = asset_part(context, part_id); h = np.asarray(p['size_m'], float) / 2; ax = p['contact_face']['axis']; q = np.zeros(3)
    q[ax] = p['contact_face']['side'] * h[ax]; o = [i for i in range(3) if i != ax]
    q[o[0]] = max(-1., min(1., float(u))) * h[o[0]]; q[o[1]] = max(-1., min(1., float(v))) * h[o[1]]
    return q.tolist()


def asset_surface_point(context, part_id, local_point=None, object_transforms=None, frame=1, clearance_m=0.):
    """(world point, world normal) of local_point on the part's contact face under object_transforms, computed by the SAME function
    the runtime binding, the baker and verification use. object_transforms=None for a static part."""
    p = asset_part(context, part_id)
    if p.get('motion') and not (object_transforms or {}).get(p['id'], (object_transforms or {}).get(p['motion']['controller_id'])):
        raise ValueError(f'{part_id} moves: pass this frame\'s object_transforms (mechanism_transforms / all_mechanism_transforms)')
    q, n = _contact_world(p, local_point, frame, object_transforms or {})
    return (q + float(clearance_m) * n).tolist(), n.tolist()


def asset_contact(context, contact_id, feature, part_id, local_point=None, object_transforms=None, frame=1, fixed=False, clearance_m=0., evidence=''):
    """Contact record bound to a supplied asset (surface_asset_id + surface_point_local). target_world is the transformed surface point;
    the runtime re-derives it from the binding, so it never drifts from the rendered part. Use for EVERY contact on a moving part."""
    local = face_point(context, part_id) if local_point is None else [float(x) for x in local_point]
    t, n = asset_surface_point(context, part_id, local, object_transforms, frame, clearance_m)
    return dict(id=contact_id, feature=feature, target_world=t, fixed=bool(fixed), geometry_status='inferred', surface_asset_id=part_id,
                surface_point_local=local, surface_clearance_m=float(clearance_m), surface_normal_world=n,
                evidence=evidence or f'bound to asset {part_id} contact face')


# ------------------------------------------------------------------ scene samples
def samples(context):
    """{sample_id: (world np.array, normal np.array)} from context.measurements.uniform_view_samples."""
    out = {}
    for s in (context.get('measurements') or {}).get('uniform_view_samples', []):
        out[int(s['sample_id'])] = (np.asarray(s['world'], float), unit(s['normal']))
    return out


def prompt_context(context):
    """Copy of context for the PROMPT only: uniform_view_samples as a compact rounded table (world mm, normal 0.01, no face index).
    the samples were ~70% of the request (147 KB -> 39 KB);
    the author code still receives the full-precision dict samples at run time, so only the model's view is rounded."""
    m = context.get('measurements') or {}
    rows = m.get('uniform_view_samples')
    if not rows or not isinstance(rows[0], dict): return context
    out = dict(context); out['measurements'] = dict(m)
    r = lambda v, n: [round(float(x), n) for x in v]
    if 'object_id' in rows[0]:   # object_scene_samples
        out['measurements']['uniform_view_samples'] = dict(
            format='PROMPT VIEW ONLY: rows [sample_id, object_id, visible (1/0), uv, world (m, 1 mm), normal (0.01)]. At run time '
                   'context.measurements.uniform_view_samples is the full-precision list of dicts {sample_id, object_id, visible, uv, world, '
                   'normal}; use lib.surface_point / lib.samples.',
            rows=[[int(s['sample_id']), s['object_id'], int(s['visible']), r(s['uv'], 3), r(s['world'], 3), r(s['normal'], 2)] for s in rows])
        return out
    out['measurements']['uniform_view_samples'] = dict(
        format='PROMPT VIEW ONLY: rows [sample_id, uv, world (m, 1 mm), normal (0.01)]. At run time context.measurements.uniform_view_samples '
               'is the full-precision list of dicts {sample_id, uv, world, normal, source_face_index}; use lib.surface_point / lib.samples.',
        rows=[[int(s['sample_id']) if 'sample_id' in s else i, r(s['uv'], 3), r(s['world'], 3), r(s['normal'], 2)] for i, s in enumerate(rows)])
    return out


def surface_point_normal(context, sample_ids, offset=(0., 0., 0.)):
    """(point [x, y, z], unit normal [x, y, z]): mean world point (+ explicit small offset) and mean normal of the given current samples."""
    S = samples(context); pts = [S[i] for i in sample_ids if i in S]
    if not pts: raise KeyError(f'none of the samples {list(sample_ids)} is in the current measurements')
    return (np.mean([p for p, _ in pts], 0) + np.asarray(offset, float)).tolist(), unit(np.mean([n for _, n in pts], 0)).tolist()


def surface_point(context, sample_ids, offset=(0., 0., 0.)):
    """[x, y, z]: mean world point (+ explicit small offset) of the given current samples -- a target computed from evidence.
    returns the POINT only; the normal is lib.surface_point_normal(...)[1]."""
    return surface_point_normal(context, sample_ids, offset)[0]


def floor_point(context, xy, up_min=.97, k=4, max_z=None, objects=None):
    """[x, y, z] on the floor below xy: inverse-distance mean height of the k nearest up-facing samples (optionally below max_z).
    objects: only samples of these object_ids."""
    S = samples(context); rows = (context.get('measurements') or {}).get('uniform_view_samples') or []
    oid = {int(r['sample_id']): r.get('object_id') for r in rows if isinstance(r, dict) and 'sample_id' in r}
    def ok(i): return objects is None or oid.get(i) in objects
    up = [(w, i) for i, (w, n) in S.items() if n[2] >= up_min and (max_z is None or w[2] <= max_z)]
    fl = [(w, i) for w, i in up if ok(i)] or ([] if objects is not None else up)
    if not fl: raise ValueError('no up-facing floor samples' + (f' on {objects}' if objects is not None else ''))
    xy = np.asarray(xy, float)[:2]; d = sorted(((float(np.linalg.norm(w[:2] - xy)), float(w[2])) for w, _ in fl))[:k]
    wts = [1. / max(e, .03) ** 2 for e, _ in d]; return [float(xy[0]), float(xy[1]), sum(a * z for a, (_, z) in zip(wts, d)) / sum(wts)]


# ------------------------------------------------------------------ record builders (exact runtime schema)
def scene_contact(contact_id, feature, target_world, fixed=True, geometry_status='measured', evidence=''):
    """Contact on the static scan / a static asset given by a world point you computed from samples."""
    return dict(id=contact_id, feature=feature, target_world=[float(x) for x in target_world], fixed=bool(fixed), geometry_status=geometry_status, evidence=evidence)


def leg_constraint(side, sole_target, pole_world, contact=False, support=None, toe_pitch_deg=0., foot_rotation_world=None):
    c = dict(limb=side + '_leg', body_point=side + '_sole', target_world=[float(x) for x in sole_target], contact=bool(contact), support=support,
             pole_world=unit(pole_world).tolist(), pitch=float(toe_pitch_deg))
    if foot_rotation_world is not None: c['foot_rotation_world'] = np.asarray(foot_rotation_world, float).tolist()
    return c


def arm_constraint(side, palm_target, pole_world, finger_direction, palm_normal=None, contact=False, support=None):
    c = dict(limb=side + '_arm', body_point=side + '_palm', target_world=[float(x) for x in palm_target], contact=bool(contact), support=support,
             pole_world=unit(pole_world).tolist(), finger_direction=unit(finger_direction).tolist())
    if palm_normal is not None: c['palm_normal'] = unit(palm_normal).tolist()
    return c


def ordered_constraints(*constraints):
    """The four limb constraints in the required order left_leg, right_leg, left_arm, right_arm (any input order)."""
    by = {c['limb']: c for c in constraints}
    if sorted(by) != sorted(LIMB_ORDER): raise ValueError(f'need exactly one constraint per limb {LIMB_ORDER}, got {sorted(by)}')
    return [by[k] for k in LIMB_ORDER]


# ------------------------------------------------------------------ body geometry (template offsets supplied in context.body_feature_offsets)
def _offsets(context):
    o = context.get('body_feature_offsets')
    if not o: raise KeyError('context.body_feature_offsets missing')
    return o


def endpoint_for_feature(context, feature, feature_target, rotation_world):
    """Sole/palm target that puts `feature` (a foot/hand feature, or any feature of that limb's distal segment) on feature_target when
    the foot/hand has world rotation rotation_world (foot_rotation(...) or body_rotation(...)). Exact for the rigid distal segment."""
    o = _offsets(context); f = o['features'][feature]; ep = f['endpoint']; R = np.asarray(rotation_world, float)
    return (np.asarray(feature_target, float) + R @ (np.asarray(o['endpoints'][ep], float) - np.asarray(f['offset_LUF'], float))).tolist()


def pelvis_for_feature(context, feature, target, facing_xy, pelvis_pitch_deg=0., seated=True):
    """pelvis_world that puts a pelvis-rigid feature (gluteal, left_gluteal, right_gluteal) on target for this facing / pelvis pitch.
    seated=True uses the buttock offset with hips flexed ~90 deg (sitting); False the standing rest offset (lying flat / standing)."""
    f = _offsets(context)['features'].get(feature)
    if not f or f['endpoint'] != 'pelvis': raise ValueError(f'{feature} is not pelvis-rigid; use gluteal / left_gluteal / right_gluteal')
    off = f.get('offset_LUF_seated', f['offset_LUF']) if seated else f['offset_LUF']
    return (np.asarray(target, float) - body_rotation(facing_xy, pelvis_pitch_deg) @ np.asarray(off, float)).tolist()


REGION_FEATURES = ('back', 'gluteal')   # = align3d/body_contact_surface.FEATURES: any skin point of the region may touch
REGION_RADIUS_M = .15                     # = abc_config metric.contact.seat_tangential_cm: tangential freedom on the support surface


def region_support(context, contact_id, feature, sample_ids, offset=(0., 0., 0.), fixed=True, geometry_status='measured', evidence=''):
    """a REGION contact for back / gluteal on a support
    surface (seat top, backrest front, mattress, floor). target_world = lib.surface_point of the samples (+ offset); the contact also
    records the measured surface normal. Downstream (runtime feedback, A/B/C, scoring) the contact is satisfied when ANY skin point of the
    back / buttock region touches the support plane within REGION_RADIUS_M of the target: only the gap along the surface normal is closed.
    So pose the trunk for the action (upright, reclined, slouched) and do not bend the spine or pitch the pelvis to hit the point."""
    if feature not in REGION_FEATURES: raise ValueError(f'region_support is for {REGION_FEATURES}; use scene_contact for {feature}')
    point, normal = surface_point_normal(context, sample_ids, offset)
    c = scene_contact(contact_id, feature, point, fixed, geometry_status, evidence or f'{feature} region on samples {list(sample_ids)}')
    c.update(surface_normal=[float(x) for x in normal], region_radius_m=REGION_RADIUS_M); return c


def seat_support(context, contact_id, seat_point, facing_xy, pelvis_pitch_deg=0., feature='gluteal', sink_m=0., fixed=True, geometry_status='measured', evidence=''):
    """Seated support: (contact, pelvis_world). seat_point is ON the seat surface (from samples or asset_surface_point); sink_m > 0
    lowers the pelvis into a soft cushion. Exact for hips flexed ~90 deg (~1-2 cm otherwise); include the returned contact in the
    frame: the runtime's gluteal feedback closes the residual by moving the pelvis."""
    pel = np.asarray(pelvis_for_feature(context, feature, seat_point, facing_xy, pelvis_pitch_deg, seated=True)) - np.array([0, 0, sink_m])
    c = scene_contact(contact_id, feature, seat_point, fixed, geometry_status, evidence)
    if feature in REGION_FEATURES: c.update(surface_normal=[0., 0., 1.], region_radius_m=REGION_RADIUS_M)   # a seat is a region (up)
    return c, pel.tolist()


# ------------------------------------------------------------------ limb restraints (feet hooked under bars / rollers / pads)
def hook_under(context, side, contact_id, underside_point, facing_xy, toe_pitch_deg=30., fixed=True, geometry_status='inferred', evidence=''):
    """Ankle-level restraint: the INSTEP (dorsal midfoot, moves with the ankle) presses up against underside_point (a point ON the
    underside of a bar / roller / pad). Never shin_surface: that is mid-shank (~0.28 m above the ankle).
    Returns dict(contact, sole_target, foot_rotation_world, pitch) -> leg_constraint(side, r['sole_target'], pole,
    toe_pitch_deg=r['pitch'], foot_rotation_world=r['foot_rotation_world'])."""
    R = body_rotation(facing_xy, toe_pitch_deg); feat = side + '_instep'
    return dict(contact=scene_contact(contact_id, feat, underside_point, fixed, geometry_status, evidence or f'{feat} under the restraint underside'),
                sole_target=endpoint_for_feature(context, feat, underside_point, R), foot_rotation_world=R.tolist(), pitch=float(toe_pitch_deg))


def clamp_between(context, side, upper_id, upper_underside_point, lower_id, lower_top_point, facing_xy, toe_pitch_deg=30., fixed=True,
                  geometry_status='inferred', evidence='', lower_part='calf'):
    """Leg locked between an upper restraint (instep under it, drives the foot) and a lower support (calf on it, mid-shank).
    The calf contact is reported only by the runtime (the most distal contact drives the limb): pose the knee (pole/pelvis) so the
    calf really reaches lower_top_point. Returns hook_under's dict plus 'contacts' [instep, calf] and 'spacing' diagnostics.
    body contact registry: lower_part = the plan's registry part on the lower support ('calf' default, or 'achilles')."""
    r = hook_under(context, side, upper_id, upper_underside_point, facing_xy, toe_pitch_deg, fixed, geometry_status, evidence)
    calf = scene_contact(lower_id, f'{side}_{lower_part}', lower_top_point, fixed, geometry_status, evidence or f'{side}_{lower_part} on the lower support top')
    st = _offsets(context)['features'][f'{side}_{lower_part}'].get('station_m')
    r.update(contacts=[r['contact'], calf], spacing=dict(upper_to_lower_m=float(np.linalg.norm(np.subtract(upper_underside_point, lower_top_point))),
                                                         calf_station_above_ankle_m=st))
    return r


# ------------------------------------------------------------------ gait and grasp
def step_arc(start, end, u, lift_m=.08):
    """Swing-foot position at progress u in [0, 1] (smoothstep along the line, sine lift)."""
    s = smoothstep(u); p = np.asarray(start, float) * (1 - s) + np.asarray(end, float) * s
    p[2] += lift_m * math.sin(math.pi * min(1., max(0., u))); return p.tolist()


def foot_track(t, plants, lift_m=.08):
    """Foot along a list of plants [(frame_lift, frame_land, from_point, to_point), ...] sorted in time; planted between swings.
    Returns (position, planted bool, swing progress u or None)."""
    last = plants[0][2]
    for a, b, p0, p1 in plants:
        if t <= a: return [float(x) for x in last], True, None
        if t < b:
            u = (t - a) / float(b - a); return step_arc(p0, p1, u, lift_m), False, u
        last = p1
    return [float(x) for x in last], True, None


def grasp(context, side, contact_id, finger_direction, pole_world, palm_normal=None, part_id=None, local_point=None, object_transforms=None,
          frame=1, target_world=None, fixed=True, evidence=''):
    """Hand grasp: (contact, arm_constraint). On a supplied asset pass part_id (+ local_point, + object_transforms when it moves):
    the contact is bound via surface_asset_id. Otherwise pass target_world computed from samples."""
    feat = side + '_palm'
    if part_id is not None: c = asset_contact(context, contact_id, feat, part_id, local_point, object_transforms, frame, fixed, 0., evidence)
    elif target_world is not None: c = scene_contact(contact_id, feat, target_world, fixed, 'measured', evidence)
    else: raise ValueError('grasp needs part_id or target_world')
    return c, arm_constraint(side, c['target_world'], pole_world, finger_direction, palm_normal, True, part_id or contact_id)
