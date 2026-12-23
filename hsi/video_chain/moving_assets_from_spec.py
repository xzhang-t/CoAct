"""Moving pedals of a NEW-author-flow draft for the video chain.
The author flow since 11-05 declares the crank in motion_spec.json metadata (crank: bb_world / radius_m / pedal_lateral_m; moving_objects;
proxy_parts: crank_axle cylinder + left/right_pedal_body boxes) and poses it per draft frame in frame_specs.json object_transforms
(crankset: angle_degrees about axis through origin; pedals: translation, level tread). The chain's pedal code (moving_contacts.py,
video_pedal_transforms.py, both refines) reads the older contact_surface_assets manifest. This writes that manifest for the pedals only:
  <out>/moving_assets.json version contact_surface_assets_v1; one part per pedal box, id '<pedal object>_top' (= the plan's
                                       pedal surface ids, e.g. right_pedal_top), centre / size / identity basis from the box bounds,
                                       contact_face = top (+z), motion orbit_translation about the crank (pivot = bb_world, axis =
                                       crank_axle axis), controller 'crankset'; rest pose = the proxy pose (theta 0)
  <out>/moving_asset_transforms.json scene_asset_frame_transforms_v1, draft frames: moving_contacts.pose at the frame's crank angle;
                                       checked against the draft's own pedal translation (sign of the angle chosen by it, < 2 mm)
Nothing is written into the draft. No pedals in the spec -> prints NO_MOVING_PEDALS and writes nothing.
    python -m hsi.video_chain.moving_assets_from_spec <hypothesis dir> <out dir>"""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / 'hsi')]
import moving_contacts as mc

TOL_M = 2e-3


def pedal_parts(d, meta, fs):
    """the bike-pedal path: -> (parts, {draft frame: {part: dict(matrix_world, theta_deg)}}, info) or None"""
    crank = meta.get('crank') or {}
    boxes = [p for p in meta.get('proxy_parts') or [] if p.get('primitive') == 'box' and 'pedal' in str(p.get('parent_moving_object_id', ''))]
    axle = next((p for p in meta.get('proxy_parts') or [] if p.get('primitive') == 'cylinder' and 'axle' in p['id']), None)
    # drafts without metadata.crank -- pivot = the crank-axle cylinder's centre (proxy 'inferred_crank_axle')
    bb = crank.get('bb_world') or ((axle or {}).get('center_world') if axle else None)
    if not boxes or bb is None: return None
    ot0 = next((s['object_transforms'] for s in fs if s.get('object_transforms')), {})
    ctrl = next((k for k, v in ot0.items() if 'crank' in k), 'crankset')
    axis = np.asarray((axle or {}).get('axis_world') or ot0.get(ctrl, {}).get('axis'), float); axis /= np.linalg.norm(axis)
    piv = np.asarray(bb, float)
    parts = []
    for b in boxes:
        lo, hi = np.asarray(b['bounds']['min'], float), np.asarray(b['bounds']['max'], float); obj = b['parent_moving_object_id']
        stem = re.sub(r'^inferred_', '', re.sub(r'_motion$', '', obj))   # 'inferred_left_pedal_motion' -> 'left_pedal' (plan surface left_pedal_top)
        parts.append(dict(id=f'{stem}_top', label=f'{obj} tread (inferred proxy {b["id"]})', object_id=obj, center_world=((lo + hi) / 2).tolist(), size_m=(hi - lo).tolist(),
                          basis_columns_world=np.eye(3).tolist(), contact_face=dict(axis=2, side=1), source_proxy=b['id'], geometry_status=b.get('geometry_status'),
                          motion=dict(type='orbit_translation', controller_id=ctrl, pivot_world=piv.tolist(), axis_world=axis.tolist(),
                                      note='rest pose = the motion_spec proxy pose (theta 0); level tread')))
    # draft transforms: theta = the frame's crank angle; sign checked against the draft's own pedal translation
    frames, worst = {}, {1: 0., -1: 0.}
    rows = [(int(s['frame']), s['object_transforms']) for s in fs if s.get('object_transforms') and ctrl in s['object_transforms']]
    for sgn in (1, -1):
        for f, ot in rows:
            th = sgn * float(ot[ctrl]['angle_degrees'])
            for p in parts:
                o = ot.get(p['object_id'])
                if not o: continue
                org = np.asarray(o.get('origin', p['center_world']), float)
                if not np.any(org): org = np.asarray(p['center_world'], float)   # h0 format: zero origin, translation = offset from the proxy pose
                want = org + np.asarray(o.get('translation', [0, 0, 0]), float)
                worst[sgn] = max(worst[sgn], float(np.linalg.norm(mc.pose(p, th)[0][:3, 3] - want)))
    sgn = min(worst, key=worst.get)
    assert worst[sgn] < TOL_M, f'draft pedal translations do not follow the crank (best sign {sgn}: {worst[sgn] * 1000:.1f} mm)'
    for f, ot in rows:
        th = sgn * float(ot[ctrl]['angle_degrees'])
        frames[str(f)] = {p['id']: dict(matrix_world=mc.pose(p, th)[0].tolist(), theta_deg=th) for p in parts}
    return parts, frames, dict(pedal_angle_sign=sgn, pedal_check_m=worst[sgn])


def _rot(axis, deg):
    from contact_surface_assets import rotation
    return rotation(axis, np.deg2rad(deg))


def generic_parts(d, meta, fs, used):
    """every other proxy part attached to
    a moving object the draft ANIMATES (frame_specs object_transforms). Per moving object, from its draft series:
      angle varies (> 1 deg) -> rigid_rotation about (origin, axis); q = angle; monotone when the draft turns one way >= 90 deg
      translation varies (> 1 cm) -> axis_translation along the principal direction of the translations; q = translation . axis
      neither -> skipped (not animated: no motion to transfer)
    Geometry: box bounds, or a cylinder as a box (z = cylinder axis, 2r x 2r x length); contact_face None (grasped / touched part).
    -> (parts, frames, info); every draft frame's pose is checked against the draft's own transform (< TOL_M)."""
    rows = [(int(x['frame']), x.get('object_transforms') or {}) for x in fs]; parts, frames, info = [], {}, {}
    for pp in meta.get('proxy_parts') or []:
        obj = pp.get('parent_moving_object_id')
        if not obj or pp['id'] in used: continue
        ser = [(f, ot[obj]) for f, ot in rows if obj in ot]
        if not ser: info[pp['id']] = 'no draft transform'; continue
        ang = np.array([float(o.get('angle_degrees', 0)) for _, o in ser]); tr = np.array([o.get('translation', [0, 0, 0]) for _, o in ser], float)
        if pp.get('primitive') == 'box':
            lo, hi = np.asarray(pp['bounds']['min'], float), np.asarray(pp['bounds']['max'], float); c = (lo + hi) / 2; B = np.eye(3); size = hi - lo
        elif pp.get('primitive') == 'cylinder':
            z = np.asarray(pp['axis_world'], float); z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.] if abs(z[2]) < .9 else [1., 0, 0]); x /= np.linalg.norm(x)
            B = np.stack([x, np.cross(z, x), z], 1); c = np.asarray(pp['center_world'], float); size = np.array([2 * pp['radius_m'], 2 * pp['radius_m'], pp['length_m']])
        else: info[pp['id']] = f'primitive {pp.get("primitive")} not supported'; continue
        o0 = ser[0][1]; models = []
        # draft centre per frame: T = A @ T_rest, A = rotation about origin + translation (contact_surface_assets.matrix_at)
        want = np.array([np.asarray(o['origin'], float) + np.asarray(o.get('translation', [0, 0, 0]), float) + _rot(o['axis'], float(o.get('angle_degrees', 0))) @ (c - np.asarray(o['origin'], float)) for _, o in ser])
        if np.ptp(ang) > 1.:
            axis = np.asarray(o0['axis'], float); axis /= np.linalg.norm(axis); dif = np.diff(ang)
            models.append((dict(type='rigid_rotation', controller_id=obj, pivot_world=list(map(float, o0['origin'])), axis_world=axis.tolist(),
                                monotone=bool(np.ptp(ang) >= 90 and (np.all(dif >= -.5) or np.all(dif <= .5))),
                                # one-way draft turn -> the video must turn at least as much (moving_contacts.estimate_crank ramp)
                                **(dict(min_turn_deg=float(abs(ang[-1] - ang[0])), turn_direction=float(np.sign(ang[-1] - ang[0])))
                                   if np.ptp(ang) >= 90 and (np.all(dif >= -.5) or np.all(dif <= .5)) else {}),
                                note='q = draft angle_degrees about axis through origin; rest = proxy pose (q 0)'), ang))
        dc = want - c
        if np.ptp(np.linalg.norm(dc, axis=1)) > .01:   # the part centre slides (foosball rod: push/pull + spin about its own axis = slide for contact)
            u = np.linalg.svd(dc - dc.mean(0), full_matrices=False)[2][0]; u = u if (dc[-1] - dc[0]) @ u >= 0 else -u
            models.append((dict(type='axis_translation', controller_id=obj, axis_world=u.tolist(), monotone=False,
                                note='q = part-centre displacement . axis (m); spin about the axis ignored for contact; rest = proxy pose (q 0)'), dc @ u))
        if not models: info[pp['id']] = 'not animated in the draft'; continue
        part = None
        for motion, q in models:
            cand = dict(id=pp['id'], label=f'{pp["id"]} ({pp.get("primitive")} proxy of moving object {obj})', object_id=obj, center_world=c.tolist(), size_m=size.tolist(),
                        basis_columns_world=B.tolist(), contact_face=None, source_proxy=pp['id'], geometry_status=pp.get('geometry_status'), motion=motion)
            worst = max(float(np.linalg.norm(mc.pose(cand, qf)[0][:3, 3] - w)) for qf, w in zip(q, want))
            if worst < TOL_M: part = cand; break
        if part is None: info[pp['id']] = f'no motion model reproduces the draft centres ({", ".join(m["type"] for m, _ in models)}; best {worst * 1000:.1f} mm): skipped'; continue
        for (f, o), qf in zip(ser, q): frames.setdefault(str(f), {})[part['id']] = dict(matrix_world=mc.pose(part, qf)[0].tolist(), theta_deg=float(qf))
        parts.append(part); info[pp['id']] = f'{part["motion"]["type"]} q range {np.ptp(q):.3g}, check {worst * 1000:.2f} mm'
    return parts, frames, info


def carried_parts(meta, fs, with_proxy):
    """a moving object with its own scan bounds and no proxy part (the iron: a scan fragment
    the draft moves by object_transforms) is a CARRIED part -- box = its bounds, contact_face None; in the video it rests until the hand
    grasps it, then follows the grasping limb (moving_contacts.estimate_carried). Only objects the draft actually moves (> 1 cm or 1 deg).
    Draft frames: the draft's own transform (matrix_at convention) of the box."""
    rows = [(int(x['frame']), x.get('object_transforms') or {}) for x in fs]; parts, frames, info = [], {}, {}
    for mo in meta.get('moving_objects') or []:
        oid = mo.get('id'); b = mo.get('bounds')
        if not b or oid in with_proxy: continue
        ser = [(f, ot[oid]) for f, ot in rows if oid in ot]
        if not ser: info[oid] = 'no draft transform'; continue
        lo, hi = np.asarray(b['min'], float), np.asarray(b['max'], float); c = (lo + hi) / 2
        Ts = []
        for f, o in ser:
            R = _rot(o['axis'], float(o.get('angle_degrees', 0))); org = np.asarray(o['origin'], float)
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = org + np.asarray(o.get('translation', [0, 0, 0]), float) + R @ (c - org); Ts.append((f, T))
        mv = max(float(np.linalg.norm(T[:3, 3] - c)) for _, T in Ts); rot = max(float(np.abs(T[:3, :3] - np.eye(3)).max()) for _, T in Ts)
        if mv < .01 and rot < .02: info[oid] = 'not moved in the draft'; continue
        # the draft's per-frame rotation (rotvec about the draft origin) over its carried span (first..last frame it differs from rest), and
        # the lowest centre height it reaches -- the video pose uses the rotation of the matched draft frame and never goes lower than that
        # height
        from scipy.spatial.transform import Rotation as Rot
        rv = [Rot.from_matrix(T[:3, :3]).as_rotvec().tolist() for _, T in Ts]
        moved = [i for i, (_, T) in enumerate(Ts) if np.linalg.norm(T[:3, 3] - c) > 1e-3 or np.abs(T[:3, :3] - np.eye(3)).max() > 1e-2]
        parts.append(dict(id=oid, label=f'{oid} (carried scan fragment)', object_id=oid, center_world=c.tolist(), size_m=(hi - lo).tolist(), basis_columns_world=np.eye(3).tolist(),
                          contact_face=None, source_proxy=None, geometry_status='scan_fragment_bounds',
                          motion=dict(type='carried', controller_id=oid, pivot_world=list(map(float, ser[0][1]['origin'])), draft_rotvec=rv,
                                      draft_active=[moved[0], moved[-1]] if moved else None, min_center_z=float(min(T[2, 3] for _, T in Ts)),
                                      note='rest = scan pose; video: position follows the grasping limb from the first grasp frame, rotation = the '
                                           'draft rotation of the matched draft frame (carried spans mapped linearly), centre never below its lowest draft height')))
        for f, T in Ts: frames.setdefault(str(f), {})[oid] = dict(matrix_world=T.tolist(), theta_deg=float(np.linalg.norm(T[:3, 3] - c)))
        info[oid] = f'carried, draft max move {mv * 100:.1f} cm'
        parts[-1]['_draft'] = (ser, Ts)
    assemblies(parts, info)
    for p in parts: p.pop('_draft', None)
    return parts, frames, info


def assemblies(parts, info, tol=1e-3):
    """carried objects that the draft moves as ONE thing -- the
    same horizontal translation in every draft frame (the jack: tiller, pump base, load slices share the tow; the tiller adds its own swing
    about the pivot, the load its own lift) -- become an ASSEMBLY: motion type 'assembly', one controller for the group. Each part keeps its
    full draft pose per draft frame (draft_frames / draft_matrices); in the video the pose of the matched draft frame is replayed
    (video_to_draft, filled by convert from the keyframe matching) and the group's horizontal tow follows the hand along the draft's tow
    direction (moving_contacts.estimate_assembly). A lone carried object (the iron) stays 'carried'."""
    car = [p for p in parts if p['motion']['type'] == 'carried' and p.get('_draft')]
    xy = {p['id']: np.array([np.asarray(o.get('translation', [0, 0, 0]), float)[:2] for _, o in p['_draft'][0]]) for p in car}
    fr = {p['id']: [f for f, _ in p['_draft'][0]] for p in car}; groups_ = []
    for p in car:
        g = next((g for g in groups_ if fr[g[0]['id']] == fr[p['id']] and np.abs(xy[g[0]['id']] - xy[p['id']]).max() < tol), None)
        (g.append(p) if g is not None else groups_.append([p]))
    for g in groups_:
        if len(g) < 2: continue
        gid = 'assembly_' + g[0]['id']; shift = np.c_[xy[g[0]['id']], np.zeros(len(xy[g[0]['id']]))]
        for p in g:
            ser, Ts = p['_draft']
            p['label'] = f'{p["id"]} (part of {gid}: draft-replayed, tow follows the hand)'
            o0 = ser[0][1]; ax = np.asarray(o0['axis'], float); ax /= np.linalg.norm(ax)
            # the draft pose decomposed as rotation about (origin, axis) by draft_angle, then lift (translation z) and the common horizontal
            # shift -- the video side rebuilds it with the angle from the hand, the lift from the pumping and the tow/turn from the hand
            # (estimate_assembly)
            p['motion'] = dict(type='assembly', controller_id=gid, draft_frames=[int(f) for f, _ in ser], draft_matrices=[np.round(T, 6).tolist() for _, T in Ts],
                               draft_shift=np.round(shift, 6).tolist(), members=[q['id'] for q in g], video_to_draft=None,
                               origin_world=list(map(float, o0['origin'])), axis_world=ax.tolist(),
                               draft_angle=[float(o.get('angle_degrees', 0)) for _, o in ser], draft_lift=[float(np.asarray(o.get('translation', [0, 0, 0]), float)[2]) for _, o in ser],
                               note='video pose = draft pose of the matched draft frame (video_to_draft, linear between matched keyframes) with the '
                                    'group tow (draft_shift, horizontal, common to all members) replaced by the hand displacement along the draft tow direction')
            info[p['id']] = f'assembly {gid} ({len(g)} parts), draft tow {np.linalg.norm(shift[-1]) * 100:.1f} cm'


def aliases(parts, frames, fs, plan):
    """contact_ids / surface_ids of each part: a draft contact whose target stays on a posed part (median box distance <= 5 cm over the
    frames it exists in, and it follows the part when the part moves) is bound to the CLOSEST such part only; its plan surfaces come along."""
    best = {}
    for p in parts:
        hits = {}
        for x in fs:
            Tf = (frames.get(str(int(x['frame']))) or {}).get(p['id'])
            if not Tf: continue
            T = np.asarray(Tf['matrix_world'])[None]
            for c in x.get('contacts', []):
                if c.get('target_world') is None: continue
                dist = float(mc.box_distance(p, T, np.asarray(c['target_world'], float)[None, None])[0, 0]); hits.setdefault(c['id'], []).append((dist, T[0, :3, 3], np.asarray(c['target_world'], float)))
        for cid, h in hits.items():
            dd = np.array([x[0] for x in h]); pc = np.array([x[1] for x in h]); tc = np.array([x[2] for x in h])
            moves = np.ptp(np.linalg.norm(pc - pc[0], axis=1)) > .02
            follows = (not moves) or np.ptp(np.linalg.norm(tc - tc[0], axis=1)) > .5 * np.ptp(np.linalg.norm(pc - pc[0], axis=1))
            med = float(np.median(dd))
            if med <= .05 and follows and (cid not in best or med < best[cid][1]): best[cid] = (p['id'], med)
    for p in parts:
        cids = sorted(c for c, (pid, _) in best.items() if pid == p['id'])
        p['contact_ids'] = cids
        p['surface_ids'] = sorted({hy.get('surface_id') for c in (plan or {}).get('contacts', []) if c.get('id') in cids for hy in c.get('hypotheses', []) if hy.get('surface_id')})
    return parts


def convert(hyp, out):
    hyp, out = Path(hyp), Path(out); ex = json.loads((hyp / 'run_config.json').read_text())['example']; d = hyp / 'draft' / ex
    meta = json.loads((d / 'motion_spec.json').read_text()).get('metadata') or {}; fs = json.loads((d / 'frame_specs.json').read_text())
    plan = json.loads((hyp / 'planner/interaction_plan.json').read_text()) if (hyp / 'planner/interaction_plan.json').exists() else {}
    ped = pedal_parts(d, meta, fs); parts, frames, info = (list(ped[0]), dict(ped[1]), dict(ped[2])) if ped else ([], {}, {})
    used = {p['source_proxy'] for p in parts}
    # the pedal path consumed the pedal boxes; the crank arms / axle of a pedal crank add no contact surface
    if ped: used |= {pp['id'] for pp in meta.get('proxy_parts') or [] if any(k in pp['id'] for k in ('crank', 'axle'))}
    gp, gf, gi = generic_parts(d, meta, fs, used); parts += gp; info.update(gi)
    cp, cf, ci = carried_parts(meta, fs, {pp.get('parent_moving_object_id') for pp in meta.get('proxy_parts') or []}); parts += cp; info.update(ci)
    for f, v in cf.items(): frames.setdefault(f, {}).update(v)
    for f, v in gf.items(): frames.setdefault(f, {}).update(v)
    if not parts: print('NO_MOVING_PARTS', d, info); return None
    # assemblies replay the draft at the matched draft frame -> the chain's keyframe matching (draft frame, video frame) pairs
    cfgp = out.resolve().parent / 'audit_config.json'   # out may not exist yet ('..' would not resolve)
    if any(p['motion']['type'] == 'assembly' for p in parts) and cfgp.exists():
        mf = json.loads(cfgp.read_text()).get('matching_file')
        if mf and Path(mf).exists():
            pairs = sorted((int(k['video_frame']), int(k['keyframe'])) for k in json.loads(Path(mf).read_text())['keyframes'])
            for p in parts:
                if p['motion']['type'] == 'assembly': p['motion']['video_to_draft'] = [list(x) for x in pairs]
    aliases(parts, frames, fs, plan)
    # the hand target on a grasped part (carried / assembly) = the draft's own grip point per hand (feature), expressed in the part's frame
    # (mean over the draft frames of that contact) -- not the nearest point of the part's scan bounding box (the tiller box is 32x50x84 cm:
    # the palm sat inside it, 10-12 cm from the grip bar, and counted as touching)
    for p in parts:
        if p['motion']['type'] not in ('carried', 'assembly') or not p.get('contact_ids'): continue
        acc = {}
        for x in fs:
            Tf = (frames.get(str(int(x['frame']))) or {}).get(p['id'])
            if not Tf: continue
            Ti = np.linalg.inv(np.asarray(Tf['matrix_world'], float))
            for c in x.get('contacts', []):
                if c.get('id') in p['contact_ids'] and c.get('target_world') is not None and c.get('feature'):
                    acc.setdefault(c['feature'], []).append((Ti @ np.r_[np.asarray(c['target_world'], float), 1.])[:3])
        if acc: p['grip_points'] = {k: np.round(np.mean(v, 0), 5).tolist() for k, v in acc.items()}
    man = dict(version='contact_surface_assets_v1', units='metres', coordinate_system='world_z_up', fps=30, inspection={}, unresolved=[], parts=parts,
               source=str(d / 'motion_spec.json'), conversion=info,
               note='moving_assets_from_spec.py: moving parts of a new-author-flow draft (proxy_parts + object_transforms; pedals + any animated part)')
    tr = dict(version='scene_asset_frame_transforms_v1', frame_domain='draft', units='metres', coordinate_system='world_z_up', frames=frames, conversion=info, source=str(d / 'frame_specs.json'))
    if ped: tr.update(angle_sign=ped[2]['pedal_angle_sign'], max_check_error_m=ped[2]['pedal_check_m'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'moving_assets.json').write_text(json.dumps(man, indent=1)); (out / 'moving_asset_transforms.json').write_text(json.dumps(tr, indent=1))
    print('MOVING_ASSETS', out / 'moving_assets.json', [(p['id'], p['motion']['type'], p['contact_ids'], p['surface_ids']) for p in parts], 'draft frames', len(frames), info, flush=True)
    return out / 'moving_assets.json'


if __name__ == '__main__':
    convert(sys.argv[1], sys.argv[2])
