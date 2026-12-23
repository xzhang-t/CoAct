"""Moving contact surfaces follow the MOTION, not the draft timeline.

Rotating group = the contact_surface_assets parts sharing one motion controller (pedal treads: same pivot + axis, rest poses 180 deg
apart). Crank angle theta(t) is read off the motion itself:
  per frame, each sole on a pedal gives an estimated pedal centre (patch centre minus the tread half-thickness + clearance along the
  face normal); theta = weighted least squares of those centres against the rest radial vectors rotated about the crank axis
  (closed form, one atan2 for both feet; one foot alone also works); IRLS down-weights a foot that is off its pedal (Cauchy, 6 cm);
  then unwrap, monotone in the dominant direction (weighted isotonic regression), Gaussian smoothing (1.5 frames), held outside the
  pedal episodes.
Convention = contact_surface_assets.matrix_at / the draft's object_transforms: theta in degrees about motion.axis_world through
motion.pivot_world, 0 = rest pose of the manifest. The tread is posed as the schema's 'orbit_translation' (centre orbits, basis kept,
i.e. a level tread on a free spindle) -- the draft's object_transforms rotate the box too, which turns the 'top' face upside down at
180 deg; for contact the level tread is used and the foot keeps its own pitch.
Belts (translating surfaces): the manifest schema has only 'orbit_translation' so far; belt_offset is the structure for a
velocity-along-axis estimate, not wired into the refine.
numpy only (used from the gvhmr env refine/scorer and the light site builder)."""
import json, re
from pathlib import Path
import numpy as np
from contact_surface_assets import rotation

CAUCHY_M, SMOOTH_SIGMA, IRLS_ITERS = .06, 1.5, 4
GRIP_GAP = 15   # assembly: frames between grasp episodes that still count as one grip


def find_manifest(hypothesis=None, example=None, scene_assets=None, draft_dir=None):
    """contact_surface_assets.json of a case: explicit path, <draft_dir>/, <hypothesis>/draft/<example>/, or the only one under <hypothesis>/draft/*/."""
    for p in [scene_assets, draft_dir and Path(draft_dir) / 'contact_surface_assets.json',
              hypothesis and example and Path(hypothesis) / 'draft' / example / 'contact_surface_assets.json']:
        if p and Path(p).exists(): return Path(p)
    if hypothesis:
        c = sorted(Path(hypothesis).glob('draft/*/contact_surface_assets.json'))
        if len(c) == 1: return c[0]
    return None


# three motion types, one controller
# value q per controller (degrees for the rotations, metres for the slide), q = 0 = the manifest rest pose:
#  orbit_translation the part centre orbits the pivot about axis_world, basis kept (level pedal tread on a free spindle)
#  rigid_rotation the whole part rotates about axis_world through pivot_world (handwheel handles, levers, doors, knobs)
#  axis_translation the part translates by q along axis_world (drawers, sliders, carriages)
# Parts may carry aliases: surface_ids / contact_ids (plan surfaces / draft contact ids bound to the part; moving_assets_from_spec.py).
# contact_face None = a grasped / touched part with no single support face (target = nearest point of the box, no face offset).
#  carried a free object moved by the hand (iron, cup, box): rest pose until the first grasp frame, then the grasping limb's
#  displacement since that frame (orientation kept = the user's held-prop rule), held after release
#  assembly several carried scan pieces the draft moves as one thing (pallet jack: tiller + base + load): each replays its own
#  draft pose at the matched draft frame; the common horizontal tow follows the hand (estimate_assembly)
MOTION_TYPES = ('orbit_translation', 'rigid_rotation', 'axis_translation', 'carried', 'assembly')
REVOLUTE = ('orbit_translation', 'rigid_rotation')


def moving_parts(manifest):
    return {p['id']: p for p in manifest['parts'] if (p.get('motion') or {}).get('type') in MOTION_TYPES}


def part_for_contact(manifest, cid):
    """draft / plan contact id -> moving part id (contact_ids alias), else None."""
    hit = [k for k, p in moving_parts(manifest).items() if cid and cid in (p.get('contact_ids') or [])]
    return hit[0] if len(hit) == 1 else None


def part_for_surface(manifest, sid):
    """episode surface id -> moving part id: exact ('right_pedal_tread') or by stem ('s_right_pedal_top' -> right_pedal*)."""
    mp = moving_parts(manifest); sid = sid or ''
    if sid in mp: return sid
    alias = [k for k, p in mp.items() if sid and sid in (p.get('surface_ids') or [])]
    if len(alias) == 1: return alias[0]
    stem = re.sub(r'_(top|tread|face|surface)$', '', re.sub(r'^s_', '', sid))
    hit = [k for k in mp if stem and (k.startswith(stem) or stem.startswith(k))]
    return hit[0] if len(hit) == 1 else None


def groups(manifest):
    """controller id -> part ids (one crank)."""
    g = {}
    for k, p in moving_parts(manifest).items(): g.setdefault(p['motion'].get('controller_id') or k, []).append(k)
    return g


def face_normal(part):
    f = part.get('contact_face')
    if not f: return np.zeros(3)
    return np.asarray(part['basis_columns_world'], float)[:, f['axis']] * f['side']


def face_offset(part, clearance=0.):
    """limb patch centre -> part centre offset along the face normal (0 for a grasped part without a contact face)."""
    f = part.get('contact_face')
    if not f: return np.zeros(3)
    return (np.asarray(part['size_m'])[f['axis']] / 2 + clearance) * face_normal(part)


def pose(part, theta_deg):
    """(n,4,4) poses of the part at controller values q (theta_deg: degrees for the rotations, metres for axis_translation).
    orbit_translation: centre rotated about the pivot, basis kept (level tread); rigid_rotation: centre and basis rotated;
    axis_translation: centre moved by q along the axis."""
    th = np.atleast_1d(np.asarray(theta_deg, float)); m = part['motion']; typ = m.get('type', 'orbit_translation')
    c = np.asarray(part['center_world'], float); B = np.asarray(part['basis_columns_world'], float)
    T = np.tile(np.eye(4), (len(th), 1, 1)); T[:, :3, :3] = B
    if typ in ('carried', 'assembly'): T[:, :3, 3] = c; return T                    # rest pose (the motion comes from estimate_carried's poses)
    if typ == 'axis_translation':
        u = np.asarray(m['axis_world'], float); u = u / np.linalg.norm(u); T[:, :3, 3] = c + th[:, None] * u; return T
    piv = np.asarray(m['pivot_world'], float)
    for i, t in enumerate(th):
        R = rotation(m['axis_world'], np.deg2rad(t)); T[i, :3, 3] = piv + R @ (c - piv)
        if typ == 'rigid_rotation': T[i, :3, :3] = R @ B
    return T


def face_target(part, T, points, clearance=0.):
    """Projection of points (n,3) onto the posed finite contact face (+clearance along its normal), per frame pose T (n,4,4)."""
    h = np.asarray(part['size_m']) / 2; f = part.get('contact_face')
    loc = np.einsum('nij,ni->nj', T[:, :3, :3], np.asarray(points) - T[:, :3, 3]); q = np.clip(loc, -h, h)
    if not f: return np.einsum('nij,nj->ni', T[:, :3, :3], q) + T[:, :3, 3]          # grasped part: nearest point of the box
    q[:, f['axis']] = f['side'] * h[f['axis']]
    return np.einsum('nij,nj->ni', T[:, :3, :3], q) + T[:, :3, 3] + np.einsum('nij,j->ni', T[:, :3, :3], clearance * _local_normal(f))


def grip_target(part, T, feature, points, clearance=0.):
    """hand target on a grasped part: the draft grip point of this hand (part.grip_points[feature], part frame) posed by T (n,4,4);
    without one, the nearest point of the posed box (face_target)."""
    g = (part.get('grip_points') or {}).get(feature)
    if g is None: return face_target(part, T, points, clearance)
    return np.einsum('nij,j->ni', T[:, :3, :3], np.asarray(g, float)) + T[:, :3, 3]


def feature_of(vi, patches):
    """registry feature whose patch vertices are vi (None if none)."""
    key = tuple(int(v) for v in vi)
    return next((k for k, p in (patches or {}).items() if tuple(int(v) for v in (p.get('vertices') or [])) == key), None)


def tread_point(part, T, local_point=None, clearance=0.):
    """the draft binding's contact point (contact_surface_assets.contact_world + clearance) on the posed part T (n,4,4) -> (n,3):
    surface_point_local (face centre when None) with its face-axis coordinate set onto the contact face, plus clearance along the posed face normal."""
    h = np.asarray(part['size_m']) / 2; f = part.get('contact_face'); q = np.zeros(3) if local_point is None else np.asarray(local_point, float).copy()
    if not f: return np.einsum('nij,j->ni', T[:, :3, :3], q) + T[:, :3, 3]
    q[f['axis']] = f['side'] * h[f['axis']]
    return np.einsum('nij,j->ni', T[:, :3, :3], q + clearance * _local_normal(f)) + T[:, :3, 3]


def _local_normal(f):
    n = np.zeros(3); n[f['axis']] = f['side']; return n


def box_distance(part, T, points):
    """Unsigned outside distance (0 inside) of points (n,k,3) to the posed box T (n,4,4) -> (n,k)."""
    h = np.asarray(part['size_m']) / 2; loc = np.einsum('nij,nki->nkj', T[:, :3, :3], np.asarray(points) - T[:, None, :3, 3])
    return np.linalg.norm(np.maximum(np.abs(loc) - h, 0), axis=-1)


def _pav(y, w):
    """weighted isotonic (non-decreasing) regression, pool adjacent violators"""
    v, ww, n_ = [], [], []
    for yi, wi in zip(y, w):
        v.append(yi); ww.append(wi); n_.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            W = ww[-2] + ww[-1]; v[-2] = (v[-2] * ww[-2] + v[-1] * ww[-1]) / W; ww[-2] = W; n_[-2] += n_[-1]; v.pop(); ww.pop(); n_.pop()
    return np.repeat(v, n_)


def _gauss(x, s):
    if s <= 0 or len(x) < 3: return x
    r = int(np.ceil(3 * s)); k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    return np.convolve(np.pad(x, r, mode='edge'), k, mode='valid')


def estimate_crank(manifest, verts, feet, clearance=0., cauchy=CAUCHY_M, smooth=SMOOTH_SIGMA):
    """theta(t) of one crank from a motion.
    verts (n,V,3) world; feet = [(part_id, patch vertex ids, active (n) bool), ...] (soles on the crank's pedals).
    -> dict(theta_deg (n), theta_raw_deg (n) per-frame LS (nan where no foot), weight (n), direction (+1/-1 about axis_world),
            residual_cm {part: (n) 3D distance estimated pedal centre -> posed pedal centre, nan off-episode}, poses {part: (n,4,4)},
            active (n) any foot in episode, rpm)."""
    P = moving_parts(manifest); n = len(verts); parts = [P[f[0]] for f in feet]; m0 = parts[0]['motion']
    if m0.get('type') == 'axis_translation': return estimate_slide(manifest, verts, feet, clearance, smooth)
    if m0.get('type') == 'carried': return estimate_carried(manifest, verts, feet, smooth)
    if m0.get('type') == 'assembly': return estimate_assembly(manifest, verts, feet, m0['controller_id'], smooth)
    prescribed = False
    u = np.asarray(m0['axis_world'], float); u /= np.linalg.norm(u); piv = np.asarray(m0['pivot_world'], float)
    est, rho, rhoX, act = [], [], [], []  # noqa
    for (pid, vi, a), p in zip(feet, parts):
        off = face_offset(p, clearance)
        q = verts[:, vi].mean(1) - off - piv; q -= np.outer(q @ u, u); est.append(q)            # estimated pedal centre, in the crank plane
        r = np.asarray(p['center_world'], float) - piv; r -= (r @ u) * u; rho.append(r); rhoX.append(np.cross(u, r)); act.append(np.asarray(a, bool))
    est, act = np.stack(est), np.stack(act); W = act.astype(float)
    for _ in range(IRLS_ITERS):
        cs = sum(W[k] * (est[k] @ rho[k]) for k in range(len(feet))); sn = sum(W[k] * (est[k] @ rhoX[k]) for k in range(len(feet)))
        th = np.arctan2(sn, cs)
        res = np.stack([np.linalg.norm(est[k] - (np.cos(th)[:, None] * rho[k] + np.sin(th)[:, None] * rhoX[k]), axis=1) for k in range(len(feet))])
        W = act / (1 + (res / cauchy) ** 2)
    wt = W.sum(0); live = act.any(0) & (wt > 1e-3)
    out = np.zeros(n); idx = np.nonzero(live)[0]
    if len(idx):
        un = np.unwrap(th[idx]); inc = np.diff(un); s = 1. if (inc * wt[idx][1:]).sum() >= 0 else -1.
        # monotone only for continuously turning controllers (cranks, handwheels; manifest motion.monotone, default True); a lever / door
        # swings back and forth -> weighted Gaussian only
        mono = s * _pav(s * un, wt[idx]) if m0.get('monotone', True) else un
        full = np.interp(np.arange(n), idx, mono)                                                  # gaps inside: linear; outside: held
        a0, a1 = idx[0], idx[-1]; full[a0:a1 + 1] = _gauss(full[a0:a1 + 1], smooth); full[:a0] = full[a0]; full[a1 + 1:] = full[a1]
        # a continuously turning controller whose draft turns min_turn_deg (manifest motion.min_turn_deg / turn_direction, set by
        # moving_assets_from_spec for one-way draft rotations) but whose video fit turns less -> constant-speed ramp of min_turn_deg over
        # the contact frames from the fitted start angle (the refine then moves the hand around the handle); outside held. Pedal manifests
        # have no min_turn_deg (unchanged).
        mt = m0.get('min_turn_deg')
        if mt and abs(np.rad2deg(full[a1] - full[a0])) < mt and a1 > a0:
            dsg = float(m0.get('turn_direction') or (1. if full[a1] >= full[a0] else -1.)); ramp = full[a0] + dsg * np.deg2rad(mt) * (np.arange(a0, a1 + 1) - a0) / (a1 - a0)
            full[a0:a1 + 1] = ramp; full[a1 + 1:] = ramp[-1]; s = dsg; prescribed = True
        out = full
    else: s = 1.
    deg = np.rad2deg(out); poses = {f[0]: pose(P[f[0]], deg) for f in feet}
    resid = {}
    for k, (pid, vi, a) in enumerate(feet):
        c = poses[pid][:, :3, 3] - piv; c -= np.outer(c @ u, u); resid[pid] = np.where(act[k], np.linalg.norm(est[k] - c, axis=1) * 100, np.nan)
    span = (idx[-1] - idx[0]) if len(idx) > 1 else 0
    rawd = np.full(n, np.nan)
    if len(idx): rawd[idx] = np.rad2deg(np.unwrap(th[idx]))
    return dict(theta_deg=deg, theta_raw_deg=rawd, weight=wt, direction=s, prescribed=prescribed,
                residual_cm=resid, poses=poses, active=act.any(0),
                rpm=float(abs(deg[idx[-1]] - deg[idx[0]]) / 360 / (span / 30.) * 60) if span else 0.)


def estimate_carried(manifest, verts, feet, smooth=SMOOTH_SIGMA):
    """pose of a carried object from the grasping limb(s): displacement d(t) = 0 before the first grasp frame; while grasped it follows
    the mean limb patch centre (each new grasp run continues from the held displacement); held after release; Gaussian in time.
    Orientation = rest (basis kept). theta_deg = |d| (m) for the reports; poses {part: (n,4,4)}; disp (n,3)."""
    P = moving_parts(manifest); n = len(verts); act = np.stack([np.asarray(a, bool) for _, _, a in feet]); on = act.any(0)
    c = np.stack([verts[:, vi].mean(1) for _, vi, _ in feet]); W = act.astype(float); wt = np.maximum(W.sum(0), 1e-9)
    palm = (W[..., None] * c).sum(0) / wt[:, None]
    d = np.zeros((n, 3)); held = np.zeros(3); prev = False; ref = None
    for t in range(n):
        if on[t]:
            if not prev: ref = palm[t] - held
            d[t] = palm[t] - ref
        else: d[t] = held
        held = d[t]; prev = on[t]
    if smooth > 0: d = np.stack([_gauss(d[:, j], smooth) for j in range(3)], 1)
    poses = {}
    for pid, _, _ in feet:
        m = P[pid]['motion']; c = np.asarray(P[pid]['center_world'], float); B = np.asarray(P[pid]['basis_columns_world'], float)
        T = np.tile(np.eye(4), (n, 1, 1)); T[:, :3, :3] = B; T[:, :3, 3] = c + d
        # rotation = the draft's rotation at the matched draft frame (video grasp span <-> draft carried span, linear), about the draft
        # pivot carried with the hand; the centre never goes below its lowest draft height (no sinking into the board)
        if m.get('draft_rotvec') and m.get('draft_active') and on.any():
            from scipy.spatial.transform import Rotation as Rot
            R = Rot.from_rotvec(np.asarray(m['draft_rotvec'], float)).as_matrix(); d0, d1 = m['draft_active']; t = np.nonzero(on)[0]; t0, t1 = t[0], t[-1]
            df = np.clip(d0 + (np.arange(n) - t0) / max(t1 - t0, 1) * (d1 - d0), 0, len(R) - 1)
            lo = np.floor(df).astype(int); hi = np.minimum(lo + 1, len(R) - 1); w = (df - lo)[:, None]
            rv = Rot.from_matrix(R[lo]).as_rotvec() * (1 - w) + Rot.from_matrix(R[hi]).as_rotvec() * w; Rt = Rot.from_rotvec(rv).as_matrix()
            piv = np.asarray(m.get('pivot_world', c), float)
            T[:, :3, :3] = Rt @ B; T[:, :3, 3] = piv + d + np.einsum('nij,j->ni', Rt, c - piv)
        if m.get('min_center_z') is not None: T[:, 2, 3] = np.maximum(T[:, 2, 3], float(m['min_center_z']))
        poses[pid] = T
    return dict(theta_deg=np.linalg.norm(d, axis=1), theta_raw_deg=np.linalg.norm(d, axis=1), weight=W.sum(0), direction=1., disp=d,
                residual_cm={pid: np.where(act[k], 0., np.nan) for k, (pid, _, _) in enumerate(feet)}, poses=poses, active=on, rpm=0., unit='carried')


def _draft_pose_at(m, df):
    """(4,4) draft pose of an assembly part at fractional draft frame df (linear in translation, rotation vector), and the group shift there."""
    from scipy.spatial.transform import Rotation as Rot
    F = np.asarray(m['draft_frames'], float); M = np.asarray(m['draft_matrices'], float); S = np.asarray(m['draft_shift'], float)
    df = float(np.clip(df, F[0], F[-1])); i = int(np.clip(np.searchsorted(F, df, 'right') - 1, 0, len(F) - 1)); j = min(i + 1, len(F) - 1)
    w = 0. if j == i else (df - F[i]) / (F[j] - F[i]); T = np.eye(4)
    T[:3, 3] = (1 - w) * M[i, :3, 3] + w * M[j, :3, 3]
    T[:3, :3] = Rot.from_rotvec((1 - w) * Rot.from_matrix(M[i, :3, :3]).as_rotvec() + w * Rot.from_matrix(M[j, :3, :3]).as_rotvec()).as_matrix()
    return T, (1 - w) * S[i] + w * S[j]


def estimate_assembly(manifest, verts, feet, ctrl, smooth=SMOOTH_SIGMA, tow_smooth=3.):
    """poses of every part of one assembly
    controller over a video motion, driven by the grasping hand(s). Draft frame of video frame t: linear through the keyframe matching
    (motion.video_to_draft; none -> the whole video over the draft) -- it only times the phases (grasp / pumping window / tow start).
      1. handle angle (parts the draft rotates about origin_world / axis_world): while grasped, the draft angle at the grasp plus the change
         of the hand's angle about the pivot axis (hand projected on the plane normal to the axis, in the assembly's own frame; each grasp
         run continues from the held angle); held otherwise; clipped to the draft range +-5 deg; Gaussian.
      2. lift (parts the draft lifts): each down-stroke of the handle inside the draft's pumping window adds lift in proportion to the
         draft's down-strokes there (cumulative, capped at the draft's final lift per part).
      3. tow + turn: from the draft tow start (first grasped frame), the tiller pivot P follows the smoothed hand horizontally at the
         distance it has at the tow start, and the rear point R (far end of the assembly along the tow direction) follows P like a trailer
         axle: the jack turns about its rear wheels. Rigid yaw about z mapping (P0, R0) -> (P, R). Before the tow and after release: held.
    ASSEMBLY_MODE=draft restores the draft replay of 11-09 evening (estimate_assembly_draft)."""
    import os
    if os.environ.get('ASSEMBLY_MODE') == 'draft': return estimate_assembly_draft(manifest, verts, feet, ctrl, smooth)
    P_ = moving_parts(manifest); n = len(verts); ids = [k for k, p in P_.items() if (p['motion'].get('controller_id') or k) == ctrl]; m = P_[ids[0]]['motion']
    if 'draft_angle' not in m: return estimate_assembly_draft(manifest, verts, feet, ctrl, smooth)   # manifest from before the decomposition
    F = np.asarray(m['draft_frames'], float); S = np.asarray(m['draft_shift'], float); org = np.asarray(m['origin_world'], float)
    ax = np.asarray(m['axis_world'], float); ax /= np.linalg.norm(ax)
    vd = m.get('video_to_draft') or []
    df = np.interp(np.arange(n), [a for a, _ in vd], [b for _, b in vd]) if len(vd) >= 2 else F[0] + np.arange(n) / max(n - 1, 1) * (F[-1] - F[0])
    at = lambda arr, f: float(np.interp(f, F, np.asarray(arr, float)))
    rot = [k for k in ids if np.ptp(P_[k]['motion']['draft_angle']) > 1.]; lif = [k for k in ids if np.ptp(P_[k]['motion']['draft_lift']) > 1e-3]
    act = np.stack([np.asarray(a, bool) for _, _, a in feet]) if feet else np.zeros((0, n), bool); on = act.any(0) if len(feet) else np.zeros(n, bool)
    palm = None
    if len(feet):
        # the grasp is one grip through short episode gaps (<= GRIP_GAP frames: pallet_jack h0 had 63 of 122 frames active in short pieces;
        # recalibrating at every piece dropped the hand's motion inside the gaps); the palm there = the mean of the grasping hands
        idx = np.nonzero(on)[0]
        for x, y in zip(idx[:-1], idx[1:]):
            if 1 < y - x <= GRIP_GAP: on[x:y] = True
        W = act.astype(float); wt = W.sum(0); C = np.stack([verts[:, vi].mean(1) for _, vi, _ in feet])
        palm = np.where((wt > 0)[:, None], (W[..., None] * C).sum(0) / np.maximum(wt, 1e-9)[:, None], C.mean(0))
    # ---- 3. tow + turn (first: the hand angle is measured in the assembly's own frame)
    tow = S[-1] - S[0]; D = float(np.linalg.norm(tow[:2])); u = np.r_[tow[:2] / D, 0.] if D > 1e-3 else np.zeros(3)
    P0 = np.r_[org[:2], 0.]; cs = np.array([np.r_[np.asarray(P_[k]['center_world'], float)[:2], 0.] for k in ids])
    Lr = max(.3, float(((P0 - cs) @ u).max())) if D > 1e-3 else .5; R0 = P0 - Lr * u
    Pt = np.tile(P0, (n, 1)); Rt = np.tile(R0, (n, 1)); psi = np.zeros(n); src = 'no tow in the draft'
    sd = np.array([np.hypot(np.interp(f, F, S[:, 0]) - S[0, 0], np.interp(f, F, S[:, 1]) - S[0, 1]) for f in df]) if D > 1e-3 else np.zeros(n)
    t0 = int(np.argmax(sd > 1e-3)) if (sd > 1e-3).any() else None
    if t0 is not None and palm is not None and on[t0:].any():
        live = np.nonzero(on)[0]; live = live[live >= t0]; a0, a1 = int(live[0]), int(live[-1])
        ph = palm.copy(); ph[:, 2] = 0.
        ph[a0:a1 + 1] = np.stack([_gauss(np.interp(np.arange(a0, a1 + 1), live, ph[live, j]), tow_smooth) for j in range(3)], 1); ph[:, 2] = 0.
        l1 = max(float(np.linalg.norm(ph[a0] - P0)), .05); l2 = float(np.linalg.norm(P0 - R0)); Pp, Rp = P0.copy(), R0.copy()
        for t in range(a0, a1 + 1):
            d = ph[t] - Pp; Pp = ph[t] - l1 * d / max(np.linalg.norm(d), 1e-9)
            e = Pp - Rp; Rp = Pp - l2 * e / max(np.linalg.norm(e), 1e-9); Pt[t], Rt[t] = Pp, Rp
        Pt[a1 + 1:], Rt[a1 + 1:] = Pp, Rp
        h0 = np.arctan2(*(P0 - R0)[[1, 0]]); psi = np.unwrap(np.array([np.arctan2(*(Pt[t] - Rt[t])[[1, 0]]) for t in range(n)])) - h0
        src = f'hand-following trailer from vf{a0} (pivot-hand {l1:.2f} m, pivot-rear {l2:.2f} m)'
    def G(t, x):   # rest frame -> world (yaw psi about z through P0, then P0 -> P(t)); x (...,3)
        c, s_ = np.cos(psi[t]), np.sin(psi[t]); Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.]]); return (x - P0) @ Rz.T + Pt[t], Rz
    # ---- 1. handle angle from the hand
    theta = {k: np.array([at(P_[k]['motion']['draft_angle'], f) for f in df]) for k in ids}; src_a = 'draft angle (no grasp)'
    if rot and palm is not None and on.any():
        e1 = np.cross(ax, [0, 0, 1.]); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-6 else np.array([1., 0, 0]); e2 = np.cross(ax, e1)
        phi = np.zeros(n)
        for t in range(n):
            c, s_ = np.cos(-psi[t]), np.sin(-psi[t]); q = (palm[t] - np.r_[Pt[t][:2], 0.]) ; q = np.array([c * q[0] - s_ * q[1], s_ * q[0] + c * q[1], q[2]]) + np.r_[P0[:2], 0.]
            r = q - org; phi[t] = np.degrees(np.arctan2(r @ e2, r @ e1))
        phi = np.degrees(np.unwrap(np.radians(phi)))
        for k in rot:
            da = np.asarray(P_[k]['motion']['draft_angle'], float); lo, hi = da.min() - 5, da.max() + 5; th = theta[k].copy(); held = th[0]; prev = False; ref = 0.
            # with draft grip points the angle is ABSOLUTE -- the grip point (mean over the hands) is turned onto the hand's angle about the
            # pivot (no per-grasp offset: the hand was 10-12 cm from the grip bar); without them the per-grasp calibration
            gp = list((P_[k].get('grip_points') or {}).values()); g_ang = None
            if gp:
                c0 = np.asarray(P_[k]['center_world'], float); B0 = np.asarray(P_[k]['basis_columns_world'], float); rg = c0 + B0 @ np.mean(np.asarray(gp, float), 0) - org
                g_ang = float(np.degrees(np.arctan2(rg @ e2, rg @ e1)))
            for t in range(n):
                if on[t]:
                    if g_ang is not None: ref = g_ang
                    elif not prev: ref = phi[t] - (held if t else th[t])
                    th[t] = np.clip(phi[t] - ref, lo, hi)
                else: th[t] = held
                held = th[t]; prev = on[t]
            theta[k] = _gauss(th, smooth)
        src_a = 'hand angle about the pivot axis'
        # 3b. during the tow the object follows the hand EXACTLY -- per frame the handle angle puts the draft grip point at the hand's
        # height (fixed grip radius about the pivot), then the pivot is placed so the grip point is at the hand horizontally; the rear point
        # still follows as a trailer (turning). Blend 8 frames from the pumping pose at the tow start. (The trailer + separate angle above
        # left the grip 5-12 cm off the hand at vf127-152.)
        kg = next((k for k in rot if P_[k].get('grip_points')), None)
        if kg is not None and t0 is not None and on[t0:].any():
            live = np.nonzero(on)[0]; live = live[live >= t0]; a0, a1 = int(live[0]), int(live[-1])
            hs = np.stack([_gauss(np.interp(np.arange(a0, a1 + 1), live, palm[live, j]), tow_smooth) for j in range(3)], 1)
            c0 = np.asarray(P_[kg]['center_world'], float); B0 = np.asarray(P_[kg]['basis_columns_world'], float)
            rg = c0 + B0 @ np.mean(np.asarray(list(P_[kg]['grip_points'].values()), float), 0) - org; ag = float(rg @ ax); rin = rg - ag * ax
            rgr = float(np.linalg.norm(rin)); gang = float(np.arctan2(rin @ e2, rin @ e1)); e2z = float(e2[2]) or 1.
            da = np.asarray(P_[kg]['motion']['draft_angle'], float); lo_, hi_ = np.radians(da.min() - 5), np.radians(da.max() + 5)
            l2 = float(np.linalg.norm(P0 - R0)); Rp = R0.copy(); ps = 0.; ph_prev = gang + np.radians(theta[kg][max(a0 - 1, 0)]); h0 = np.arctan2(*(P0 - R0)[[1, 0]])
            th0, P_blend = theta[kg].copy(), Pt.copy()
            for i, t in enumerate(range(a0, a1 + 1)):
                v = np.clip((hs[i, 2] - org[2]) / (rgr * e2z), -1, 1); c1 = np.arcsin(v); c2 = np.pi - c1
                ph_ = min((c1, c2), key=lambda x: abs(np.angle(np.exp(1j * (x - ph_prev))))); th = float(np.clip(np.angle(np.exp(1j * (ph_ - gang))), lo_, hi_)); ph_ = gang + th; ph_prev = ph_
                vv = ag * ax + rgr * (np.cos(ph_) * e1 + np.sin(ph_) * e2)
                for _ in range(2):
                    cz, sz = np.cos(ps), np.sin(ps); hv = np.array([cz * vv[0] - sz * vv[1], sz * vv[0] + cz * vv[1], 0.])
                    Pp = np.r_[hs[i, :2], 0.] - hv; ee = Pp - Rp; Rn = Pp - l2 * ee / max(np.linalg.norm(ee), 1e-9); ps = np.arctan2(*(Pp - Rn)[[1, 0]]) - h0
                Rp = Rn; w = min(1., (i + 1) / 8.)
                Pt[t] = w * Pp + (1 - w) * P_blend[t]; Rt[t] = Rn; psi[t] = w * ps; theta[kg][t] = w * np.degrees(th) + (1 - w) * th0[t]
            Pt[a1 + 1:], Rt[a1 + 1:], psi[a1 + 1:] = Pt[a1], Rt[a1], psi[a1]; theta[kg][a1 + 1:] = theta[kg][a1]
            src = f'grip on the hand from vf{a0} (grip radius {rgr:.2f} m about the pivot, pivot-rear {l2:.2f} m, trailer turning)'
    # ---- 2. lift from the down-strokes inside the draft pumping window
    lift = {k: np.zeros(n) for k in ids}; src_l = 'none'
    if lif and rot:
        k0 = rot[0]; da = np.asarray(P_[k0]['motion']['draft_angle'], float); dl = np.asarray(P_[lif[0]]['motion']['draft_lift'], float)
        ch = np.nonzero(np.abs(np.diff(dl)) > 1e-5)[0]; fL0, fL1 = F[ch[0]], F[ch[-1] + 1]
        sgn = -1. if da[np.argmax(np.abs(da) > .5)] < 0 else 1.
        wd = (F[:-1] >= fL0) & (F[1:] <= fL1); TVd = float(np.maximum(0., sgn * np.diff(da))[wd].sum())
        if TVd > .5:
            dv = np.maximum(0., sgn * np.diff(theta[k0])); win = (df[1:] >= fL0) & (df[1:] <= fL1); r = np.r_[0., np.cumsum(dv * win)] / TVd; r = np.minimum(r, 1.)
            for k in lif: lift[k] = r * float(np.asarray(P_[k]['motion']['draft_lift'], float)[-1])
            src_l = f'down-strokes in draft f{fL0:.0f}-{fL1:.0f} (draft {TVd:.0f} deg), video reaches {r[-1] * 100:.0f}%'
    # ---- compose: rest -> rotate about the draft pivot -> lift -> tow / turn
    poses = {}
    for k in ids:
        p = P_[k]; c = np.asarray(p['center_world'], float); B = np.asarray(p['basis_columns_world'], float); T = np.zeros((n, 4, 4))
        for t in range(n):
            Ra = rotation(ax, np.deg2rad(theta[k][t])); cl = org + Ra @ (c - org) + np.array([0, 0, lift[k][t]])
            cw, Rz = G(t, cl[None]); T[t] = np.eye(4); T[t, :3, :3] = Rz @ Ra @ B; T[t, :3, 3] = cw[0]
        poses[k] = T
    resid = {pid: np.where(act[i], box_distance(P_[pid], poses[pid], verts[:, vi].mean(1)[:, None])[:, 0] * 100, np.nan) for i, (pid, vi, _) in enumerate(feet)}
    disp = Pt - P0
    return dict(theta_deg=np.linalg.norm(disp, axis=1), theta_raw_deg=np.linalg.norm(disp, axis=1), weight=on.astype(float), direction=1., disp=disp, draft_frame=df,
                tow_source=src, angle_source=src_a, lift_source=src_l, yaw_deg=np.degrees(psi), handle_angle_deg={k: theta[k] for k in rot},
                tow_draft_m=D, tow_video_m=float(np.linalg.norm(disp[-1])), residual_cm=resid, poses=poses, active=on, rpm=0., unit='assembly', prescribed=True)


def estimate_assembly_draft(manifest, verts, feet, ctrl, smooth=SMOOTH_SIGMA):
    """poses of every part of one assembly controller over a video motion.
    Draft frame of video frame t: linear through the keyframe matching (motion.video_to_draft; none -> the whole video over the draft).
    Part pose = its draft pose at that frame minus the draft's common horizontal shift (tiller swing, load lift stay as authored), plus the
    video tow u * s(t): u = the draft's tow direction; s(t) = the grasping limbs' displacement along u since the frame the draft tow starts
    (monotone, Gaussian, held after release), so the hand stays on the handle; no grasp in the tow -> the draft's own tow."""
    P = moving_parts(manifest); n = len(verts); ids = [k for k, p in P.items() if (p['motion'].get('controller_id') or k) == ctrl]; m = P[ids[0]]['motion']
    F = np.asarray(m['draft_frames'], float); S = np.asarray(m['draft_shift'], float)
    vd = m.get('video_to_draft') or []
    df = np.interp(np.arange(n), [a for a, _ in vd], [b for _, b in vd]) if len(vd) >= 2 else F[0] + np.arange(n) / max(n - 1, 1) * (F[-1] - F[0])
    tow = S[-1] - S[0]; D = float(np.linalg.norm(tow)); u = tow / D if D > 1e-3 else np.zeros(3)
    sd = np.array([_draft_pose_at(m, f)[1] @ u for f in df]) if D > 1e-3 else np.zeros(n)   # draft tow progress at each video frame (m)
    act = np.stack([np.asarray(a, bool) for _, _, a in feet]) if feet else np.zeros((0, n), bool); on = act.any(0) if feet else np.zeros(n, bool)
    s = sd.copy(); src = 'draft tow (no grasp during the tow)'
    t0 = int(np.argmax(sd > 1e-3)) if (sd > 1e-3).any() else None
    if feet and t0 is not None and on[t0:].any():
        W = act.astype(float); wt = np.maximum(W.sum(0), 1e-9)
        palm = (W[..., None] * np.stack([verts[:, vi].mean(1) for _, vi, _ in feet])).sum(0) / wt[:, None]
        live = np.nonzero(on)[0]; live = live[live >= t0]; ref = palm[live[0]] @ u
        raw = np.maximum(palm[live] @ u - ref, 0.); mono = _pav(raw, np.ones(len(raw)))
        s = np.zeros(n); s[live[0]:live[-1] + 1] = np.interp(np.arange(live[0], live[-1] + 1), live, mono); s[live[-1] + 1:] = mono[-1]
        s[t0:] = _gauss(s[t0:], smooth) if n - t0 > 3 else s[t0:]; src = f'hand displacement along the draft tow direction from vf{live[0]}'
    poses = {}
    for pid in ids:
        T = np.zeros((n, 4, 4))
        for t in range(n):
            Td, Sh = _draft_pose_at(P[pid]['motion'], df[t]); Td = Td.copy(); Td[:3, 3] += u * s[t] - Sh; T[t] = Td
        poses[pid] = T
    resid = {pid: np.where(act[k], box_distance(P[pid], poses[pid], verts[:, vi].mean(1)[:, None])[:, 0] * 100, np.nan) for k, (pid, vi, _) in enumerate(feet)}
    return dict(theta_deg=s, theta_raw_deg=s.copy(), weight=on.astype(float), direction=1., disp=u[None] * s[:, None], draft_frame=df, tow_source=src,
                tow_draft_m=D, tow_video_m=float(s[-1]), residual_cm=resid, poses=poses, active=on, rpm=0., unit='assembly', prescribed=True)


def estimate_slide(manifest, verts, feet, clearance=0., smooth=SMOOTH_SIGMA):
    """q(t) (metres along motion.axis_world from the rest pose) of one sliding controller from the limbs on its parts: per frame the
    weighted mean of (limb patch centre - face offset - rest centre) . axis over the active limbs; gaps linear, held outside, Gaussian.
    Same return keys as estimate_crank (theta_deg = q in metres, rpm 0)."""
    P = moving_parts(manifest); n = len(verts); parts = [P[f[0]] for f in feet]; u = np.asarray(parts[0]['motion']['axis_world'], float); u /= np.linalg.norm(u)
    est, act = [], []
    for (pid, vi, a), p in zip(feet, parts):
        est.append((verts[:, vi].mean(1) - face_offset(p, clearance) - np.asarray(p['center_world'], float)) @ u); act.append(np.asarray(a, bool))
    est, act = np.stack(est), np.stack(act); W = act.astype(float); wt = W.sum(0); idx = np.nonzero(wt > 0)[0]; out = np.zeros(n)
    if len(idx):
        raw = (W * est).sum(0)[idx] / wt[idx]; full = np.interp(np.arange(n), idx, raw); a0, a1 = idx[0], idx[-1]
        full[a0:a1 + 1] = _gauss(full[a0:a1 + 1], smooth); full[:a0] = full[a0]; full[a1 + 1:] = full[a1]; out = full
    poses = {f[0]: pose(P[f[0]], out) for f in feet}; resid = {}
    for k, (pid, vi, a) in enumerate(feet):
        c = (poses[pid][:, :3, 3] - np.asarray(P[pid]['center_world'], float)) @ u; resid[pid] = np.where(act[k], np.abs(est[k] - c) * 100, np.nan)
    rawd = np.full(n, np.nan)
    if len(idx): rawd[idx] = (W * est).sum(0)[idx] / wt[idx]
    return dict(theta_deg=out, theta_raw_deg=rawd, weight=wt, direction=1., residual_cm=resid, poses=poses, active=act.any(0), rpm=0., unit='m')


def case_feet(manifest, episodes, patches, n):
    """contact episodes (contact_decisions layout, 0-based active_interval) on moving parts -> {controller: [(part, patch vids, active)]}"""
    P = moving_parts(manifest); out = {}
    for e in episodes:
        pid = part_for_surface(manifest, e.get('surface_id')) or next((part_for_contact(manifest, c) for c in (e.get('old_contact_ids') or []) + [e.get('replan_contact_id')] if part_for_contact(manifest, c)), None)
        vi = (patches.get(e.get('feature') or '') or {}).get('vertices')
        if not pid or not vi: continue
        a = np.zeros(n, bool); a[max(0, int(e['active_interval'][0])):min(n - 1, int(e['active_interval'][1])) + 1] = True
        g = P[pid]['motion'].get('controller_id') or pid; L = out.setdefault(g, [])
        same = [i for i, x in enumerate(L) if x[0] == pid and list(x[1]) == list(vi)]
        if same: L[same[0]] = (pid, vi, L[same[0]][2] | a)
        else: L.append((pid, list(vi), a))
    return out


def clearance_of(draft_dir, part_ids):
    """median authored surface_clearance_m of the draft's bindings on these parts (0 when none)"""
    try: fs = json.loads((Path(draft_dir) / 'frame_specs.json').read_text())
    except Exception: return 0.
    c = [float(x.get('surface_clearance_m', 0)) for f in fs for x in f.get('contacts', []) if x.get('surface_asset_id') in part_ids]
    return float(np.median(c)) if c else 0.


def crank_for_motion(manifest, episodes, patches, verts, clearance=0.):
    """all cranks of a case for one motion: {controller: estimate_crank(...)}; theta per part via res['poses']."""
    out = {g: estimate_crank(manifest, verts, feet, clearance) for g, feet in case_feet(manifest, episodes, patches, len(verts)).items()}
    for g, ids in groups(manifest).items():   # an assembly with no hand episode still replays the draft (tow = draft tow)
        if g not in out and moving_parts(manifest)[ids[0]]['motion'].get('type') == 'assembly': out[g] = estimate_assembly(manifest, verts, [], g)
    return out


