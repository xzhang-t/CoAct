"""Unified pose metric.

ONE definition of "how good is this body pose in this scene", used by the optimizer report (optimize_frame_pose.py --unified_metric:
metrics.json 'unified'), the keyframe_repair gate / ranking (keyframe_repair/common.py, run.py, gate_all.py, param_search.py) and the
motion scorers per frame (motion_score/score.py, video_chain/score_motion.py: GEO from the unified per-frame depth). Parameters:
hsi/abc_config.json 'metric' (the single source; this module never hard-codes a threshold).

Collision (per body vertex / per scan point, numpy, metres in, cm out):
* scan points inside the body: scene vertices in the body AABB (+crop), nearest body vertex + normal test (inside < -tol, nearest distance
  < scan_max_dist) -- catches thin-shell scan parts the SDF misses;
* scene-SDF depth of the body vertices (raw field, no allowance; >0 inside);
* allowances (the same ones the optimizer's loss and the motion scorer use): near each contact target, 'target_allowances' (seat/knee/back
  support 3 cm within 15 cm = optimize_frame_pose --support_contact_allowance; any other contact 2 cm within 10 cm = the motion scorer);
  when seated (a seat/backrest SUPPORT contact, support_regions.SEAT_RE), gluteal / posterior-thigh / back vertices and scan points nearest
  to them 'support_region_allowance_cm'.
  (metric.contact_region): every active contact's allowance also covers its whole contact mesh (back / gluteal any-point
  triangle regions, else the body patch) plus an adjacent band of band_m grown along the body mesh topology.
  Allowed depth = max of the applicable allowances; only the excess counts. Strict (raw) numbers are always reported next to it.
* per limb group (support_regions limb: trunk/head/legs/arms): region-aware depth (gate), raw depth, and NON-support raw depth
  ('pass-through': a whole leg through the scene shows here whatever the allowance).
Contacts: NORMAL GAP = closest patch vertex to the scene surface (vertices + face centres; same as the motion scorer's contact %), and the
TANGENTIAL offset of the contact point (patch centroid; with metric.contact_point 'surface' the skin anchor(s), contact_points.py) from the target in the target's tangent plane (normal: the contact's surface normal, else the local
scan normal). Seat/backrest support contacts may slide 'seat_tangential_cm' along the support. The old centroid-to-point error stays as position_error_cm.
Explicit insufficient-scene-evidence exceptions retain the raw scene
gap but gate/rank the contact using its body-to-original-target distance instead;
the 12 cm body limit and tangential checks remain active. No geometry is fabricated.
Feet below the floor (only feet whose sole target lies on the floor), VPoser deviation (reported, never gates).
Gate: failures list (empty = pass); ranking key = (n_failures, excess_cm, soft_cm), see rank_key.
"""
import hsi_paths
import json, os, re
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

CONFIG = Path(hsi_paths.hsi('abc_config.json'))


def config_path(path=None):
    """abc_config.json: explicit path, else env ABC_CONFIG when it names a file, else the repository default."""
    env = os.environ.get('ABC_CONFIG', '')
    return Path(path) if path else Path(env) if env not in ('', '0', '1') else CONFIG


def metric_config(path=None):
    return json.loads(config_path(path).read_text())['metric']


def load_regions(n_vertices=None):
    import support_regions
    return support_regions.load(None, n_vertices)


class Scene:
    """Scene geometry for the metric: vertices (scan-in-body test), surface samples = vertices + face centres (contact gaps), normals."""
    def __init__(self, vertices, faces=None, normals=None):
        self.P = np.asarray(vertices, np.float64); self.N = None if normals is None else np.asarray(normals, np.float64)
        self.F = None if faces is None or len(faces) == 0 else np.asarray(faces, np.int64)   # triangles for limb_crossings
        surf = self.P if faces is None or len(faces) == 0 else np.concatenate([self.P, self.P[np.asarray(faces)].mean(1)])
        import gpu_geom   # GPU nearest-point trees (cKDTree fallback without CUDA)
        self.surf = gpu_geom.tree(surf); self.vtree = gpu_geom.tree(self.P)

    @classmethod
    def from_mesh(cls, mesh): return cls(mesh.vertices, mesh.faces, mesh.vertex_normals)

    def normal_at(self, t, radius=.03):
        if self.N is None: return None
        idx = self.vtree.query_ball_point(t, radius)
        n = self.N[idx].sum(0) if len(idx) else self.N[self.vtree.query(t)[1]]
        return n / max(np.linalg.norm(n), 1e-9)


def target(c):
    t = c.get('target_position_world', c.get('target_world')); return None if t is None else np.asarray(t, float)


def feature(c): return str(c.get('body_part', c.get('feature', '')))


def is_support(c, need_type=True): return c.get('contact_type') == 'support' or (not need_type and c.get('contact_type') is None)


def target_rule(c, m, need_type=True):
    for r in m['target_allowances']:
        if re.search(r['match'], feature(c)) and (not r['support_only'] or is_support(c, need_type)): return r
    return None


def allowance(X, contacts, m, need_type=True):
    """Allowed depth (m) per point X from the contact-target allowances (max over contacts; hard radius)."""
    a = np.zeros(len(X))
    for c in contacts:
        t = target(c); r = target_rule(c, m, need_type)
        if t is None or r is None or not len(X): continue
        a = np.maximum(a, np.where(np.linalg.norm(X - t, axis=1) < r['radius_m'], r['depth_cm'] / 100, 0.))
    return a


def allowance_groups(X, groups, m):
    """Motions (the motion scorer): allowed depth per point from [(feature, targets [N,3])] active in a frame (no contact_type: need_type False)."""
    a = np.zeros(len(X))
    for ft, T in groups:
        r = target_rule(dict(feature=ft), m, need_type=False)
        if r is None or not len(X) or not len(T): continue
        a = np.maximum(a, np.where(cKDTree(np.asarray(T, float)).query(X)[0] < r['radius_m'], r['depth_cm'] / 100, 0.))
    return a


_ADJ = {}
def _adjacency(faces, n):
    """vertex -> neighbour vertices of the body mesh (cached per topology)."""
    F = np.asarray(faces, np.int64); key = (n, F.shape[0], int(F[:50].sum()))
    if key not in _ADJ:
        import scipy.sparse as sp
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
        _ADJ[key] = sp.csr_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(n, n))
    return _ADJ[key]


def contact_region_vertices(c, n):
    """The contact's own body mesh: the any-point triangle region for back / gluteal (body_contact_surface), else its body patch."""
    try:
        import body_contact_surface
        if body_contact_surface.enabled(c): return np.unique(body_contact_surface.faces_for(c, n))
    except Exception: pass
    ids = (c.get('body_patch') or {}).get('vertices', c.get('vertices'))
    return np.asarray(ids, np.int64) if ids else np.zeros(0, np.int64)


def region_band(V, faces, seed, band_m, max_rings=40):
    """seed vertices grown along the mesh TOPOLOGY ring by ring while within band_m (current pose) of the seed: the adjacent band never
    jumps to a limb that merely lies close (an arm resting on the back)."""
    if not len(seed): return seed
    A = _adjacency(faces, len(V)); tree = cKDTree(V[seed]); inside = np.zeros(len(V), bool); inside[seed] = True; front = inside.copy()
    for _ in range(max_rings):
        cand = (A @ front) & ~inside
        if not cand.any(): break
        idx = np.where(cand)[0]; ok = idx[tree.query(V[idx])[0] <= band_m]
        if not len(ok): break
        front = np.zeros(len(V), bool); front[ok] = True; inside |= front
    return np.where(inside)[0]


def contact_region_allowance(V, faces, contacts, m, need_type=True):
    """per body vertex, the allowed depth of each active contact over its WHOLE
    contact mesh plus an adjacent band (metric.contact_region.band_m) -- not only within a radius of its single target point (a back resting
    on a slope penetrated at the shoulder blades / collar, 20+ cm from the back target, and failed as 'non-support'). Depth per contact =
    its target_allowances rule (support 3 cm, any contact 2 cm)."""
    cfg = m.get('contact_region') or {}
    a = np.zeros(len(V))
    if not cfg.get('enabled', False) or faces is None: return a
    for c in contacts:
        r = target_rule(c, m, need_type)
        if r is None: continue
        band = region_band(V, faces, contact_region_vertices(c, len(V)), float(cfg.get('band_m', .05)))
        if len(band): a[band] = np.maximum(a[band], r['depth_cm'] / 100)
    return a


def seat_ids(contacts, need_type=True):
    import support_regions
    return support_regions.seat_contacts(contacts, need_type)


def _crop(scene, lo, hi):
    """Scan vertices strictly inside (lo, hi) -- on the GPU when available (the full scan stays there)."""
    import gpu_geom
    if not gpu_geom.device(): return scene.P[np.all((scene.P > lo) & (scene.P < hi), 1)]
    if getattr(scene, '_Pt', None) is None: scene._Pt = gpu_geom._t(scene.P)
    l, h = gpu_geom._t(np.asarray(lo, np.float64)), gpu_geom._t(np.asarray(hi, np.float64))
    return scene._Pt[((scene._Pt > l) & (scene._Pt < h)).all(1)].cpu().numpy()


def _nn(V, P):
    import gpu_geom
    return gpu_geom.nearest(V, P) if gpu_geom.device() else cKDTree(V).query(P)


def collision(V, faces, scene, sdf_signed, contacts, m, regions, need_type=True, seated=None, normals=None, target_groups=None):
    """Per-point / per-vertex arrays (metres). seated: override the seat detection (motions: per-frame active seat episode);
    target_groups: [(feature, targets)] instead of contacts for the target allowances (motions)."""
    if normals is None:
        import trimesh
        normals = trimesh.Trimesh(V, faces, process=False).vertex_normals
    c = m['scan_crop_m']; P = _crop(scene, V.min(0) - c, V.max(0) + c)
    tol = m['scan_tolerance_m']
    if len(P): d, nn = _nn(V, P); ins = (((P - V[nn]) * normals[nn]).sum(1) < -tol) & (d < m['scan_max_dist_m'])
    else: d, nn, ins = np.zeros(0), np.zeros(0, int), np.zeros(0, bool)
    sd = np.zeros(len(V)) if sdf_signed is None else np.maximum(-np.asarray(sdf_signed, float), 0.)
    seats = seat_ids(contacts, need_type) if seated is None else (['frame'] if seated else [])
    region_v = regions['support'] * (m['support_region_allowance_cm'] / 100 if seats else 0.)
    alw = (lambda X: allowance_groups(X, target_groups, m)) if target_groups is not None else (lambda X: allowance(X, contacts, m, need_type))
    contact_v = contact_region_allowance(V, faces, contacts, m, need_type) if target_groups is None else np.zeros(len(V))
    region_v = np.maximum(region_v, contact_v)   # whole contact mesh + adjacent band
    aV = np.maximum(alw(V), region_v); aP = np.maximum(alw(P), region_v[nn] if len(P) else 0.)
    ex = d - aP; keep = ins & (ex > tol)
    return dict(P=P, nn=nn, inside=ins, scan_raw=np.where(ins, d, 0.), scan_ex=np.where(keep, ex, 0.), sdf_raw=sd, sdf_ex=np.maximum(sd - aV, 0.),
                allow_v=aV, allow_p=aP, region_v=region_v, seat_contacts=seats, has_sdf=sdf_signed is not None)


def frame_depth_cm(col):
    """Unified per-frame depth (cm): max region-aware excess over scan points and body vertices (GEO uses this), and the strict one."""
    ex = max(float(col['scan_ex'].max()) if len(col['scan_ex']) else 0., float(col['sdf_ex'].max()), 0.)
    raw = max(float(col['scan_raw'].max()) if len(col['scan_raw']) else 0., float(col['sdf_raw'].max()), 0.)
    return 100 * ex, 100 * raw


def _cm(x): return round(float(x) * 100, 2)


def _mx(a, m): return float(a[m].max()) if m.any() else 0.


def partner_patch(c):
    """Vertex ids of the partner body part of a self contact (export target_body_patch, else the body contact registry), or None."""
    name = c.get('target_body_feature')
    if not name: return None
    ids = (c.get('target_body_patch') or {}).get('vertices')
    if not ids:
        try:
            from hsi import body_contact_registry as bcr
            ids = (bcr.patch_definitions().get(name) or {}).get('vertices')
        except Exception: ids = None
    return np.asarray(ids, int) if ids else None


# a limb that passes THROUGH a thin scanned wall/rim has only shallow local depth everywhere (arm ~4 cm thick, single-layer scan, no SDF
# volume), so the depth gate cannot see it. The bone axis of each limb segment (joint centres = the shared regressor applied to posed skin)
# is intersected with the scan triangles near it; a crossing is a pass-through unless a contact of the same limb targets a point within
# CROSSING_CONTACT_M of it.
CHAINS = {'left_arm': (16, 18, 20), 'right_arm': (17, 19, 21), 'left_leg': (1, 4, 7, 10), 'right_leg': (2, 5, 8, 11)}   # SMPL-X joints, including ankle -> foot
BONE_NAMES = {(16, 18): 'upper arm', (17, 19): 'upper arm', (18, 20): 'forearm', (19, 21): 'forearm',
              (1, 4): 'thigh', (2, 5): 'thigh', (4, 7): 'shin', (5, 8): 'shin', (7, 10): 'foot', (8, 11): 'foot'}
CROSSING_VERSION = 'skin_axes_feet_connected_v2'
CROSSING_CONTACT_M = .10
CROSSING_END_M = .005   # outer chain endpoints only; no centimetre-scale gaps at internal joints
CROSSING_INTERNAL_M = 1e-6   # numerical exclusion at a shared joint, not a 5 mm blind zone
_JREG = {}


def crossing_joint_regressor(n):
    """Canonical crossing geometry shared by scoring and differentiable refine.

    Keep the existing scoring regressor, including for neutral/female motions;
    substituting the model's FK joints can change near-endpoint intersections.
    """
    if n not in _JREG:
        import scipy.sparse as sp
        model = hsi_paths.smplx('male')   # absolute: a stage's source_snapshot copy of this file lives elsewhere
        R = np.load(model, allow_pickle=True)['J_regressor']; R = R.toarray() if sp.issparse(R) else np.asarray(R)
        _JREG[n] = np.asarray(R[:22], np.float64) if R.shape[1] == n else None
    return _JREG[n]


def _joints(V):
    """Crossing joint centres regressed from the posed skin (not FK joints)."""
    R = crossing_joint_regressor(len(V))
    return None if R is None else R @ V


def _segment_hits(scene, A, B, faces=False, start_m=None, end_m=None):
    """Distances along A->B (m) where the segment crosses a scene triangle (Moller-Trumbore on the triangles near the segment);
    faces=True returns [(t, scene face index)] (optimize_frame_pose --limb_crossing uses the crossed triangle's plane)."""
    if scene.F is None: return []
    start_m = CROSSING_END_M if start_m is None else start_m
    end_m = CROSSING_END_M if end_m is None else end_m
    L = float(np.linalg.norm(B - A))
    if L < 1e-6: return []
    import gpu_geom
    if gpu_geom.device():   # GPU Moller-Trumbore against every triangle whose bbox overlaps the segment (superset of the CPU near set)
        if getattr(scene, '_ts', None) is None: scene._ts = gpu_geom.TriSet(scene.P, scene.F)
        return gpu_geom.segment_hits(scene._ts, A, B, end_m, faces, start_m=start_m)
    if not hasattr(scene, '_fc'): scene._fc = cKDTree(scene.P[scene.F].mean(1)); scene._fr = float(np.linalg.norm(scene.P[scene.F[:, 0]] - scene.P[scene.F[:, 1]], axis=1).max())
    probes = A + (B - A) * np.linspace(0, 1, max(2, int(L / .02) + 1))[:, None]
    near = sorted({i for row in scene._fc.query_ball_point(probes, .03 + min(scene._fr, 1.)) for i in row})   # any triangle whose centre can reach the segment
    if not near: return []
    T = scene.P[scene.F[near]]; d = (B - A) / L; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    h = np.cross(d, e2); a = (e1 * h).sum(1); ok = np.abs(a) > 1e-12; f = np.where(ok, 1. / np.where(ok, a, 1.), 0.)
    s = A - T[:, 0]; u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > start_m) & (t < L - end_m)
    if faces: return sorted({(round(float(x), 4), int(near[i])) for i, x in zip(np.nonzero(hit)[0], t[hit])})
    return sorted(set(np.round(t[hit], 4).tolist()))


def limb_segment_hits(scene, A, B, chain, index, faces=False):
    """Keep the connected chain covered near knees, ankles and elbows."""
    return _segment_hits(scene, A, B, faces=faces,
                         start_m=CROSSING_END_M if index == 0 else CROSSING_INTERNAL_M,
                         end_m=CROSSING_END_M if index == len(chain) - 2 else CROSSING_INTERNAL_M)


def limb_crossings(V, faces, scene, contacts, labels=None):
    """Pass-through crossings of the limb bone axes (list of dicts; empty = none)."""
    if getattr(scene, 'F', None) is None: return []
    J = _joints(np.asarray(V, np.float64))
    if J is None: return []
    from self_collision_policy import region
    out = []
    for limb, chain in CHAINS.items():
        targets = [np.asarray(target(c), float) for c in contacts if target(c) is not None and region(feature(c)) == limb]
        for index, (a, b) in enumerate(zip(chain, chain[1:])):
            A, B = J[a], J[b]
            for t in limb_segment_hits(scene, A, B, chain, index):
                P = A + (B - A) / np.linalg.norm(B - A) * t
                if any(np.linalg.norm(P - q) <= CROSSING_CONTACT_M for q in targets): continue
                out.append(dict(limb=limb, bone=BONE_NAMES[(a, b)], at_cm=round(t * 100, 1), length_cm=round(float(np.linalg.norm(B - A)) * 100, 1),
                                point=np.round(P, 4).tolist()))
    return out


def contact_rows(V, contacts, scene, m, need_type=True):
    cm = m['contact']; rows = []
    for c in contacts:
        t = target(c); ids = (c.get('body_patch') or {}).get('vertices', c.get('vertices'))
        if t is None or not ids: continue
        X = V[np.asarray(ids)]; f = feature(c)
        # metric.contact_point 'surface' -> the skin anchor(s) (contact_points.py; bilateral gluteal = mean of the two cheek skin points,
        # tangential only; palm/sole centroid); absent/'centroid' = patch-vertex mean
        try: import contact_points
        except ImportError: import sys as _s; _s.path.append(hsi_paths.ALIGN3D); import contact_points
        import body_contact_surface
        surface_hit=body_contact_surface.query(V,c) if body_contact_surface.enabled(c) else None
        cen=surface_hit['point'] if surface_hit is not None else contact_points.record_point(V,c,m.get('contact_point','centroid'))
        exception = None
        if (c.get('provenance') or {}).get('surface_distance_exception'):
            try:
                from hsi.guided_motion.surface_repair_policy import exported_exception
            except ImportError:
                import sys
                sys.path.insert(0, str(CONFIG.parents[1]))
                from hsi.guided_motion.surface_repair_policy import exported_exception
            exception = exported_exception(c)
        sw = (c.get('surface_normal') or {}).get('world') if isinstance(c.get('surface_normal'), dict) else None
        n = np.asarray(sw, float) if sw is not None else None if exception else scene.normal_at(t)
        gap = float(scene.surf.query(X)[0].min())
        off = surface_hit['residual'] if surface_hit is not None else cen - t
        if n is not None and np.linalg.norm(n) > 0:
            n = n / np.linalg.norm(n); tang = float(np.linalg.norm(off - (off @ n) * n)); plane = float(((X - t) @ n).min()) if sw is not None else None
        else: tang, plane = float(np.linalg.norm(off)), None
        scene_gap = gap
        if surface_hit is not None:
            # Use the same body-surface/target pair as A/B/C. A distant patch
            # vertex touching an unrelated scene surface cannot satisfy this.
            gap = abs(float(off @ n)) if n is not None and np.linalg.norm(n)>0 else float(np.linalg.norm(off))
            plane = float(off @ n) if n is not None and np.linalg.norm(n)>0 else None
        partner = partner_patch(c)
        if partner is None and c.get('moving_object_id'):
            # the target sits on a MOVING scan object (carried by the draft's object_transforms); the static scan has the object at its
            # original place, so the gap is body point -> the moved target point
            gap = float(np.linalg.norm(cen - t)); tang, plane = 0., None; off = t - cen
        elif partner is not None:
            # a self contact (target on the person's own body) is measured against the partner part where it is NOW (nearest partner patch
            # vertex), not against the static scan at the draft's fixed point (crossed calf on knee read 15-23 cm "gap" from the scan floor)
            dd = np.linalg.norm(V[partner] - cen, axis=1); gap = float(dd.min()); tang, plane = 0., None; off = V[partner][int(dd.argmin())] - cen
        import support_regions
        seat = is_support(c, need_type) and support_regions.is_seat(f)
        sup = is_support(c, need_type) and 'sole' not in f
        region = (c.get('allowed_surface_region') or {}).get('radius_m') if isinstance(c.get('allowed_surface_region'), dict) else None
        ntol = cm['support_normal_gap_cm'] if sup else cm['normal_gap_cm']
        ttol = max(cm['seat_tangential_cm'] if seat else cm['support_tangential_cm'] if sup else cm['tangential_cm'], 100 * float(region or 0.))
        if surface_hit is not None:ttol=cm['seat_tangential_cm'] if seat else cm['support_tangential_cm'] if sup else cm['tangential_cm']
        g, tg = 100 * gap, 100 * tang; ex = max(0., g - ntol) + max(0., tg - ttol)
        rows.append(dict(id=c.get('id'), feature=f, contact_type=c.get('contact_type'), seat=seat, normal_gap_cm=round(g, 2), tangential_cm=round(tg, 2),
                         plane_gap_cm=None if plane is None else round(100 * plane, 2), position_error_cm=round(100 * float(np.linalg.norm(off)), 2),
                         normal_tol_cm=ntol, tangential_tol_cm=round(ttol, 2), normal_source='contact' if sw is not None else 'scan', excess_cm=round(ex, 2), passed=ex == 0.,
                         contact_point=m.get('contact_point', 'centroid')))
        if c.get('target_body_feature'): rows[-1]['target_body_feature'] = c['target_body_feature']   # self contact
        if partner is not None: rows[-1].update(normal_source='self_contact_partner_patch', position_constraint='body_to_own_body_part')
        elif c.get('moving_object_id'): rows[-1].update(normal_source='moving_object_target', moving_object_id=c['moving_object_id'], position_constraint='body_to_moved_object_target')
        if surface_hit is not None:
            rows[-1].update(position_constraint='body_surface_to_target',body_surface_version=body_contact_surface.VERSION,
                body_contact_point_world=cen.tolist(),closest_body_face=surface_hit['face'].tolist(),
                body_surface_distance_cm=round(float(surface_hit['distance'])*100,2),target_point_error_cm=round(float(surface_hit['original_point_error'])*100,2),
                effective_target_world=(cen-surface_hit['residual']).tolist(),allowed_surface_region=c.get('allowed_surface_region'),
                legacy_patch_scene_gap_cm=round(scene_gap*100,2),target_region_method=surface_hit['target_region_method'])
        if exception:
            # The missing surface cannot be a pose-quality gate. Keep the raw
            # scene gap; check the body against the unchanged authored target.
            from hsi.guided_motion.fixed_pose_policy import HARD_M
            pos_cm = 100 * float(np.linalg.norm(off)); limit = 100 * HARD_M
            rows[-1].update(surface_distance_exception=exception,surface_verified=False,
                            body_target_tol_cm=limit,normal_gate_cm=round(pos_cm,2),
                            normal_source='contact' if sw is not None else 'unknown',
                            passed=pos_cm < limit and tg <= ttol,
                            excess_cm=round(max(0.,pos_cm-limit)+max(0.,tg-ttol),2))
    return rows


def evaluate(V, faces, scene, sdf_signed, contacts, m=None, regions=None, part_labels=None, floor_z=None, vposer_mean_joint_deg=None, need_type=True):
    """The unified metric of one pose. V [10475,3] SMPL-X world vertices; sdf_signed [V] scene SDF (>0 outside) or None;
    contacts: rich contact dicts (body_part/feature, body_patch.vertices, target, contact_type, surface_normal); part_labels: [V] LBS-argmax
    joint names (optional: per-joint listing + feet-below-floor)."""
    m = m or metric_config(); V = np.asarray(V, np.float64); regions = regions if regions is not None else load_regions(len(V))
    col = collision(V, faces, scene, sdf_signed, contacts, m, regions, need_type)
    nn, limb, sup, names = col['nn'], regions['limb'], regions['support'].astype(bool), regions['limb_names']
    limbs = {}
    for i, n in enumerate(names):
        mv = limb == i; mp = (limb[nn] == i) if len(nn) else np.zeros(0, bool)
        limbs[n] = dict(depth_cm=_cm(max(_mx(col['scan_ex'], mp), _mx(col['sdf_ex'], mv))), raw_cm=_cm(max(_mx(col['scan_raw'], mp), _mx(col['sdf_raw'], mv))),
                        scan_cm=_cm(_mx(col['scan_ex'], mp)), sdf_cm=_cm(_mx(col['sdf_ex'], mv)),
                        pass_through_cm=_cm(max(_mx(col['scan_raw'], mp & ~sup[nn] if len(nn) else mp), _mx(col['sdf_raw'], mv & ~sup))))
    dep, raw = frame_depth_cm(col)
    out = dict(version=m['version'], seated=bool(col['seat_contacts']), seat_contacts=col['seat_contacts'],
               depth_max_cm=round(dep, 2), depth_raw_max_cm=round(raw, 2),
               scan_in_body=dict(raw_max_cm=_cm(col['scan_raw'].max() if len(nn) else 0.), max_cm=_cm(col['scan_ex'].max() if len(nn) else 0.),
                                 raw_points=int(col['inside'].sum()), points=int((col['scan_ex'] > 0).sum())),
               scene_sdf=dict(raw_max_cm=_cm(col['sdf_raw'].max()), max_cm=_cm(col['sdf_ex'].max()), available=col['has_sdf']),
               support_excess_cm=_cm(max(_mx(col['sdf_ex'], sup), _mx(col['scan_ex'], sup[nn]) if len(nn) else 0.)),
               limbs=limbs)
    if part_labels is not None:
        lab = np.asarray(part_labels); pp = lab[nn] if len(nn) else np.zeros(0, lab.dtype)
        pd = {str(q): _cm(max(_mx(col['scan_ex'], pp == q), _mx(col['sdf_ex'], lab == q))) for q in np.unique(lab)}
        out['parts_depth_cm'] = {q: v for q, v in pd.items() if v > 0}
    rows = contact_rows(V, contacts, scene, m, need_type); out['contacts'] = rows
    feet = {}
    if floor_z is not None and part_labels is not None:
        lab = np.asarray(part_labels); under = floor_z - V[:, 2]; onfloor = set()
        for c in contacts:
            t = target(c)
            if t is not None and 'sole' in feature(c) and abs(t[2] - floor_z) <= m['floor_target_cm'] / 100: onfloor.add('left' if feature(c).startswith('left') else 'right')
        for s in sorted(onfloor):
            for q in (f'{s}_ankle', f'{s}_foot'):
                if (lab == q).any() and under[lab == q].max() > 0: feet[q] = round(float(under[lab == q].max()) * 100, 1)
    out['feet_below_floor_cm'] = feet; out['floor_z'] = floor_z
    if m.get('limb_crossing', True):
        try: out['limb_crossings'] = limb_crossings(V, faces, scene, contacts, part_labels)
        except Exception as e: out['limb_crossings'] = []; out['limb_crossing_error'] = f'{type(e).__name__}: {e}'   # never kill a stage over this check
    if vposer_mean_joint_deg is not None: out['vposer_mean_joint_deg'] = round(float(vposer_mean_joint_deg), 1)
    out['gate'] = gate(out, m)
    return out


def attach_self_collision(report, self_report, m=None):
    """Attach measured cross-body overlap to the existing local quality/ranking rule."""
    report['self_collision']=self_report
    report['gate']=gate(report,m or metric_config())
    return report


def gate(r, m):
    """Pass/fail + ranking parts (the single gate: keyframe_repair, gate_all, param_search)."""
    fails, ex = [], 0.
    for n, l in r['limbs'].items():
        if l['depth_cm'] > m['scene_cm']:
            fails.append(f"{n} {l['depth_cm']} cm inside the scene beyond allowances (scan {l['scan_cm']} / sdf {l['sdf_cm']}; raw {l['raw_cm']}, non-support {l['pass_through_cm']})")
            ex += l['depth_cm'] - m['scene_cm']
    for x in r.get('limb_crossings') or []:   # a limb through a thin wall (shallow depth everywhere, see limb_crossings)
        fails.append(f"{x['limb']} passes through the scan ({x['bone']} crosses a surface {x['at_cm']} of {x['length_cm']} cm along the bone)"); ex += m['scene_cm']
    fl = {k: v for k, v in r['feet_below_floor_cm'].items() if v > m['feet_below_floor_cm']}
    if fl: fails.append(f'feet below the floor {fl}'); ex += sum(v - m['feet_below_floor_cm'] for v in fl.values())
    for c in r['contacts']:
        if not c['passed']:
            if c.get('surface_distance_exception'):
                fails.append(f"{c['feature']} contact: body-to-original-target {c['position_error_cm']} cm (hard {c['body_target_tol_cm']}), tangential {c['tangential_cm']} cm (tol {c['tangential_tol_cm']}); scene surface remains unverified")
            else:fails.append(f"{c['feature']} contact: normal gap {c['normal_gap_cm']} cm (tol {c['normal_tol_cm']}), tangential {c['tangential_cm']} cm (tol {c['tangential_tol_cm']})")
            ex += c['excess_cm']
    self_report=r.get('self_collision') or {}
    self_excess=float(self_report.get('max_excess_depth_cm',0.))
    # region pairs joined by a self contact are not counted
    from self_collision_policy import exempt_pairs, exempt_report_pair
    exempt=exempt_pairs([dict(body_part=c['feature'],target_body_feature=c.get('target_body_feature')) for c in r['contacts']])
    pairs=[p for p in self_report.get('pairs',[]) if not exempt_report_pair(p.get('pair'),exempt)]
    if exempt and self_report:
        tol=100*float(self_report.get('tolerance_m') or 0.)
        self_excess=max(0.,max((p['max_depth_cm'] for p in pairs),default=0.)-tol)
        r['self_collision_exempt_pairs']=exempt
    if self_excess>m['scene_cm']:
        worst=max(pairs,key=lambda p:p['max_depth_cm'],default={})
        fails.append(f"self collision {worst.get('pair','cross-body')}: {worst.get('max_depth_cm',self_report['max_depth_cm']):.2f} cm raw, {self_excess:.2f} cm beyond allowed overlap")
        ex+=self_excess-m['scene_cm']
    soft = self_excess + r['depth_max_cm'] + sum(c.get('normal_gate_cm', c['normal_gap_cm']) for c in r['contacts']) + sum(max(0., c['tangential_cm'] - c['tangential_tol_cm']) for c in r['contacts'])
    return dict(passed=not fails, failures=fails, n_failures=len(fails), excess_cm=round(ex, 2), soft_cm=round(soft, 2))


def rank_key(r):
    """Sort key (smaller = better): VLM naturalness rejection (0/1, only after a naturalness VLM verdict, see naturalness), failures,
    summed excess beyond the gate (cm), then soft_cm (max allowed-region depth + contact normal gaps + tangential excess) as tie-break."""
    g = r['gate'] if 'gate' in r else r; return (int(bool(g.get('natural_rejected'))), g['n_failures'], g['excess_cm'], g['soft_cm'])


def close(a, b, m=None):
    """Two candidates are 'close' (judge decides) when they have the same rejection state and number of failures and their excess /
    soft differ by at most metric.close (abc_config.json)."""
    m = m or metric_config(); c = m['close']; ka, kb = rank_key(a), rank_key(b)
    return ka[:2] == kb[:2] and abs(ka[2] - kb[2]) <= c['excess_cm'] and abs(ka[3] - kb[3]) <= c['soft_cm']


# ---------------------------------------------------------------- naturalness drift
BODY22 = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot',
          'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist']
PARENTS22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def bone_angles(J1, J2):
    """Per joint (22, root 0): angle (deg) between the parent->joint bone directions of two 22-joint skeletons (no rest-pose assumption)."""
    out = np.zeros(22)
    for j in range(1, 22):
        a, b = J1[j] - J1[PARENTS22[j]], J2[j] - J2[PARENTS22[j]]
        out[j] = np.degrees(np.arccos(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9), -1, 1)))
    return out


def draft_drift(J_draft, J_fit, m=None):
    """(a) draft keyframe -> its VPoser fit: pelvis-relative joint position change (cm) and bone angle (deg), 22 body joints."""
    nm = (m or metric_config())['naturalness']; t = nm['draft_to_fit']; J1, J2 = np.asarray(J_draft)[:22], np.asarray(J_fit)[:22]
    d = 100 * np.linalg.norm((J1 - J1[0]) - (J2 - J2[0]), axis=1); ang = bone_angles(J1, J2)
    over = sorted({BODY22[j] for j in range(22) if (BODY22[j] in nm['key_joints'] and d[j] > t['key_joint_cm']) or (BODY22[j] in nm['angle_joints'] and ang[j] > t['bone_angle_deg'])})
    trig = [f'mean joint {d.mean():.1f} cm > {t["mean_joint_cm"]}'] if d.mean() > t['mean_joint_cm'] else []
    if over: trig.append(f'joints over threshold {over}')
    return dict(mean_joint_cm=round(float(d.mean()), 2), joint_cm={BODY22[j]: round(float(d[j]), 1) for j in range(22)},
                bone_angle_deg={BODY22[j]: round(float(ang[j]), 1) for j in range(1, 22)}, over_joints=over, triggered=bool(trig), reasons=trig)


def projection_drift(mean_deg, per_joint_deg, m=None):
    """(b) optimized pose -> its VPoser projection: mean / per-joint rotation change (deg) from the Diagnoser's projection report."""
    t = (m or metric_config())['naturalness']['projection']; over = sorted(j for j, v in per_joint_deg.items() if v > t['joint_deg'])
    trig = ([f'mean {mean_deg:.1f} deg > {t["mean_joint_deg"]}'] if mean_deg > t['mean_joint_deg'] else []) + ([f'joints over {t["joint_deg"]} deg {over}'] if over else [])
    return dict(mean_joint_deg=round(float(mean_deg), 1), over_joints=over, triggered=bool(trig), reasons=trig)


def natural_rejected(verdict, draft_body_pose, body_pose, m=None):
    """A pose is rejected by a naturalness VLM verdict when: needs_redraft (no A/B/C variant of this pose is acceptable), or
    revert_to_draft_joints and any named joint's LOCAL rotation is more than revert_tol_deg (geodesic) from the draft's
    (draft planned_motion local_rotations ARE SMPL-X body_pose: FK error 0.00 cm, diag/unified_abc/check_draft_rot.py)."""
    if not verdict: return False
    if verdict['verdict'] == 'needs_redraft': return True
    if verdict['verdict'] != 'revert_to_draft_joints' or draft_body_pose is None: return False
    from scipy.spatial.transform import Rotation as R
    tol = (m or metric_config())['naturalness']['revert_tol_deg']; a, b = np.asarray(draft_body_pose).reshape(21, 3), np.asarray(body_pose).reshape(21, 3)
    return any(np.degrees((R.from_rotvec(a[k - 1]) * R.from_rotvec(b[k - 1]).inv()).magnitude()) > tol
               for k in (BODY22.index(j) for j in verdict.get('joints', []) if j in BODY22[1:]))
