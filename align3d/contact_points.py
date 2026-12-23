"""Current back/gluteal record_point calls use body_contact_surface.py.
The anchor helpers below remain for other contacts and historical provenance.

Body contact points ON the skin.

Old: every consumer used the MEAN of the patch vertices ('skin_patch_centroid'). For the bilateral 'gluteal' patch (union of the left and
right buttock patches) that mean lies between the cheeks, several cm inside the body; the optimizer pulled that interior point onto the
seat target, the old metric measured centroid-to-target.
New ('surface' contact point): one fixed skin point per patch, defined once on the SMPL-X template and carried as a barycentric point of
one mesh triangle, so it is ON the skin in every pose and differentiable (a weighted sum of 3 posed vertices):
  * single-sided patches: the patch centroid cast along the patch's template outward normal onto the template mesh (nearest hit);
  * 'gluteal' (bilateral): two skin points, one per cheek (the left_gluteal / right_gluteal anchors). Position residual (residual):
    along the contact surface normal the LOWER cheek point (soft-min, 5 mm) goes onto the target plane, tangentially the mean of the two
    cheek points goes to the target. A single 'centre' point is between the cheeks (measured -1.8..+1.3 cm from the skin; the buttock
    skin protrudes up to 3.4 cm beyond it, diag/contact_surface_points/points_inside_body.json).
  * palm / sole (+ index tip, one vertex): unchanged = the patch centroid.
Pure numpy (template anchors) + optional torch (posed points). Diagnostics: diag/contact_surface_points/.
Switch: optimize_frame_pose --contact_point {centroid,surface} (abc_config.json defaults A/B carry 'surface'), pose_metric
metric.contact_point, draft authoring env CONTACT_POINT (mode). Default everywhere: 'centroid' = exactly the behaviour .
the anchors are stored ONCE in the body contact registry
(hsi/body_contact_registry.json, built with this module's anchor); anchors returns the registry entry when the patch is the
registry patch (identical values), so planner id -> patch -> skin point is one definition. env BODY_CONTACT_REGISTRY=0 = compute here.
"""
import hsi_paths
import functools, json
from pathlib import Path
import numpy as np

TEMPLATE = Path(hsi_paths.gvhmr_ckpt('body_models/smplx/SMPLX_NEUTRAL.npz'))
CENTROID_FEATURES = ('left_palm', 'right_palm', 'left_sole', 'right_sole', 'right_index_tip', 'left_index_tip')
MODES = ('centroid', 'surface')


def mode(explicit=None):
    """Contact-point mode: explicit value, else env CONTACT_POINT, else the abc_config.json selected by env ABC_CONFIG (defaults.contact_point),
    else 'centroid'. Since ABC_CONFIG defaults to 1 (abc_config.json: surface); ABC_CONFIG=0 -> centroid."""
    import os
    m = explicit or os.environ.get('CONTACT_POINT', '') or _config_mode(os.environ.get('ABC_CONFIG', '1')) or 'centroid'
    if m not in MODES: raise ValueError(f'contact point mode {m!r} not in {MODES}')
    return m


@functools.lru_cache(maxsize=8)
def _config_mode(env):
    if env in ('', '0'): return ''
    cfg = Path(hsi_paths.hsi('abc_config.json')) if env == '1' else Path(env)
    return json.loads(cfg.read_text())['defaults'].get('contact_point', '')


@functools.lru_cache(maxsize=4)
def template(path=None):
    d = np.load(str(path or TEMPLATE), allow_pickle=True)
    return np.asarray(d['v_template'], np.float64), np.asarray(d['f'], np.int64)


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); vn = np.zeros_like(v)
    for k in range(3): np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def ray_hits(o, d, v, f):
    """All intersections of the line o + t d with the mesh (Moller-Trumbore, both directions): (t, face index, barycentric [3])."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; e1, e2 = b - a, c - a
    p = np.cross(d, e2); det = (e1 * p).sum(1); ok = np.abs(det) > 1e-12; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = o - a; u = (s * p).sum(1) * inv; q = np.cross(s, e1); w = (q @ d) * inv; t = (e2 * q).sum(1) * inv
    hit = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
    idx = np.flatnonzero(hit)
    return t[idx], idx, np.stack([1 - u[idx] - w[idx], u[idx], w[idx]], 1)


def anchor(ids, v=None, f=None, normal=None):
    """Skin anchor of one patch on the template: the patch centroid cast along the patch outward normal (mean vertex normal) onto the
    mesh, nearest intersection on either side. Returns dict(face=[3 vertex ids], bary=[3], offset_m = signed centroid->skin distance
    along the normal (>0: the centroid was inside), patch_dist_m = distance of the anchor to the nearest patch vertex)."""
    if v is None: v, f = template()
    ids = np.asarray(ids, int); c = v[ids].mean(0)
    n = vertex_normals(v, f)[ids].mean(0) if normal is None else np.asarray(normal, float); n = n / np.linalg.norm(n)
    t, fi, bc = ray_hits(c, n, v, f)
    if not len(t):
        k = ids[np.argmin(np.linalg.norm(v[ids] - c, axis=1))]
        return dict(face=[int(k)] * 3, bary=[1., 0., 0.], offset_m=float((v[k] - c) @ n), patch_dist_m=0., method='nearest patch vertex (no ray hit)')
    j = int(np.argmin(np.abs(t))); face = f[fi[j]]; p = bc[j] @ v[face]
    return dict(face=face.tolist(), bary=[float(x) for x in bc[j]], offset_m=float(t[j]), patch_dist_m=float(np.linalg.norm(v[ids] - p, axis=1).min()),
                method='template patch centroid cast along the template outward normal onto the skin (nearest hit)')


def anchors(feature, ids, registry=None, v=None, f=None):
    """List of skin anchors for one contact feature (empty = centroid feature). 'gluteal' = the two cheek anchors (left/right_gluteal
    patches from the registry, else the two halves of the union split by template x)."""
    if feature in CENTROID_FEATURES: return []
    if v is None:
        reg = _registry_anchors(feature, ids)
        if reg is not None: return reg
    if v is None: v, f = template()
    ids = np.asarray(ids, int)
    if feature == 'gluteal':
        if registry and 'left_gluteal' in registry and 'right_gluteal' in registry:
            parts = [registry['left_gluteal']['vertices'], registry['right_gluteal']['vertices']]
        else: parts = [ids[v[ids, 0] > 0], ids[v[ids, 0] <= 0]]
        return [dict(anchor(p, v, f), part=s) for p, s in zip(parts, ('left_gluteal', 'right_gluteal')) if len(p)]
    return [dict(anchor(ids, v, f), part=feature)]


REGISTRY_JSON = Path(hsi_paths.hsi('body_contact_registry.json'))


@functools.lru_cache(maxsize=2)
def _registry_entries(path=str(REGISTRY_JSON)):
    p = Path(path)
    return json.loads(p.read_text())['entries'] if p.exists() else {}


def _registry_anchors(feature, ids):
    """body contact registry: the stored skin point(s) of
    registry part `feature` when `ids` is its registry patch (same anchor on the same template -> identical values; one definition for
    every stage). None -> compute as before (unknown feature, a different patch, or env BODY_CONTACT_REGISTRY=0)."""
    import os, copy
    if os.environ.get('BODY_CONTACT_REGISTRY', '1') in ('0', 'off', 'false'): return None
    e = _registry_entries().get(str(feature))
    if not e or [int(x) for x in np.asarray(ids).ravel()] != [int(x) for x in e['patch']['vertices']]: return None
    if e['contact_point']['mode'] == 'centroid': return []
    return copy.deepcopy(e['contact_point']['skin_points'])


def record_anchors(rec, registry=None):
    """Anchors of a rich contact record: body_patch.surface_points when the export stored them, else computed from the template."""
    bp = rec.get('body_patch') or {}
    if bp.get('surface_points') is not None: return bp['surface_points']
    return anchors(str(rec.get('body_part', rec.get('feature', ''))), bp.get('vertices', rec.get('vertices')), registry)


def points(V, ids, anc):
    """Posed contact points [k,3] (numpy or torch V [N,3]): the anchors' barycentric skin points, or [centroid] when anc is empty."""
    if not anc: return V[ids].mean(0)[None]
    if type(V).__module__.startswith('torch'):  # no torch import for numpy callers (login-node diagnostics)
        import torch
        F = torch.as_tensor([a['face'] for a in anc], device=V.device); B = torch.as_tensor([a['bary'] for a in anc], device=V.device, dtype=V.dtype)
        return (V[F] * B[..., None]).sum(1)
    F = np.asarray([a['face'] for a in anc]); B = np.asarray([a['bary'] for a in anc])
    return (np.asarray(V)[F] * B[..., None]).sum(1)


def point(V, ids, anc):
    """One representative point (the position-loss / tangential-metric point): the single anchor, or the mean of the gluteal cheek
    anchors (both ON the skin; their mean is only the reference of the pair's tangential offset, see points for gaps)."""
    return points(V, ids, anc).mean(0)


def record_point(V, rec, contact_point=None):
    """Back/gluteal use the closest anatomical surface point to this target.
    Other features retain their configured centroid/skin-anchor policy."""
    import body_contact_surface
    if body_contact_surface.enabled(rec): return body_contact_surface.query(V,rec)['point']
    bp = rec.get('body_patch') or {}; ids = bp.get('vertices', rec.get('vertices'))
    m = contact_point or rec.get('contact_point', 'centroid')
    return point(V, ids, record_anchors(rec) if m == 'surface' else [])


def residual(P, region, normal, tau=.005):
    """torch: position residual of a multi-point (bilateral gluteal) contact. P [k,3] skin points, region = ContactTargetRegion, normal =
    contact surface normal (scene side, unit) or None. Tangential part: mean of P to the target (region disk honoured); normal part: the
    soft-min (tau) of the points' signed heights above the target plane. One point or no normal: region.residual of the mean."""
    import torch
    m = P.mean(0)
    if len(P) == 1 or normal is None: return region.residual(m)
    c = region.closest(m[None])[0]; r = m - c; rt = r - (r * normal).sum() * normal
    h = ((P - c) * normal).sum(-1); s = -tau * torch.logsumexp(-h / tau, 0) + tau * np.log(len(P))
    return rt + s * normal






if __name__ == '__main__':
    import sys
    reg = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else None
    if reg:
        for k, r in reg.items():
            if isinstance(r, dict) and r.get('vertices'):
                print(k, [(a['part'], round(100 * a['offset_m'], 2), round(100 * a['patch_dist_m'], 2)) for a in anchors(k, r['vertices'], reg)])
