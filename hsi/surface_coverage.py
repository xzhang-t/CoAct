"""Does the full official mesh already contain a proposed completion slab's contact face?

Completion proposals come from sparse ray-hit samples, which make thin parts (bike hoods,
shelf lips) look fragmented. Each STATIC proposal's contact face is sampled on a grid
and compared with the unsimplified mesh; a face that is mostly within reach of real
triangles already exists and is dropped. Moving parts are
kept: the scan holds them at one pose only and cannot follow the motion.
"""
import numpy as np
import trimesh
from hsi.contact_surface_assets import matrix_at

REACH_M = 0.015
# A proposal is placed from sparse ray hits, so it can sit a few cm off the real surface (round foam sleeves, rollers, bar hoods: median gap
# 2-4 cm). Measure coverage within the part's own position uncertainty, clipped to [REACH_M, MAX_REACH_M].
MAX_REACH_M = 0.05
# 0.25 a partially scanned surface (e.g. a saddle at 33%) counts as present.
PRESENT_FRACTION = 0.25
# with focus points (the severe-gap targets that triggered the local completion) the decision is LOCAL -- a slab is kept when the face
# region around any focus point it serves is covered < PRESENT_FRACTION. The whole-face fraction is still reported. Focus points never reach
# the model (they only select samples and judge coverage).
FOCUS_RADIUS_M = 0.10      # face region around a focus point's projection
FOCUS_NORMAL_M = 0.15      # a focus point serves a face only if it lies this close to the face plane
FOCUS_MARGIN_M = 0.05      # ... and projects inside the face (plus this margin)


def contact_face_points(part, n=9):
    h = np.asarray(part['size_m'], float) / 2; ax = part['contact_face']['axis']; side = part['contact_face']['side']
    others = [i for i in range(3) if i != ax]; u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    local = np.zeros((n * n, 3)); local[:, others[0]] = u.ravel() * h[others[0]] * .9; local[:, others[1]] = v.ravel() * h[others[1]] * .9
    local[:, ax] = side * h[ax]
    T = matrix_at(part, 1, None); return local @ T[:3, :3].T + T[:3, 3]


def focus_regions(part, focus, n=25):
    """Per focus point served by this static face: the dense face grid points within FOCUS_RADIUS_M of its projection."""
    h = np.asarray(part['size_m'], float) / 2; ax = part['contact_face']['axis']; others = [i for i in range(3) if i != ax]
    T = matrix_at(part, 1, None); R, t = T[:3, :3], T[:3, 3]; grid = contact_face_points(part, n); out = []
    for k, f in enumerate(np.asarray(focus, float).reshape(-1, 3)):
        loc = (f - t) @ R
        if abs(loc[ax] - part['contact_face']['side'] * h[ax]) > FOCUS_NORMAL_M: continue
        if any(abs(loc[i]) > h[i] + FOCUS_MARGIN_M for i in others): continue
        proj = R @ np.where(np.arange(3) == ax, part['contact_face']['side'] * h[ax], loc) + t
        sel = np.linalg.norm(grid - proj, axis=1) <= FOCUS_RADIUS_M
        if sel.any(): out.append((k, grid[sel]))
    return out


def part_reach(part, reach=REACH_M):
    return float(min(max(reach, part.get('position_uncertainty_m') or 0.), MAX_REACH_M))


def coverage_report(parts, mesh_path, reach=REACH_M, present=PRESENT_FRACTION, focus=None):
    static = [p for p in parts if not p.get('motion')]
    if not static:
        return [dict(id=p['id'], moving=True, kept=True, reason='moving part: scan cannot follow its motion') for p in parts]
    pts = {p['id']: contact_face_points(p) for p in static}
    regions = {p['id']: focus_regions(p, focus) for p in static} if focus is not None and len(focus) else {}
    allp = np.concatenate(list(pts.values())); lo, hi = allp.min(0) - .1, allp.max(0) + .1
    mesh = trimesh.load(mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene): mesh = mesh.to_geometry()
    tri = mesh.vertices[mesh.faces]; keep = ((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(1)
    rows = []
    if not keep.any():
        query = None
    else:
        query = trimesh.proximity.ProximityQuery(mesh.submesh([np.flatnonzero(keep)], append=True))
    for p in parts:
        if p.get('motion'):
            rows.append(dict(id=p['id'], moving=True, kept=True, reason='moving part: scan cannot follow its motion')); continue
        d = query.on_surface(pts[p['id']])[1] if query is not None else np.full(len(pts[p['id']]), np.inf)
        r = part_reach(p, reach);frac = float(np.mean(d < r))
        row = dict(id=p['id'], moving=False, covered_fraction=frac, reach_m=r, median_gap_m=float(np.median(d)), kept=frac < present,
                   reason=(f'{frac:.0%} of the contact face lies within {r*100:.1f} cm of the full mesh: surface already exists'
                           if frac >= present else f'only {frac:.0%} covered by the full mesh: genuinely missing or fragmented'))
        if p['id'] in regions:
            local = [dict(focus=k, covered_fraction=float(np.mean((query.on_surface(g)[1] if query is not None else np.full(len(g), np.inf)) < r)))
                     for k, g in regions[p['id']]]
            row['focus_coverage'] = local
            if local:
                worst = min(local, key=lambda x: x['covered_fraction'])
                row['kept'] = worst['covered_fraction'] < present
                row['reason'] = (f"focus {worst['focus']}: only {worst['covered_fraction']:.0%} of the face within {FOCUS_RADIUS_M*100:.0f} cm "
                                 f"of the target is covered by the full mesh (whole face {frac:.0%}): missing where it is needed" if row['kept'] else
                                 f"every served focus region is >= {present:.0%} covered (lowest {worst['covered_fraction']:.0%}; whole face {frac:.0%}): surface already exists")
        rows.append(row)
    return rows
