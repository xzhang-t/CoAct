"""Keyframe contact targets must lie on a scene surface, not in the air.

Measures, for each selected keyframe contact, the distance from the AUTHORED target
to the union of: the original scan (cropped around the targets), completed contact
slabs (contact_surface_assets.json, placed with the draft's own per-frame
transforms), authored inferred proxies (pedals, cranks) and moving scan fragments at
that frame. Body-to-target agreement is checked separately; this checks the target.
"""
import json
from pathlib import Path
import numpy as np
import trimesh
from hsi.contact_surface_assets import box_mesh, matrix_at
from hsi.direct_pose_math import rot

TOLERANCE_M = 0.02


def frame_matrix(t):
    """Same convention as bake_video.animate_object: rotate about origin, then translate."""
    R = rot(t['axis'], t['angle_degrees']); o = np.asarray(t['origin'], float)
    A = np.eye(4); A[:3, :3] = R; A[:3, 3] = o + np.asarray(t['translation'], float) - R @ o
    return A


def apply(A, v):
    return v @ A[:3, :3].T + A[:3, 3]


def proxy_mesh(spec):
    if spec['primitive'] == 'box':
        lo = np.asarray(spec['bounds']['min'], float); hi = np.asarray(spec['bounds']['max'], float)
        return trimesh.creation.box(extents=hi - lo, transform=trimesh.transformations.translation_matrix((lo + hi) / 2))
    axis = np.asarray(spec['axis_world'], float); axis /= np.linalg.norm(axis)
    T = trimesh.geometry.align_vectors([0, 0, 1], axis); T[:3, 3] = spec['center_world']
    return trimesh.creation.cylinder(radius=float(spec['radius_m']), height=float(spec['length_m']), transform=T, sections=24)


def surface_meshes(scene_dir, spec, frame_specs, ids, assets_override=None):
    """Yield actual frame geometry for both checking and local grounding.

    Crop after moving the scan, so a fragment's rest location need not be near a
    target. Never use the isolated asset preview cycle in a motion draft.
    """
    scene_dir = Path(scene_dir); inputs = json.loads((scene_dir / 'inputs.json').read_text())
    keyed = {p['frame']: p for p in frame_specs}
    scan = trimesh.load(inputs['mesh_source'], process=False)
    if isinstance(scan, trimesh.Scene): scan = scan.to_geometry()
    meta = spec.get('metadata', {})
    assets_path = scene_dir / 'contact_surface_assets.json'
    assets = assets_override if assets_override is not None else json.loads(assets_path.read_text())['parts'] if assets_path.exists() else []
    for f in ids:
        transforms = keyed[f].get('object_transforms', {})
        original = np.asarray(scan.vertices, float); v = original.copy()
        for moving in meta.get('moving_objects', []):
            if 'bounds' in moving:
                if moving['id'] not in transforms: raise ValueError('Missing actual scan transform: '+moving['id'])
                sel = np.all((original >= moving['bounds']['min']) & (original <= moving['bounds']['max']), axis=1)
                v[sel] = apply(frame_matrix(transforms[moving['id']]), original[sel])
        parts = [dict(id='original_scan', kind='measured', mesh=trimesh.Trimesh(v, scan.faces, process=False), evidence='Original scan; declared moving fragments use this frame transforms.')]
        for part in assets:
            if part.get('motion') and not {part['id'], part['motion']['controller_id']} & set(transforms):
                raise ValueError('Missing actual surface transform: '+part['id'])
            bv, bf = box_mesh(part); T = matrix_at(part, f, transforms)
            parts.append(dict(id='asset:'+part['id'], kind='inferred', mesh=trimesh.Trimesh(apply(T, bv), bf, process=False), evidence=part['evidence'], asset=part))
        for proxy in meta.get('proxy_parts', []):
            m = proxy_mesh(proxy); oid = proxy['parent_moving_object_id']
            if oid not in transforms: raise ValueError('Missing actual proxy transform: '+oid)
            m.apply_transform(frame_matrix(transforms[oid]))
            parts.append(dict(id='proxy:'+proxy['id'], kind='inferred', mesh=m, evidence=proxy['evidence']))
        yield f, parts


def keyframe_target_gaps(scene_dir, spec, frame_specs, ids, tolerance=TOLERANCE_M, assets_override=None):
    keyed = {p['frame']: p for p in frame_specs}; rows = []
    # Self-contacts have no scene surface.
    ids = [f for f in ids if any(not c.get('target_body_feature') for c in keyed[f]['contacts'])]
    for f, parts in surface_meshes(scene_dir,spec,frame_specs,ids,assets_override):
        frame_targets = [c for c in keyed[f]['contacts'] if not c.get('target_body_feature')]
        if not frame_targets:  # keyframe without scene contacts (e.g. mid-stride flight phase)
            continue
        pts = np.array([c['target_world'] for c in frame_targets], float); lo, hi = pts.min(0)-.6, pts.max(0)+.6
        cropped = []
        for part in parts:
            m = part['mesh']; tri = m.triangles
            keep = np.flatnonzero(((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(1))
            if len(keep): cropped.append(m.submesh([keep],append=True))
        if not cropped:
            rows.extend(dict(frame=f,contact_id=c['id'],feature=c['feature'],target_world=c['target_world'],nearest_surface_world=None,gap_m=float('inf'),geometry_status=c.get('geometry_status')) for c in frame_targets)
            continue
        query = trimesh.proximity.ProximityQuery(trimesh.util.concatenate(cropped))
        closest, dist, _ = query.on_surface(np.array([c['target_world'] for c in frame_targets], float))
        for c, q, d in zip(frame_targets, closest, dist):
            rows.append(dict(frame=f, contact_id=c['id'], feature=c['feature'], target_world=c['target_world'],
                             nearest_surface_world=np.round(q, 4).tolist(), gap_m=float(d), geometry_status=c.get('geometry_status')))
    rows.sort(key=lambda r: -r['gap_m'])
    return dict(max_target_surface_gap_m=rows[0]['gap_m'] if rows else 0.0, tolerance_m=tolerance,
                off_surface=[r for r in rows if r['gap_m'] >= tolerance], contacts=rows,
                surfaces='original scan + completed contact slabs + authored proxies/moving fragments at each keyframe',
                note='Complete missing geometry from original scene evidence, ground on the intended contact surface, then check distance. nearest_surface_world is diagnostic only: it does not establish surface identity and must not trigger blind snapping or whole-motion rewriting.')
