"""Moving scan objects of a draft (motion_spec metadata.moving_objects: a scan fragment cropped by an axis-aligned box and moved by the
per-frame rigid object_transforms of frame_specs.json), with exactly the rules guided_motion/bake_video.py uses for the draft video.

shared by the result viewer (the
fragment is animated, the static scene loses it) and the A/B/C collision scene (the fragment's original copy is removed, a held object is
represented by its contacts only).
    specs(draft_dir) -> [dict(id, bounds{min,max}, evidence)]
    matrices(draft_dir, object_id) -> [n_frames, 4, 4] world matrices (frame 1 = index 0)
    inside(vertices, bounds) -> bool mask (bake_video: min <= v <= max on all axes)
    remove(mesh, specs) -> trimesh without the faces that touch a moving fragment (bake_video separates the selected vertices)"""
import json
from pathlib import Path
import numpy as np


def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def specs(draft_dir):
    spec = _read(Path(draft_dir) / 'motion_spec.json') or {}
    return [dict(id=m['id'], bounds=m['bounds'], evidence=m.get('evidence')) for m in (spec.get('metadata') or {}).get('moving_objects', [])
            if m.get('bounds')]


def _rot(axis, deg):
    a = np.asarray(axis, float); a = a / max(np.linalg.norm(a), 1e-12); t = np.radians(float(deg)); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def matrix(t):
    """bake_video.animate_object: Translation(origin + translation) @ R @ Translation(-origin)."""
    R = _rot(t['axis'], t['angle_degrees']); o = np.asarray(t['origin'], float); M = np.eye(4)
    M[:3, :3] = R; M[:3, 3] = o + np.asarray(t['translation'], float) - R @ o
    return M


def matrices(draft_dir, object_id):
    frames = _read(Path(draft_dir) / 'frame_specs.json') or []
    out = []
    for f in frames:
        t = (f.get('object_transforms') or {}).get(object_id)
        out.append(matrix(t) if t else (out[-1] if out else np.eye(4)))
    return np.asarray(out)


def inside(vertices, bounds):
    V = np.asarray(vertices); return np.all((V >= np.asarray(bounds['min'])) & (V <= np.asarray(bounds['max'])), axis=1)


def remove(mesh, object_specs):
    """The static part of a scene mesh: every face with a vertex inside a moving fragment's box is dropped."""
    if not object_specs: return mesh
    sel = np.zeros(len(mesh.vertices), bool)
    for s in object_specs: sel |= inside(mesh.vertices, s['bounds'])
    keep = ~sel[np.asarray(mesh.faces)].any(1)
    out = mesh.submesh([np.nonzero(keep)[0]], append=True)
    return out




def carriers(draft_dir, pad_m=.03, spread_m=.02):
    """{contact id: moving object id} for contacts whose target RIDES a moving fragment: every target of the contact, mapped back by the inverse object transform of its frame, lands on
    one rest point (spread <= spread_m) inside the fragment's box padded by pad_m."""
    S = specs(draft_dir); frames = _read(Path(draft_dir) / 'frame_specs.json') or []
    if not S: return {}
    Ms = {s['id']: matrices(draft_dir, s['id']) for s in S}; pts = {}
    for i, f in enumerate(frames):
        for c in f.get('contacts', []):
            t = c.get('target_world')
            if t is not None and c.get('id'): pts.setdefault(c['id'], []).append((i, np.asarray(t, float)))
    out = {}
    for cid, P in pts.items():
        for s in S:
            M = Ms[s['id']]; L = np.array([np.linalg.solve(M[min(i, len(M) - 1)], np.r_[t, 1])[:3] for i, t in P])
            lo, hi = np.asarray(s['bounds']['min']) - pad_m, np.asarray(s['bounds']['max']) + pad_m; m = np.median(L, 0)
            if np.all((m >= lo) & (m <= hi)) and float(np.linalg.norm(L - m, axis=1).max()) <= spread_m: out[cid] = s['id']; break
    return out
