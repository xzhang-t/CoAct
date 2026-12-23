"""Hand-held props of a draft: a cue, marker, racket ... that is NOT in the scan. The draft author declares it once
(motion_spec metadata.held_props) at a reference frame in world coordinates; from then on it is rigidly attached to a HAND FRAME
computed from the body vertices (SMPL-X J_regressor: wrist, index1, middle1, pinky1), so it follows the hand of ANY motion that has
vertices -- the draft, A/B/C / repaired keyframes, the fitted GVHMR motion. It is never optimized, collided or scored.

Spec (author):
    {"id": "cue", "hand": "right"|"left", "shape": "cylinder"|"box", "reference_frame": 40,
     "start_world": [x,y,z], "end_world": [x,y,z], # cylinder axis / box long axis at the reference frame
     "radius_m": 0.012 (cylinder) | "size_m": [w, h] (box cross-section), "evidence": "..."}
Switch: env HELD_PROPS=0 or run_config {"held_props": false} turns every use off (author section, bake, renders, viewer).
    specs(draft_dir) -> [spec] local_mesh(spec, V_ref) -> (local vertices [n,3], faces [m,3])
    hand_frame(V, hand) -> 4x4 posed(local, V, hand) -> world vertices for one body (V [10475,3])
    posed_keep_rotation(local, V_draft, V, hand) -> draft-frame orientation, moved with the palm"""
import hsi_paths
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(hsi_paths.smplx('male'))
# SMPL-X joint ids: wrist, index1, middle1, pinky1
JOINTS = dict(left=(20, 25, 28, 31), right=(21, 40, 43, 46))
_REG = {}


def enabled(cfg=None):
    if os.environ.get('HELD_PROPS', '1').lower() in ('0', 'off', 'false'): return False
    return bool((cfg or {}).get('held_props', True))


def regressor():
    """{joint id: (vertex ids, weights)} of the hand-frame joints (sparse rows of the SMPL-X J_regressor)."""
    if not _REG:
        J = np.load(MODEL, allow_pickle=True)['J_regressor']; J = J.toarray() if hasattr(J, 'toarray') else np.asarray(J)
        for j in sorted({j for t in JOINTS.values() for j in t}):
            idx = np.nonzero(J[j] > 1e-8)[0]; _REG[j] = (idx, J[j, idx] / J[j, idx].sum())
    return _REG


def _joint(V, j):
    idx, w = regressor()[j]; return (np.asarray(V)[idx] * w[:, None]).sum(0)


def hand_frame(V, hand):
    """4x4 world transform of the hand: origin wrist, x -> middle1, z = palm normal-ish (x cross (index1 - pinky1)), y = z cross x."""
    w, i1, m1, p1 = (_joint(V, j) for j in JOINTS[hand])
    x = m1 - w; x /= max(np.linalg.norm(x), 1e-9)
    z = np.cross(x, i1 - p1); z /= max(np.linalg.norm(z), 1e-9); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, w
    return M


def world_mesh(spec, n=20):
    """Prop mesh in world coordinates at its reference frame."""
    a, b = np.asarray(spec['start_world'], float), np.asarray(spec['end_world'], float); ax = b - a; L = np.linalg.norm(ax); ax /= max(L, 1e-9)
    h = np.array([0., 0., 1.]) if abs(ax[2]) < .9 else np.array([0., 1., 0.]); u = np.cross(ax, h); u /= np.linalg.norm(u); v = np.cross(ax, u)
    if spec.get('shape', 'cylinder') == 'box':
        sw, sh = [float(x) / 2 for x in spec.get('size_m', [.02, .02])]
        ring = [u * sw + v * sh, -u * sw + v * sh, -u * sw - v * sh, u * sw - v * sh]; k = 4
    else:
        r = float(spec.get('radius_m', .01)); ring = [r * (u * np.cos(t) + v * np.sin(t)) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]; k = n
    V = np.array([a + q for q in ring] + [b + q for q in ring] + [a, b])
    F = [(i, (i + 1) % k, k + (i + 1) % k) for i in range(k)] + [(i, k + (i + 1) % k, k + i) for i in range(k)]
    F += [(2 * k, (i + 1) % k, i) for i in range(k)] + [(2 * k + 1, k + i, k + (i + 1) % k) for i in range(k)]
    return V, np.asarray(F, int)


def grip_spec(spec, V_ref):
    """the prop's axis comes from the HAND, not from the author's start/end -- a fist (power) grip holds a
    cylinder ACROSS the palm, so its axis is the hand frame's across-palm direction (index side <-> little-finger side) through the
    palm centre (mean of wrist, index1, middle1, pinky1), signed toward the author's end point; grip_fraction (default 0.25: the tip end sticks out of the fist) is where
    along the length the palm holds it. The author's placement put a 13 cm marker lengthwise inside the curled fingers (flipchart,
    hidden). HELD_PROP_GRIP=author keeps the authored start/end."""
    if os.environ.get('HELD_PROP_GRIP', 'across_palm') == 'author' or spec.get('grip') == 'author': return spec
    M = hand_frame(V_ref, spec['hand']); y = M[:3, 1]
    a, b = np.asarray(spec['start_world'], float), np.asarray(spec['end_world'], float); L = float(np.linalg.norm(b - a))
    if np.dot(b - a, y) < 0: y = -y
    c = np.mean([_joint(V_ref, j) for j in JOINTS[spec['hand']]], 0); g = float(spec.get('grip_fraction', .25))
    return dict(spec, start_world=(c - g * L * y).tolist(), end_world=(c + (1 - g) * L * y).tolist(), grip_mode='across_palm')


def local_mesh(spec, V_ref):
    """Prop vertices in the hand frame of the reference body V_ref (constant from then on)."""
    W, F = world_mesh(grip_spec(spec, V_ref)); M = np.linalg.inv(hand_frame(V_ref, spec['hand']))
    return (np.c_[W, np.ones(len(W))] @ M.T)[:, :3], F


def posed(local, V, hand):
    M = hand_frame(V, hand); return (np.c_[local, np.ones(len(local))] @ M.T)[:, :3]


def palm_centre(V, hand):
    """mean of wrist, index1, middle1, pinky1 (the grip point of grip_spec)."""
    return np.mean([_joint(V, j) for j in JOINTS[hand]], 0)


def posed_keep_rotation(local, V_draft, V, hand):
    """the prop keeps
    its world orientation of the DRAFT frame (V_draft = draft body at that keyframe) and is only translated with the palm centre
    (draft palm -> palm of the optimized body V). HELD_PROP_POSE=hand restores the rigid-in-hand pose (posed)."""
    if os.environ.get('HELD_PROP_POSE', 'keep_rotation') == 'hand': return posed(local, V, hand)
    return posed(local, V_draft, hand) + (palm_centre(V, hand) - palm_centre(V_draft, hand))




def draft_vertices(draft_dir):
    return np.load(Path(draft_dir) / 'planned_motion.npz')['vertices_world']


def specs(draft_dir, cfg=None):
    if not enabled(cfg): return []
    p = Path(draft_dir) / 'motion_spec.json'
    if not p.exists(): return []
    return [s for s in (json.loads(p.read_text()).get('metadata') or {}).get('held_props') or [] if s.get('start_world') and s.get('end_world')]


def attached(draft_dir, cfg=None):
    """[(spec, local vertices, faces)] of the draft's held props, attached at their reference frame of the draft motion."""
    S = specs(draft_dir, cfg)
    if not S: return []
    Vd = np.load(Path(draft_dir) / 'planned_motion.npz')['vertices_world']; out = []
    for s in S:
        f = int(s.get('reference_frame', 1)); L, F = local_mesh(s, Vd[min(max(f - 1, 0), len(Vd) - 1)]); out.append((s, L, F))
    return out


def validate(spec, frames):
    """Author-side check (raises AssertionError with a fixable message)."""
    assert spec.get('id') and spec.get('hand') in ('left', 'right'), f'held prop needs id and hand left|right: {spec}'
    assert spec.get('shape', 'cylinder') in ('cylinder', 'box'), f'held prop shape must be cylinder or box: {spec.get("shape")}'
    for k in ('start_world', 'end_world'): assert len(spec.get(k) or []) == 3, f'held prop {spec["id"]}: {k} must be [x, y, z]'
    L = float(np.linalg.norm(np.subtract(spec['end_world'], spec['start_world']))); assert .02 <= L <= 2.5, f'held prop {spec["id"]}: length {L:.3f} m outside 0.02-2.5 m'
    assert 1 <= int(spec.get('reference_frame', 1)) <= frames, f'held prop {spec["id"]}: reference_frame outside 1..{frames}'
    if spec.get('shape', 'cylinder') == 'cylinder': assert 0 < float(spec.get('radius_m', .01)) <= .1, f'held prop {spec["id"]}: radius_m must be in (0, 0.1]'
