"""Body vertex normals and signed body distance (positive = outside the body) of scene points."""
import hsi_paths

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GVHMR_ROOT = hsi_paths.GVHMR

# SMPL body-part → representative vertex IDs. Mean of each cluster
# approximates the part's world position. Same table as agent_refine.py /
# optimize_motion.py, so the plan's `contacts[].part` names resolve to the
# identical probes Stage 1 uses.
SMPL_PART_VERTS: dict[str, list[int]] = {
    "head":           [411, 412, 444, 449],
    "neck":           [3057, 3068, 3070, 3071],
    "torso":          [3500, 3024, 6388, 6390],
    "back":           [3502, 1305, 4779, 1306],
    "chest":          [3023, 3024, 3025, 1305],
    "hip":            [1206, 4647, 3500, 3502, 1307, 4789],
    "left_shoulder":  [619, 620, 768],
    "right_shoulder": [4099, 4100, 4244],
    "left_elbow":     [1654, 1655, 1735],
    "right_elbow":    [5114, 5115, 5188],
    "left_wrist":     [2244, 2095, 2110],
    "right_wrist":    [5705, 5564, 5577],
    "left_hand":      [2244, 2095, 2110, 2208],
    "right_hand":     [5705, 5564, 5577, 5670],
    "left_knee":      [1010, 1011, 1100],
    "right_knee":     [4478, 4479, 4567],
    "left_foot":      [3334, 3392, 3463, 3329],
    "right_foot":     [6739, 6856, 6845, 6747],
}


# ────────────────────────────────────────────────────────────────────────────
# Plan keyframes + contact-target resolution (mirrors agent_refine Stage 1)
# ────────────────────────────────────────────────────────────────────────────








# ────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ────────────────────────────────────────────────────────────────────────────


def _vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Area-weighted vertex normals for a batch of meshes.

    verts: (L, V, 3) float, faces: (F, 3) long  →  (L, V, 3) unit normals.
    """
    v0 = verts[:, faces[:, 0]]                      # (L, F, 3)
    v1 = verts[:, faces[:, 1]]
    v2 = verts[:, faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)      # area-weighted face normals
    vn = torch.zeros_like(verts)
    for k in range(3):
        vn.index_add_(1, faces[:, k], fn)
    return torch.nn.functional.normalize(vn, dim=-1, eps=1e-8)






@torch.no_grad()
def _sdf_to_body(
    scene_pts: torch.Tensor,      # (S, 3)
    body_verts: torch.Tensor,     # (V, 3)
    body_normals: torch.Tensor,   # (V, 3)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed distance of scene points to the body surface (vertex-based).

    Returns (sdf (S), nn_idx (S)). sdf < 0 → scene point is inside the
    body. Sign comes from the outward body normal at the closest vertex;
    magnitude is the Euclidean distance (better than the plane distance
    near curved regions)."""
    # Chunk over scene points: the full (S, V) cdist is S*V*4 bytes — 14 GB for the 520k-point bookcase crop of 816e996553. ~2 GB per chunk.
    V = len(body_verts)
    chunk = max(1024, int(2e9 // (max(V, 1) * 4)))
    dists, idxs = [], []
    for s0 in range(0, len(scene_pts), chunk):
        d = torch.cdist(scene_pts[s0:s0 + chunk], body_verts)      # (s, V)
        dm, im = d.min(dim=1)
        dists.append(dm); idxs.append(im)
        del d
    dist = torch.cat(dists); idx = torch.cat(idxs)
    side = ((scene_pts - body_verts[idx]) * body_normals[idx]).sum(dim=-1)
    return torch.sign(side) * dist, idx


# ────────────────────────────────────────────────────────────────────────────
# CHECK — per-frame collision / floating report
# ────────────────────────────────────────────────────────────────────────────




# ────────────────────────────────────────────────────────────────────────────
# OPTIMIZE — SDF-direction penetration push-out + floating pull-down
# ────────────────────────────────────────────────────────────────────────────






# ────────────────────────────────────────────────────────────────────────────
# Export (same fused-PLY / per-frame-node-GLB layout as optimize_motion.py)
# ────────────────────────────────────────────────────────────────────────────






# ────────────────────────────────────────────────────────────────────────────
# CLI / main
# ────────────────────────────────────────────────────────────────────────────






