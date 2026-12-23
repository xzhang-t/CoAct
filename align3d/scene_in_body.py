"""Scene points inside the human.

The scene SDF only measures how deep BODY points sit inside the scanned volume. A thin scanned
part (backrest pad, roller, saddle, pull-up bar) that passes through the body is stored as a
~1 cm shell, so body points never read more than ~1 cm there, while the independent audit (scene
points inside the body mesh) reports 10+ cm. This module measures the audit quantity so that
Stage A can rank rigid proposals by it and B/C can push it out:

* BodyDepthGrid: interior depth of the (fixed) SMPL-X mesh on a voxel grid, for Stage A, where the
  body only moves rigidly -> scene points are mapped into the body frame and looked up.
* scene_in_body_violation: differentiable nearest-vertex signed distance (same definition as the
  audit) for B/C, where the body deforms.
Seat/knee support allowance (SceneSDF.set_support_allowance) applies the same way: near those
targets up to `depth` of overlap is not penetration.
"""
import numpy as np
import torch
import torch.nn.functional as F


def allowance_per_point(points, allowance):
    """Allowed depth per point from SceneSDF.allowance=(centers, radius, depth) (or None)."""
    if allowance is None:
        return points.new_zeros(len(points))
    centers, radius, depth = allowance
    dist = torch.cdist(points, centers).min(dim=1).values
    return depth * torch.clamp((1.25 * radius - dist) / (.25 * radius), 0, 1)


class BodyDepthGrid:
    """Depth below the skin (m, >0 inside, 0 outside) of one fixed body mesh, 1 cm voxels."""

    def __init__(self, vertices, faces, pitch=.01, pad=.03, vertex_allowance=None):
        v = vertices.detach().cpu().numpy().astype(np.float64)
        f = np.asarray(faces.detach().cpu().numpy() if torch.is_tensor(faces) else faces)
        # subdivide voxelization, hole fill and EDT on the GPU (gpu_voxel: identical to trimesh voxelized(pitch).fill / scipy
        # distance_transform_edt)
        import gpu_voxel
        hits = gpu_voxel.voxelize_subdivide_hits(v, f, pitch); o_idx = hits.min(0)
        mat = np.zeros(hits.max(0) - o_idx + 1, bool); mat[tuple((hits - o_idx).T)] = True
        mat = gpu_voxel.fill_holes(mat)
        occ = np.pad(mat, int(np.ceil(pad / pitch)))
        origin = o_idx * pitch - int(np.ceil(pad / pitch)) * pitch  # centre of voxel [0,0,0]
        # distance to the nearest outside voxel, minus half a voxel so the skin itself reads ~0
        depth = np.where(occ, np.maximum(gpu_voxel.edt(occ).astype(np.float64) * pitch - .5 * pitch, 0.), 0.)
        self.pitch = pitch
        self.origin = torch.as_tensor(origin, dtype=vertices.dtype, device=vertices.device)
        self.shape = torch.as_tensor(occ.shape, dtype=vertices.dtype, device=vertices.device)
        # grid_sample wants (N, C, D, H, W) with x indexing the last axis.
        self.grid = torch.as_tensor(depth.transpose(2, 1, 0).copy(), dtype=vertices.dtype,
                                    device=vertices.device)[None, None]
        self.allow_grid = None
        if vertex_allowance is not None:
            # seated body-region allowance: allowed depth of the nearest body vertex, per voxel (rigid A).
            import gpu_geom
            centres = origin + np.stack(np.meshgrid(*[np.arange(s) for s in occ.shape], indexing='ij'), -1).reshape(-1, 3) * pitch
            nn = gpu_geom.nearest(v, centres)[1] if gpu_geom.device() else __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(v).query(centres)[1]
            allow = vertex_allowance.detach().cpu().numpy()[nn].reshape(occ.shape)
            self.allow_grid = torch.as_tensor(allow.transpose(2, 1, 0).copy(), dtype=vertices.dtype, device=vertices.device)[None, None]

    def allowance(self, points):
        """Allowed depth (m) of the nearest body vertex (0 without a vertex allowance / outside the grid)."""
        if self.allow_grid is None:
            return points.new_zeros(points.shape[:-1])
        normalized = 2 * ((points - self.origin) / self.pitch) / (self.shape - 1) - 1
        values = F.grid_sample(self.allow_grid, normalized.reshape(1, 1, 1, -1, 3), mode='nearest',
                               padding_mode='zeros', align_corners=True)
        return values.reshape(points.shape[:-1])

    def depth(self, points):
        """points: (..., 3) in the frame of the mesh the grid was built from."""
        idx = (points - self.origin) / self.pitch
        normalized = 2 * idx / (self.shape - 1) - 1
        values = F.grid_sample(self.grid, normalized.reshape(1, 1, 1, -1, 3), mode='bilinear',
                               padding_mode='zeros', align_corners=True)
        return values.reshape(points.shape[:-1])


def scene_in_body_violation(scene_pts, verts, normals, allowed, tolerance=.005, topk=512, vertex_allowed=None):
    """Differentiable depth (m) of scene points inside the body beyond the allowance.

    Correspondences (nearest vertex, inside test) are refreshed without gradient; the distance to
    that vertex carries the gradient, as in the independent audit.
    vertex_allowed: [V] allowed depth per
    body vertex; a scene point gets max(its seat-target allowance, that of its nearest body vertex)."""
    from check_collision_floating import _sdf_to_body
    with torch.no_grad():
        sdf, nn = _sdf_to_body(scene_pts, verts.detach(), normals.detach())
        if vertex_allowed is not None:
            allowed = torch.maximum(allowed, vertex_allowed[nn])
        inside = (-sdf - allowed) > tolerance
        if not inside.any():
            return verts.new_zeros(0), 0.
        idx = torch.where(inside)[0]
        if len(idx) > topk:
            idx = idx[torch.topk(-sdf[idx], topk).indices]
        report = float((-sdf[inside] - allowed[inside]).max())
    offset = scene_pts[idx] - verts[nn[idx]]
    depth = torch.linalg.vector_norm(offset, dim=-1)  # inside points: depth below the skin
    return torch.relu(depth - allowed[idx]), report
