"""Coverage-consistent collision residuals for fixed nearest-vertex pairs.

The inside test matches check_collision_floating._sdf_to_body: nearest body
vertex normal gives the sign and Euclidean distance gives the magnitude.
This remains a vertex-based approximation, not an exact mesh SDF. Nearest
indices and sign are piecewise constant; correspondence refresh is owned by
the optimizer. Taking a minimum keeps the original scene-plane constraint
and covers penetrations that its normal/projection misses, without summing
two penalties on the same point.
"""
import torch


def signed_body_distance(points, nearest_vertices, nearest_normals):
    offset = points - nearest_vertices
    sign = torch.sign((offset.detach() * nearest_normals.detach()).sum(-1))
    return sign * torch.linalg.vector_norm(offset, dim=-1)


def combined_clearance(plane, body_signed, mode):
    if mode == 'legacy':
        return plane
    if mode == 'scene_body':
        return torch.minimum(plane, body_signed)
    raise ValueError('Unknown penetration model: '+str(mode))


@torch.no_grad()
def coverage_report(body_signed, plane, margin, tolerance=.005, deep_threshold=.02):
    inside = body_signed < -tolerance
    deep = body_signed < -deep_threshold
    legacy = torch.relu(margin-plane)
    covered = torch.relu(margin-combined_clearance(plane,body_signed,'scene_body'))
    return dict(points=int(body_signed.numel()),inside_points=int(inside.sum()),
        deep_points=int(deep.sum()),
        legacy_unpenalized_inside=int((inside & (legacy<=0)).sum()),
        legacy_unpenalized_deep=int((deep & (legacy<=0)).sum()),
        covered_unpenalized_inside=int((inside & (covered<=0)).sum()),
        covered_unpenalized_deep=int((deep & (covered<=0)).sum()))
