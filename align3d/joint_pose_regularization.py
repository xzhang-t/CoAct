"""Per-joint soft pose preservation; independent of body-model assets."""
import math

import torch


def resolve_joint_weights(specs, joint_names, groups):
    """Resolve ordered JOINT=WEIGHT / @GROUP=WEIGHT overrides (default 1).

    Weights multiply the pose penalty, not the target loss or learning rate.
    Zero removes preservation for a joint; it does not freeze the joint.
    """
    weights = dict.fromkeys(joint_names, 1.0)
    for spec in specs:
        token, sep, raw = spec.partition("=")
        token = token.strip()
        if not sep:
            raise ValueError(f"joint weight must be JOINT=WEIGHT or @GROUP=WEIGHT: {spec}")
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"invalid joint weight: {spec}") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"joint weight must be finite and nonnegative: {spec}")
        names = groups.get(token[1:]) if token.startswith("@") else [token]
        if not names or any(n not in weights for n in names):
            raise ValueError(f"unknown body joint/group: {token}; root and fingers are separate parameters")
        for name in names:
            weights[name] = value
    return [weights[name] for name in joint_names]


def weighted_pose_loss(pose, reference, weights, metric="axis_angle"):
    """Mean weighted squared rotation error / 3 (radians squared).

    The /3 preserves the old mean-over-axis-angle-components scale near the
    reference. With unit weights, axis_angle exactly matches the old loss.
    We divide by the joint count, NOT sum(weights), so increasing one weight
    does not weaken the penalties on the other joints.
    """
    p = pose.reshape(-1, weights.numel(), 3)
    r = reference.reshape_as(p)
    if metric == "axis_angle":
        error2 = (p - r).square().sum(dim=-1)
    elif metric == "geodesic":
        def quaternion(aa):
            angle = torch.linalg.vector_norm(aa, dim=-1, keepdim=True)
            # sinc avoids division by zero and has finite derivatives at zero.
            return torch.cat((torch.cos(angle / 2),
                              0.5 * torch.sinc(angle / (2 * math.pi)) * aa), dim=-1)
        q, qr = quaternion(p), quaternion(r)
        # Vector and scalar of inverse(qr) * q; atan2 is stable at identity.
        v = qr[..., :1] * q[..., 1:] - q[..., :1] * qr[..., 1:]
        v = v - torch.cross(qr[..., 1:], q[..., 1:], dim=-1)
        w = (q * qr).sum(dim=-1)
        angle = 2 * torch.atan2(torch.linalg.vector_norm(v, dim=-1), w.abs())
        error2 = angle.square()
    else:
        raise ValueError(f"unknown pose regularization metric: {metric}")
    return (error2 * weights).mean() / 3


def geodesic_angles(pose, reference, n_joints):
    """Per-joint rotation angle (rad) of inverse(reference) * pose; no 2*pi wrap."""
    p = pose.reshape(-1, n_joints, 3); r = reference.reshape_as(p)
    def quaternion(aa):
        angle = torch.linalg.vector_norm(aa, dim=-1, keepdim=True)
        return torch.cat((torch.cos(angle / 2), 0.5 * torch.sinc(angle / (2 * math.pi)) * aa), dim=-1)
    q, qr = quaternion(p), quaternion(r)
    v = qr[..., :1] * q[..., 1:] - q[..., :1] * qr[..., 1:] - torch.cross(qr[..., 1:], q[..., 1:], dim=-1)
    w = (q * qr).sum(dim=-1)
    return 2 * torch.atan2(torch.linalg.vector_norm(v, dim=-1) + 1e-12, w.abs())


def pose_budget_loss(pose, reference, free_rad, cap_rad, cap_scale=10.):
    """Hinge on the per-joint change from the reference: free inside free_rad, quadratic beyond,
    cap_scale x steeper beyond cap_rad."""
    a = geodesic_angles(pose, reference, free_rad.numel())
    return (torch.relu(a - free_rad).square() + cap_scale * torch.relu(a - cap_rad).square()).sum(dim=-1).mean(), a
