"""One world-fixed point/disk position constraint shared by rigid A and B/C.

Projection onto a finite disk keeps the normal residual fully active and only
removes tangential error inside the declared radius. No trainable target or
3D spherical tolerance is introduced.
"""
import math
import torch


class ContactTargetRegion:
    def __init__(self, record, device):
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.center = tensor(record['target_position_world'])
        if self.center.shape != (3,) or not torch.isfinite(self.center).all():
            raise ValueError('Invalid target center')
        self.record = record.get('allowed_surface_region')
        self.radius = 0.
        self.normal = None
        if self.record is None:
            return
        r = self.record
        if r.get('kind') != 'tangent_disk_v1':
            raise ValueError('Unsupported allowed surface region: '+str(r.get('kind')))
        center = tensor(r['center_world'])
        normal = tensor(r['normal_world'])
        radius = r['radius_m']
        if center.shape != (3,) or not torch.isfinite(center).all() or not torch.allclose(center, self.center, atol=1e-6, rtol=0):
            raise ValueError('Region must preserve the original target center')
        if normal.shape != (3,) or not torch.isfinite(normal).all() or normal.norm() < 1e-6:
            raise ValueError('Invalid region normal')
        if not math.isfinite(radius) or not 0 < radius <= .25:
            raise ValueError('Invalid region radius')
        if r.get('normal_position_tolerance_m', 0.) != 0:
            raise ValueError('Tangent regions do not relax normal position')
        scene_n = record.get('surface_normal', {}).get('world')
        if scene_n is None:
            raise ValueError('Region requires the contact surface normal')
        scene_n = tensor(scene_n)
        if scene_n.shape != (3,) or not torch.isfinite(scene_n).all() or scene_n.norm() < 1e-6:
            raise ValueError('Invalid contact surface normal')
        self.normal = normal / normal.norm()
        if torch.abs((self.normal * (scene_n / scene_n.norm())).sum()) < .9999:
            raise ValueError('Region plane differs from the supplied contact normal')
        self.radius = float(radius)

    def closest(self, points):
        if self.normal is None:
            return self.center.expand_as(points)
        delta = points - self.center
        tangent = delta - (delta*self.normal).sum(-1, keepdim=True)*self.normal
        factor = (self.radius / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
        return self.center + tangent*factor

    def residual(self, points):
        return points - self.closest(points)

    def distance(self, points):
        return self.residual(points).norm(dim=-1)

    def metrics(self, point):
        delta = point - self.center
        normal_error = None if self.normal is None else float((delta*self.normal).sum())
        tangent = None if self.normal is None else delta - (delta*self.normal).sum()*self.normal
        return dict(position_error_m=float(self.distance(point)),
                    target_point_error_m=float(delta.norm()),
                    effective_target_world=self.closest(point).detach().cpu().tolist(),
                    allowed_surface_region=self.record,
                    region_signed_normal_distance_m=normal_error,
                    region_tangent_displacement_m=None if tangent is None else float(tangent.norm()))
