"""Collision-first, bounded SE(3) placement using a static scene SDF.

This is Stage A only: all body points share one rigid transform about the pelvis.
Contact position/normal/direction are NOT competing differentiable objectives.
Contacts supply necessary reachability bounds and, once severe collision is gone, the ranking
before shallow overlap.
The finite search can cross local gradient barriers; it is not a global solver.
"""
import hsi_paths
import itertools
import math
import time

import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
from contact_target_region import ContactTargetRegion
import body_contact_surface
try: import contact_points  # skin contact points
except ImportError:  # a source snapshot copied without it: fall back to the live module (appended, never shadows the snapshot)
    import sys as _s; _s.path.append(hsi_paths.ALIGN3D); import contact_points


def transform(points, pivot, parameters):
    """parameters: B x (world translation, world axis-angle)."""
    rotation = axis_angle_to_matrix(parameters[:, 3:])
    return torch.einsum('bij,nj->bni', rotation, points - pivot) + pivot + parameters[:, None, :3]


def contact_geometry(contacts, vertices, joints, slack):
    """Conservative upper reach bounds, not an IK/contact feasibility proof."""
    centres, targets, anchors, lengths, known = [], [], [], [], []
    for contact in contacts:
        centre = contact_points.record_point(vertices, contact)  # skin point when the record carries contact_point 'surface'
        part = contact['body_part']; side = 0 if part.startswith('left_') else 1
        if part.endswith('palm') or part.endswith('index_tip'):
            chain = [16 + side, 18 + side, 20 + side]
        elif part.endswith('sole'):
            chain = [1 + side, 4 + side, 7 + side, 10 + side]
        elif part.endswith('knee_surface'):
            chain = [1 + side, 4 + side]
        else:
            chain = None
        centres.append(centre)
        targets.append(vertices.new_tensor(contact['target_position_world']))
        if chain:
            anchors.append(joints[chain[0]])
            lengths.append(sum((joints[b] - joints[a]).norm() for a, b in zip(chain, chain[1:]))
                           + (centre - joints[chain[-1]]).norm() + slack)
        else:
            anchors.append(centre); lengths.append(vertices.new_tensor(float('inf')))
        known.append(bool(chain))
    if not centres:
        empty = vertices.new_empty((0, 3))
        return empty, empty, empty, vertices.new_empty(0), known
    return torch.stack(centres), torch.stack(targets), torch.stack(anchors), torch.stack(lengths), known


class RigidSceneSearch:
    def __init__(self, field, points, vertices, joints, contacts, max_shift=.35,
                 max_angle_deg=30., max_contact_drift=.45, reach_slack=.05,
                 severe_depth=.03, topk=32, translation_only=False, body_grid=None, scene_points=None,
                 scene_allowed=None, point_allowance=None, contact_weight=0.):
        self.field = field; self.points = points.detach(); self.vertices = vertices.detach()
        # contact_weight w > 0 ranks proposals by severe_max + w * contact_rms (metres; w = .1: 1 cm of severe collision = 10 cm of contact
        # error), the old 5-tuple breaks ties, and the local polish adds w * contact_rms^2 to its collision loss. w = 0: unchanged.
        self.contact_weight = float(contact_weight)
        self.pivot = joints[0].detach(); self.max_shift = max_shift
        self.translation_only = translation_only
        self.max_angle = 0. if translation_only else math.radians(max_angle_deg)
        self.max_contact_drift = max_contact_drift
        self.severe_depth = severe_depth; self.topk = min(topk, len(points)); self.records = []
        self.centres, self.targets, self.anchors, self.lengths, self.known = contact_geometry(
            contacts, vertices.detach(), joints.detach(), reach_slack)
        self.regions = [ContactTargetRegion(c, vertices.device) for c in contacts]
        self.surface_contacts={i:c for i,c in enumerate(contacts) if body_contact_surface.enabled(c)}
        self.directions = vertices.new_tensor([p for p in itertools.product([-1., 0., 1.], repeat=3) if any(p)])
        self.directions /= self.directions.norm(dim=1, keepdim=True)
        # Scene points inside the body: the scene SDF cannot see a thin part passing through the body, so each proposal also maps the scene
        # points into the (rigid) body frame.
        self.body_grid = body_grid; self.scene_points = scene_points
        self.scene_allowed = scene_allowed if scene_allowed is not None or scene_points is None else scene_points.new_zeros(len(scene_points))
        # Seated body-region allowance: [len(points)] allowed depth per body point; the field value becomes raw + max(seat-target allowance,
        # this). None = previous behaviour.
        self.point_allowance = None if point_allowance is None else point_allowance.detach()

    def values(self, moved):
        if self.point_allowance is None: return self.field.query(moved)
        return self.field.query(moved, raw=True) + torch.maximum(self.field.allowance_at(moved), self.point_allowance)

    def scene_in_body(self, batch):
        rotation = axis_angle_to_matrix(batch[:, 3:])
        local = torch.einsum('bji,bnj->bni', rotation, self.scene_points[None] - self.pivot - batch[:, None, :3]) + self.pivot
        if self.body_grid.allow_grid is None: return torch.relu(self.body_grid.depth(local) - self.scene_allowed)
        return torch.relu(self.body_grid.depth(local) - torch.maximum(self.scene_allowed, self.body_grid.allowance(local)))

    def feasible(self, parameters, moved):
        valid = (parameters[:, :3].norm(dim=1) <= self.max_shift + 1e-6)
        valid &= parameters[:, 3:].norm(dim=1) <= self.max_angle + 1e-6
        lower = self.field.origin + self.field.pitch * .001
        upper = self.field.origin + self.field.extent - self.field.pitch * .001
        grid_ok = ((moved.amin(1) >= lower) & (moved.amax(1) <= upper)).all(1)
        valid &= grid_ok
        error = parameters.new_zeros(len(parameters)); reach_ok = torch.ones_like(valid)
        if len(self.targets):
            moved_centres = transform(self.centres, self.pivot, parameters)
            moved_anchors = transform(self.anchors, self.pivot, parameters)
            distances = self.contact_distances(parameters,moved_centres)
            error = distances.square().mean(1).sqrt()
            reach_distances = torch.stack([r.distance(moved_anchors[:, i]) for i, r in enumerate(self.regions)], -1)
            reach_ok = (reach_distances <= self.lengths).all(1)
            valid &= reach_ok & (distances.max(1).values <= self.max_contact_drift)
        return valid, error, grid_ok, reach_ok

    def contact_distances(self,parameters,moved_centres=None):
        centres=transform(self.centres,self.pivot,parameters) if moved_centres is None else moved_centres
        moved_vertices=transform(self.vertices,self.pivot,parameters) if self.surface_contacts else None
        return torch.stack([body_contact_surface.query(moved_vertices,self.surface_contacts[i],region=r)['distance']
                            if i in self.surface_contacts else r.distance(centres[:,i]) for i,r in enumerate(self.regions)],-1)

    @torch.no_grad()
    def evaluate(self, parameters, phase):
        result = []
        for batch in parameters.split(24):
            moved = transform(self.points, self.pivot, batch)
            valid, contacts, grid_ok, reach_ok = self.feasible(batch, moved)
            metrics = batch.new_full((len(batch), 5), float('inf'))
            if valid.any():
                depth = torch.relu(-self.values(moved[valid]))
                # Quantize to 0.1 mm so float noise at the threshold cannot outrank contact.
                severe = torch.relu(depth - self.severe_depth - 1e-4)
                deep_energy = severe.square().topk(self.topk, dim=1).values.mean(1) + severe.square().mean(1)
                shallow = depth.square().topk(self.topk, dim=1).values.mean(1) + depth.square().mean(1)
                # A only has to remove SEVERE collision: rank by depth beyond the severe threshold, then contact, and only then shallow
                # overlap (B handles that). Previously the raw max depth outranked contact, so 1 cm overlap could buy a 17 cm move off a
                # saddle.
                severe_max = severe.max(1).values
                if self.body_grid is not None:
                    inside = self.scene_in_body(batch[valid])
                    body_severe = torch.relu(inside - self.severe_depth - 1e-4)
                    k = min(self.topk, inside.shape[1])
                    deep_energy = deep_energy + body_severe.square().topk(k, dim=1).values.mean(1) + body_severe.square().mean(1)
                    severe_max = torch.maximum(severe_max, body_severe.max(1).values)
                    shallow = shallow + inside.square().topk(k, dim=1).values.mean(1)
                metrics[valid] = torch.stack([deep_energy, severe_max, contacts[valid],
                                              shallow, batch[valid, :3].norm(dim=1)], 1)
            for x, values, ok, grid, reach in zip(batch.cpu().tolist(), metrics.cpu().tolist(),
                                                valid.cpu().tolist(), grid_ok.cpu().tolist(), reach_ok.cpu().tolist()):
                row = dict(id=len(self.records), phase=phase, parameters=x, feasible=ok,
                           grid_ok=grid, reach_upper_bounds_ok=reach,
                           score=values if ok else None)
                self.records.append(row)
                if ok: result.append(row)
        return sorted(result, key=self.key)

    def key(self, row):
        sc = tuple(row['score'])
        return (sc[1] + self.contact_weight * sc[2],) + sc if self.contact_weight > 0 else sc

    def diverse(self, rows, count):
        retained = []
        for row in sorted(rows, key=self.key):
            x = self.points.new_tensor(row['parameters'])
            if all((x[:3] - self.points.new_tensor(old['parameters'][:3])).norm() > .025 or
                   (x[3:] - self.points.new_tensor(old['parameters'][3:])).norm() > math.radians(8)
                   for old in retained):
                retained.append(row)
            if len(retained) >= count: break
        return retained

    def run(self, iterations=400, lr=.005, collision_weight=200., deep_weight=200.):
        start = time.monotonic(); zero = self.points.new_zeros((1, 6))
        initial = self.evaluate(zero, 'input')
        # per-contact input geometry in every report
        contact_input = dict(dist_m=[round(float(r.distance(self.centres[i:i + 1])[0]), 4) for i, r in enumerate(self.regions)] if len(self.targets) else [],
                             centres=[[round(float(x), 3) for x in c] for c in self.centres.tolist()], targets=[[round(float(x), 3) for x in t] for t in self.targets.tolist()], max_contact_drift_m=self.max_contact_drift)
        rotations = [zero[0, 3:]]
        for axis in ([] if self.translation_only else range(3)):
            for angle in [-self.max_angle, -self.max_angle / 2, self.max_angle / 2, self.max_angle]:
                r = zero[0, 3:].clone(); r[axis] = angle; rotations.append(r)
        shifts = [zero[0, :3]]
        for distance in torch.linspace(self.max_shift / 7, self.max_shift, 7, device=zero.device):
            shifts.extend(self.directions * distance)
        coarse = torch.stack([torch.cat([s, r]) for r in rotations for s in shifts])
        rows = initial + self.evaluate(coarse, 'coarse')
        if not rows:   # keep the input pose, B/C handle it, and say why
            rec = self.records; d0 = self.feasible(zero, transform(self.points, self.pivot, zero))
            why = dict(evaluated=len(rec), grid_fail=sum(not r['grid_ok'] for r in rec), reach_fail=sum(not r['reach_upper_bounds_ok'] for r in rec),
                       input_grid_ok=rec[0]['grid_ok'], input_reach_ok=rec[0]['reach_upper_bounds_ok'], max_contact_drift_m=self.max_contact_drift,
                       input_contact_rms_m=float(d0[1][0]),
                       input_contact_dist_m=[round(float(r.distance(self.centres[i:i + 1])[0]), 4) for i, r in enumerate(self.regions)] if len(self.targets) else [],
                       input_contact_centres=[[round(float(x), 3) for x in c] for c in self.centres.tolist()], input_contact_targets=[[round(float(x), 3) for x in t] for t in self.targets.tolist()], note='all proposals rejected by grid, reach or max_contact_drift (a contact centre too far from its target: draft issue, B pulls it)')
            print('[rigid-search] NO FEASIBLE PROPOSAL, input pose kept', why, flush=True)
            sel = dict(rec[0], phase='input_kept_no_feasible', score=None)
            return zero[0].clone(), dict(version='scene_sdf_rigid_escape_v1', status='no_feasible_proposal_input_kept', why=why, seconds=time.monotonic() - start,
                                         limits=dict(max_root_shift_m=self.max_shift, max_rotation_deg=math.degrees(self.max_angle), max_contact_drift_m=self.max_contact_drift),
                                         contact_regions=[r.record for r in self.regions], contact_input=contact_input, initial=None, search_best=None, selected=sel, records=rec)
        print('[rigid-search] coarse', len(coarse), 'best', min(rows,key=self.key)['score'], flush=True)
        for level, step in enumerate([.025, .01]):
            seeds = self.diverse(rows, 6); proposals = []
            delta_rotations = [zero[0, 3:]]
            for axis in ([] if self.translation_only else range(3)):
                for sign in [-1, 1]:
                    d = zero[0, 3:].clone(); d[axis] = math.radians(5 if level == 0 else 2) * sign
                    delta_rotations.append(d)
            for seed in seeds:
                x = zero.new_tensor(seed['parameters'])
                for ds in torch.cat([zero[:, :3], self.directions * step]):
                    for dr in delta_rotations:
                        proposals.append(torch.cat([x[:3] + ds, x[3:] + dr]))
            rows += self.evaluate(torch.stack(proposals), f'fine_{level}')
            print('[rigid-search] fine', level, 'best', min(rows, key=self.key)['score'], flush=True)
        search_best = min(rows, key=self.key)
        seeds = self.diverse(rows, 4)
        seed_parameters = zero.new_tensor([r['parameters'] for r in seeds])
        x = (seed_parameters[:, :3].clone() if self.translation_only else seed_parameters).requires_grad_(True)
        def parameters():
            # Translation-only mode has exactly three variables; rotation is
            # neither optimized nor projected back after an update.
            return torch.cat([x, torch.zeros_like(x)], 1) if self.translation_only else x
        optimizer = torch.optim.Adam([x], lr=lr)
        steps = math.ceil(iterations / len(seeds)) if iterations else 0
        for it in range(steps):
            optimizer.zero_grad()
            moved = transform(self.points, self.pivot, parameters())
            # Accepted states are always inside the grid and necessary reach bounds.
            values = self.values(moved)
            violation = torch.relu(.005 - values).square()
            loss = collision_weight * violation.mean(1) + deep_weight * violation.topk(self.topk, dim=1).values.mean(1)
            if self.contact_weight > 0 and len(self.targets):
                mc = transform(self.centres, self.pivot, parameters())
                loss = loss + collision_weight * self.contact_weight * self.contact_distances(parameters(),mc).square().mean(1)
            loss.sum().backward(); old = x.detach().clone(); optimizer.step()
            with torch.no_grad():
                x[:, :3] *= (self.max_shift / x[:, :3].norm(dim=1).clamp_min(1e-12)).clamp_max(1)[:, None]
                if not self.translation_only:
                    x[:, 3:] *= (self.max_angle / x[:, 3:].norm(dim=1).clamp_min(1e-12)).clamp_max(1)[:, None]
                valid, _, _, _ = self.feasible(parameters(), transform(self.points, self.pivot, parameters()))
                x[~valid] = old[~valid]
                if (~valid).any():
                    for name in ['exp_avg', 'exp_avg_sq']:
                        optimizer.state[x][name][~valid] = 0
            rows += self.evaluate(parameters().detach(), f'local_{it}')
            if it % 25 == 0: print('[rigid-search] local', it, 'best', min(rows, key=self.key)['score'], flush=True)
        best = min(rows, key=self.key)
        report = dict(version='scene_sdf_rigid_escape_v1', seconds=time.monotonic() - start,
            translation_only=self.translation_only, local_variable_count_per_seed=x.shape[1],
            ranking=(['severe_max_m_plus_contact_weight_x_contact_rms_m'] if self.contact_weight > 0 else []) + ['deep_excess_topk_plus_mean_squared_m2', 'max_depth_beyond_severe_m', 'contact_rms_m',
                     'topk_plus_mean_depth_squared_m2', 'root_displacement_m_tiebreak_only'], contact_weight=self.contact_weight,
            local_objective='Scene SDF collision' + (f' + {self.contact_weight} x contact rms^2' if self.contact_weight > 0 else ' only; no contact/normal/direction/orientation-preservation losses') + '.',
            scene_in_body_ranking=self.body_grid is not None,
            limits=dict(max_root_shift_m=self.max_shift, max_rotation_deg=math.degrees(self.max_angle),
                        max_contact_drift_m=self.max_contact_drift, severe_depth_m=self.severe_depth),
            reach_bounds='Necessary chain-length upper bounds only; not IK feasibility or a physical support guarantee.',
            contact_reach_supported=self.known,
            contact_regions=[r.record for r in self.regions],
            contact_distance_definition='Distance to the supplied point or finite surface region; original point retained in contact JSON',
            initial=initial[0] if initial else None, contact_input=contact_input,
            search_best=search_best, selected=best, local_seeds=seeds,
            evaluated_candidates=len(self.records), feasible_candidates=sum(r['feasible'] for r in self.records),
            local_steps_per_seed=steps, records=self.records,
            limitations='Bounded discrete search with local polish, not global optimality. Scan-volume uncertainty remains. No self-collision correction in rigid A.')
        return zero.new_tensor(best['parameters']), report


def compose_root(global_orient, transl, camera_rotation, parameters):
    """SMPL-X rotates about its shaped pelvis; root displacement stays exact."""
    if torch.equal(parameters[3:], torch.zeros_like(parameters[3:])):
        return global_orient.clone(), transl + (camera_rotation.T @ parameters[:3])[None]
    delta = axis_angle_to_matrix(parameters[3:])
    updated = camera_rotation.T @ delta @ camera_rotation @ axis_angle_to_matrix(global_orient[0])
    return matrix_to_axis_angle(updated)[None], transl + (camera_rotation.T @ parameters[:3])[None]
