"""Differentiable SMPL-X patch positions, normals and anatomical directions.

No scan correspondences, collision estimates or contact predictions are created
here. Inferred geometry retains its provenance. Pose variables remain owned by
the caller. The same compiled constraints can be consumed by rigid A and local B.
"""
import hsi_paths
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import body_contact_surface
from contact_target_region import ContactTargetRegion
try: import contact_points  # skin contact points
except ImportError:  # a source snapshot copied without it: fall back to the live module (appended, never shadows the snapshot)
    import sys as _s; _s.path.append(hsi_paths.ALIGN3D); import contact_points

# Kinematic SMPL-X joint indices (not regressed joints from the posed mesh).
DIRECTIONS = {
    'left_palm': (20, 28, 'tangent'), 'right_palm': (21, 43, 'tangent'),
    'left_sole': (7, 10, 'tangent'), 'right_sole': (8, 11, 'tangent'),
    'left_knee_surface': (4, 7, 'full_3d'), 'right_knee_surface': (5, 8, 'full_3d'),
}
TYPE_WEIGHTS = {
    # Direction = normal weight: B itself optimizes hand/foot orientation; C no longer boosts directions afterwards (it twisted arms into
    # the torso). LEGACY_CONTACT_DIRECTION=1 restores the pre-weights, for comparisons only.
    'support': dict(position=.09, normal=.02, direction=.004 if os.environ.get('LEGACY_CONTACT_DIRECTION') else .02),
    'grasp': dict(position=.09, normal=.01, direction=.006 if os.environ.get('LEGACY_CONTACT_DIRECTION') else .01),
    'touch': dict(position=.09, normal=.002, direction=0.),
    'unknown': dict(position=.09, normal=0., direction=0.),
}
# Contact orientation is currently supported only for validated hand/foot patches.
# Knee and other curved body patches retain positional contact and diagnostics.
ORIENTATION_FEATURES = frozenset({'left_palm', 'right_palm', 'left_sole', 'right_sole'})
# Broad, fairly flat patches also get a NORMAL term (no direction), at half the type's normal weight and a wider tolerance. Knees stay
# diagnostic only (strongly curved).
FLAT_NORMAL_FEATURES = frozenset({'back', 'gluteal', 'left_calf', 'right_calf', 'left_thigh', 'right_thigh',
                                  'left_instep', 'right_instep'})
FLAT_NORMAL_WEIGHT_SCALE = .5
FLAT_NORMAL_TOLERANCE_DEG = 25.




def normalized(v):
    return F.normalize(v, dim=-1, eps=1e-8)


def direction_cost(actual, target, tolerance_degrees):
    """Signed cosine hinge: no |dot| ambiguity and finite gradients at zero angle."""
    cosine = (normalized(actual)*normalized(target)).sum(-1).clamp(-1, 1)
    threshold = math.cos(math.radians(tolerance_degrees))
    return torch.relu(threshold-cosine)/(1-threshold)


class RichContactLoss:
    def __init__(self, records, faces, vertex_count, device, contact_point='centroid'):
        # contact_point: 'surface' = the patch's skin anchor(s) (contact_points.py; palm/sole keep the centroid) instead of the patch-vertex
        # mean; 'centroid' = before.
        self.contact_point = contact_points.mode(contact_point)
        self.entries = []
        self.foot_preservation = []
        self.joint_position_features = set()
        faces = np.asarray(faces, dtype=np.int64)
        for record in records:
            feature = record['body_part']
            ids = np.asarray(record['body_patch']['vertices'], dtype=np.int64)
            target = np.asarray(record['target_position_world'], dtype=np.float32)
            if ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= vertex_count:
                raise ValueError('Invalid body patch: '+record['id'])
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError('Invalid target: '+record['id'])
            region = ContactTargetRegion(record, device)
            weights = dict(TYPE_WEIGHTS[record['contact_type']])
            settings = record.get('optimization', {})
            weights.update(settings.get('weights', {}))
            for value in weights.values():
                if not np.isfinite(value) or value < 0: raise ValueError('Invalid contact weight')
            requested_weights = dict(weights)
            orientation_allowed = feature in ORIENTATION_FEATURES
            flat_normal = feature in FLAT_NORMAL_FEATURES
            if not orientation_allowed:
                weights['direction'] = 0.
                weights['normal'] = weights['normal'] * FLAT_NORMAL_WEIGHT_SCALE if flat_normal else 0.
            tensor = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device)
            def vector(v):
                if v is None: return None
                v = np.asarray(v, dtype=float)
                if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-6:
                    raise ValueError('Invalid direction: '+record['id'])
                return normalized(tensor(v))
            scene_n = vector(record['surface_normal']['world'])
            desired_n = None if scene_n is None else -scene_n
            normal_source = 'opposing_scene_normal'
            if settings.get('normal_target_world') is not None:
                desired_n = vector(settings['normal_target_world'])
                normal_source = settings.get('normal_target_source', 'explicit_body_patch_target')
            tangent_n = -desired_n if settings.get('normal_target_world') is not None else scene_n
            # Video predictions are desired directions, not authored draft controls.
            orientation = record['body_orientation']
            direction_value = orientation.get('desired_direction_world')
            if direction_value is None:
                direction_value = orientation.get('authored_direction_world')
            target_d = vector(direction_value)
            definition = DIRECTIONS.get(feature)
            if definition is not None and 'direction_mode' in settings:
                if settings['direction_mode'] not in ('tangent','full_3d'):
                    raise ValueError('Unknown contact direction mode')
                definition = (*definition[:2],settings['direction_mode'])
            if target_d is not None and definition is None and orientation_allowed:
                raise ValueError('No joint direction definition for '+feature)
            # Inferred normals get a separately recorded reliability multiplier.
            reliability = settings.get('normal_reliability',
                1. if record['surface_normal'].get('independently_measured') else .5)
            direction_reliability = settings.get('direction_reliability', .5)
            for reliability_value in [reliability, direction_reliability]:
                if not 0 <= reliability_value <= 1: raise ValueError('Invalid reliability')
            counts = np.isin(faces, ids).sum(1)
            active = counts > 0
            if not active.any(): raise ValueError('Patch has no adjacent triangles')
            anchors = contact_points.record_anchors(record) if self.contact_point == 'surface' and not body_contact_surface.enabled(record) else []
            entry = dict(record=record, ids=torch.as_tensor(ids,device=device), anchors=anchors, plane_normal=scene_n,
                body_surface=body_contact_surface.enabled(record),
                plane_normal_source='contact surface normal' if scene_n is not None else None,
                faces=torch.as_tensor(faces[active],device=device), face_weights=tensor(counts[active]),
                target=tensor(target), region=region, normal=desired_n, scene_normal=scene_n, tangent_normal=tangent_n,
                normal_target_source=normal_source,
                direction=target_d, definition=definition, weights=weights,
                requested_weights=requested_weights, orientation_allowed=orientation_allowed,
                position_scale_m=settings.get('position_scale_m', .03),
                normal_tolerance_deg=settings.get('normal_tolerance_deg', FLAT_NORMAL_TOLERANCE_DEG if flat_normal and not orientation_allowed else 15.),
                direction_tolerance_deg=settings.get('direction_tolerance_deg', 20.),
                normal_reliability=reliability, direction_reliability=direction_reliability)
            if entry['position_scale_m']<=0: raise ValueError('Position scale must be positive')
            for key in ['normal_tolerance_deg','direction_tolerance_deg']:
                if not 0 < entry[key] < 90: raise ValueError('Angle tolerance must be in (0,90)')
            self.entries.append(entry)
        if not self.entries: raise ValueError('No rich contacts')

    @torch.no_grad()
    def preserve_uncertain_feet(self, vertices, joints, normal_weight=.05, direction_weight=.02, tolerance_deg=10.):
        """Keep unsupported foot orientation near this stage's input, not flat.

        This is an input-pose prior, not a newly predicted contact normal. Reliable
        contact orientation remains authoritative for its respective component.
        """
        if not 0<tolerance_deg<90 or not all(math.isfinite(w) and w>=0 for w in [normal_weight,direction_weight]):
            raise ValueError('Invalid foot preservation settings')
        self.foot_preservation=[]
        for e in self.entries:
            if e['record']['body_part'] not in ['left_sole','right_sole']:continue
            keep_n=not (e['normal'] is not None and e['weights']['normal'] and e['normal_reliability'])
            keep_d=not (e['direction'] is not None and (e['definition'][2]=='full_3d' or e['tangent_normal'] is not None) and e['weights']['direction'] and e['direction_reliability'])
            if not (keep_n or keep_d):continue
            _,n,_,_=self.state(e,vertices,joints);a,b,_=e['definition']
            self.foot_preservation.append(dict(entry=e,normal=n.detach().clone(),
                direction=normalized(joints[b]-joints[a]).detach().clone(),
                normal_weight=normal_weight if keep_n else 0.,direction_weight=direction_weight if keep_d else 0.,
                tolerance_deg=tolerance_deg))

    def foot_preservation_losses(self,vertices,joints):
        values={}
        for p in self.foot_preservation:
            e=p['entry'];_,normal,_,_=self.state(e,vertices,joints);a,b,_=e['definition']
            for key,actual,reference,w in [('foot_input_normal',normal,p['normal'],p['normal_weight']),
                ('foot_input_direction',joints[b]-joints[a],p['direction'],p['direction_weight'])]:
                if w:values.setdefault(key,[]).append(w*direction_cost(actual,reference,p['tolerance_deg']))
        return {k:torch.stack(v).mean() for k,v in values.items()}

    @staticmethod
    def state(e, vertices, joints):
        if e['body_surface']:
            hit=body_contact_surface.query(vertices,e['record'],region=e['region'])
            return hit['point'],hit['normal'],None,None
        center = contact_points.point(vertices, e['ids'], e['anchors']) if e['anchors'] else vertices[e['ids']].mean(0)
        tri = vertices[e['faces']]
        normal = normalized((torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1)*e['face_weights'][:,None]).sum(0))
        actual = desired = None
        if e['direction'] is not None and e['definition'] is not None:
            a,b,mode = e['definition']; actual=joints[b]-joints[a]; desired=e['direction']
            if mode == 'tangent':
                n=e['tangent_normal']
                if n is None: return center,normal,None,None
                actual=actual-(actual*n).sum()*n;desired=desired-(desired*n).sum()*n
            actual,desired=normalized(actual),normalized(desired)
        return center,normal,actual,desired

    def losses(self, vertices, joints, normal_scale=1., direction_scale=1.):
        values = dict(rich_position=[],rich_normal=[],rich_direction=[])
        for e in self.entries:
            center,normal,direction,desired=self.state(e,vertices,joints);w=e['weights']
            if e['record']['body_part'] not in self.joint_position_features:
                res = self.position_residual(e, vertices, center)
                values['rich_position'].append(w['position']*(res/e['position_scale_m']).square().sum())
            if e['normal'] is not None and normal_scale and w['normal'] and e['normal_reliability']:
                values['rich_normal'].append(normal_scale*w['normal']*e['normal_reliability']*direction_cost(normal,e['normal'],e['normal_tolerance_deg']))
            if direction is not None and direction_scale and w['direction'] and e['direction_reliability']:
                values['rich_direction'].append(direction_scale*w['direction']*e['direction_reliability']*direction_cost(direction,desired,e['direction_tolerance_deg']))
        # Divide by the same number of active contacts, so missing normals do not
        # silently increase the remaining contacts' influence.
        result={k:torch.stack(v).sum()/len(self.entries) for k,v in values.items() if v}
        result.update(self.foot_preservation_losses(vertices,joints))
        return result

    @staticmethod
    def position_residual(e, vertices, center):
        """Back/gluteal: closest anatomical triangle point; other features retain their point policy."""
        if e['body_surface']: return e['region'].residual(center)
        if len(e['anchors']) > 1:
            return contact_points.residual(contact_points.points(vertices, e['ids'], e['anchors']), e['region'], e['plane_normal'])
        return e['region'].residual(center)

    @torch.no_grad()
    def metrics(self, vertices, joints):
        rows=[]
        def angle(a,b):
            if a is None or b is None: return None
            return float(torch.rad2deg(torch.acos((normalized(a)*normalized(b)).sum().clamp(-1,1))))
        def array(x): return None if x is None else x.detach().cpu().tolist()
        for e in self.entries:
            center,n,d,desired=self.state(e,vertices,joints);r=e['record']
            rows.append(dict(id=r['id'],feature=r['body_part'],contact_type=r['contact_type'],
                center_world=array(center),target_world=array(e['target']),
                actual_normal_world=array(n),desired_normal_world=array(e['normal']),
                actual_direction_world=array(d),desired_direction_world=array(desired),
                **e['region'].metrics(center),normal_error_deg=angle(n,e['normal']),
                position_constraint='body_surface_to_target' if e['body_surface'] else 'joint_center_and_skin_plane' if r['body_part'] in self.joint_position_features else ('skin_surface_point' if e['anchors'] else 'skin_patch_centroid'),
                contact_point=self.contact_point, contact_points_world=array(center[None]) if e['body_surface'] else array(contact_points.points(vertices, e['ids'], e['anchors'])) if e['anchors'] else None,
                surface_position_error_m=float(self.position_residual(e, vertices, center).norm()) if e['body_surface'] or e['anchors'] else None,
                plane_normal_world=array(e['plane_normal']) if len(e['anchors']) > 1 and not e['body_surface'] else None, plane_normal_source=e['plane_normal_source'] if len(e['anchors']) > 1 and not e['body_surface'] else None,
                direction_error_deg=angle(d,desired),weights=e['weights'],
                requested_weights=e['requested_weights'],
                orientation_policy='hands_feet_full_flat_patches_normal',
                orientation_disabled_reason=None if e['orientation_allowed'] else ('Flat body patch: normal only (no direction), half weight' if e['record']['body_part'] in FLAT_NORMAL_FEATURES else 'Curved/other body patch: orientation is diagnostic only'),
                normal_constraint_enabled=bool(e['weights']['normal'] and e['normal_reliability'] and e['normal'] is not None),
                direction_constraint_enabled=bool(e['weights']['direction'] and e['direction_reliability'] and d is not None),
                normal_reliability=e['normal_reliability'],direction_reliability=e['direction_reliability'],
                position_scale_m=e['position_scale_m'],normal_tolerance_deg=e['normal_tolerance_deg'],
                direction_tolerance_deg=e['direction_tolerance_deg'],
                direction_mode=e['definition'][2] if e['definition'] else None,
                normal_target_source=e['normal_target_source'],
                unprojected_direction_world=array(joints[e['definition'][1]]-joints[e['definition'][0]]) if e['definition'] else None,
                unprojected_direction_error_deg=angle(joints[e['definition'][1]]-joints[e['definition'][0]],e['direction']) if e['definition'] else None,
                finger_articulation_optimized=False,physical_grasp_verified=False,
                surface_normal_status=r['surface_normal']['status']))
            if e['body_surface']:
                hit=body_contact_surface.query(vertices,r,region=e['region'])
                rows[-1].update(body_surface_version=body_contact_surface.VERSION,
                    closest_body_face=hit['face'].tolist(),body_surface_triangle_count=len(body_contact_surface.faces_for(r,len(vertices))),
                    target_region_method=hit['target_region_method'],normal_source='selected_body_surface_triangle')
            p=next((p for p in self.foot_preservation if p['entry'] is e),None)
            if p:
                a,b,_=e['definition']
                rows[-1]['input_foot_preservation']=dict(reference='Stage input; not a video-derived target',
                    normal_world=array(p['normal']),direction_world=array(p['direction']),
                    normal_change_deg=angle(n,p['normal']),direction_change_deg=angle(joints[b]-joints[a],p['direction']),
                    normal_weight=p['normal_weight'],direction_weight=p['direction_weight'],tolerance_deg=p['tolerance_deg'])
        return rows
