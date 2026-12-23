"""Opt-in knee-centre contacts and configurable SMPL-X local-joint guards.

Heuristic prior, not VPoser or clinical ROM limits. SMPL-X local +X is the
flexion hinge. Continuous angles around the input detect flexion beyond 180°.
"""
import hsi_paths
import math
import torch
from rich_contact_loss import normalized, direction_cost
try: import contact_points  # skin contact points
except ImportError:  # a source snapshot copied without it: fall back to the live module (appended, never shadows the snapshot)
    import sys as _s; _s.path.append(hsi_paths.ALIGN3D); import contact_points

def _skin(vertices, e):
    """Knee contact skin point: patch-vertex mean, or the skin anchor."""
    return contact_points.point(vertices, e['ids'], e['anchors']) if e.get('anchors') else vertices[e['ids']].mean(0)

DEFAULTS = dict(flex_min_deg=-5., flex_max_deg=165., swing_max_deg=30.,
    flex_change_tolerance_deg=15., shin_tolerance_deg=15., angular_scale_deg=15.,
    w_limits=.5, w_flex_preserve=.05, w_shin=.05, w_skin=.01,
    skin_scale_m=.02, skin_penetration_tolerance_m=.005)
JOINTS = {'left_knee_surface': (4,7), 'right_knee_surface': (5,8)}

def knee_angles(aa, reference=None):
    angle=aa.norm(dim=-1,keepdim=True)
    q=torch.cat([torch.cos(angle/2),.5*torch.sinc(angle/(2*math.pi))*aa],-1)
    t=normalized(torch.stack([q[...,0],q[...,1]],-1))
    flex=2*torch.atan2(t[...,1],t[...,0])
    if reference is not None:
        flex=flex+2*math.pi*torch.round((reference-flex)/(2*math.pi)).detach()
    scalar=q[...,0]*t[...,0]+q[...,1]*t[...,1]
    v=torch.stack([q[...,1]*t[...,0]-q[...,0]*t[...,1],
        q[...,2]*t[...,0]-q[...,3]*t[...,1],q[...,3]*t[...,0]+q[...,2]*t[...,1]],-1)
    swing=2*torch.atan2(v.norm(dim=-1),scalar.abs())
    return flex,swing

class KneePoseGuard:
    def __init__(self, entries, vertices, joints, body_pose, settings=None):
        self.settings=dict(DEFAULTS)
        if settings:self.settings.update(settings)
        s=self.settings
        if set(s)!=set(DEFAULTS) or not all(math.isfinite(v) for v in s.values()):raise ValueError('Invalid guard settings')
        for k,v in s.items():
            if k!='flex_min_deg' and v<0:raise ValueError('Negative setting: '+k)
        if not -180 < s['flex_min_deg'] < s['flex_max_deg'] < 180:raise ValueError('Invalid flexion interval')
        for k in ['angular_scale_deg','skin_scale_m','shin_tolerance_deg']:
            if s[k]<=0:raise ValueError('Positive scale required: '+k)
        if s['shin_tolerance_deg']>=90:raise ValueError('Shin tolerance must be <90 degrees')
        self.entries=[]
        for e in entries:
            feature=e['record']['body_part']
            if feature not in JOINTS:continue
            k,a=JOINTS[feature];center=_skin(vertices,e)
            offset=(joints[k]-center).detach()
            ref_flex,_=knee_angles(body_pose.reshape(-1,3)[k-1].detach())
            self.entries.append(dict(contact=e,knee=k,ankle=a,target=(e['target']+offset).detach(),
                offset=offset,ref_flex=ref_flex,ref_shin=normalized(joints[a]-joints[k]).detach()))

    def losses(self, vertices, joints, body_pose):
        values={};s=self.settings;scale=math.radians(s['angular_scale_deg'])
        def add(key,value):values.setdefault(key,[]).append(value)
        for e in self.entries:
            c=e['contact'];k=e['knee'];a=e['ankle']
            # Translate the surface region by the SAME measured skin-to-joint
            # offset used for the legacy point target. Do not lock its centre.
            residual=c['region'].residual(joints[k]-e['offset'])
            add('knee_joint_position',c['weights']['position']*(residual/c['position_scale_m']).square().sum())
            # Existing inferred support plane controls skin distance, not skin orientation.
            if c['scene_normal'] is not None:
                sd=((vertices[c['ids']]-c['target'])*c['scene_normal']).sum(-1)
                # contact_point 'surface': the skin anchor (not the patch-vertex mean, ~1.8 cm inside the knee) sits on the plane
                sm=((_skin(vertices,c)-c['target'])*c['scene_normal']).sum() if c.get('anchors') else sd.mean()
                add('knee_skin_plane',s['w_skin']*((sm/s['skin_scale_m']).square()+
                    (torch.relu(-sd-s['skin_penetration_tolerance_m'])/s['skin_scale_m']).square().mean()))
            flex,swing=knee_angles(body_pose.reshape(-1,3)[k-1],e['ref_flex'])
            violation=torch.relu(math.radians(s['flex_min_deg'])-flex).square()+torch.relu(flex-math.radians(s['flex_max_deg'])).square()+torch.relu(swing-math.radians(s['swing_max_deg'])).square()
            add('knee_limits',s['w_limits']*violation/scale**2)
            add('knee_flex_preserve',s['w_flex_preserve']*(torch.relu((flex-e['ref_flex']).abs()-math.radians(s['flex_change_tolerance_deg']))/scale).square())
            add('shin_preserve',s['w_shin']*direction_cost(joints[a]-joints[k],e['ref_shin'],s['shin_tolerance_deg']))
        return {k:torch.stack(v).mean() for k,v in values.items()}

    @torch.no_grad()
    def metrics(self, vertices, joints, body_pose):
        rows=[];arr=lambda x:x.detach().cpu().tolist()
        for e in self.entries:
            c=e['contact'];k=e['knee'];a=e['ankle'];flex,swing=knee_angles(body_pose.reshape(-1,3)[k-1],e['ref_flex'])
            shin=normalized(joints[a]-joints[k]);center=_skin(vertices,c)
            rows.append(dict(feature=c['record']['body_part'],joint_index=k,
                joint_target_world=arr(e['target']),joint_world=arr(joints[k]),
                measured_skin_to_joint_offset_world=arr(e['offset']),
                surface_target_world=arr(c['target']),skin_center_world=arr(center),
                joint_error_m=float(c['region'].distance(joints[k]-e['offset'])),
                original_joint_target_error_m=float((joints[k]-e['target']).norm()),
                effective_joint_target_world=arr(c['region'].closest(joints[k]-e['offset'])+e['offset']),
                allowed_surface_region=c['region'].record,
                skin_plane_signed_distance_m=None if c['scene_normal'] is None else float(((center-c['target'])*c['scene_normal']).sum()),
                flexion_deg=float(torch.rad2deg(flex)),swing_deg=float(torch.rad2deg(swing)),
                reference_flexion_deg=float(torch.rad2deg(e['ref_flex'])),
                shin_direction_world=arr(shin),reference_shin_direction_world=arr(e['ref_shin']),
                shin_change_deg=float(torch.rad2deg(torch.acos((shin*e['ref_shin']).sum().clamp(-1,1))))))
        return dict(settings=self.settings,contacts=rows,
            method='Input skin-to-joint offsets; soft SMPL-X knee hinge limits and input shin preservation',
            limitations='Configurable heuristic limits, not a learned or clinical prior. Skin plane inherits inferred normal uncertainty. Finite weights do not guarantee bounds.')
