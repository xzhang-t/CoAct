"""Representative-pose collision check; severe failures require local repair.

The body-to-target and target-on-surface checks cannot see a pose whose torso passes through a
thin scanned part (backrest pad, roller, saddle, bar). This measures, per selected keyframe, how
deep original-scan points lie inside the draft body mesh. Near seat/knee support targets a few cm
are allowed (soft tissue and padding compress). On by default for new checks;
an explicit scene_in_body_check=false is an ablation. Historical reports stay saved.
"""
import json
import re
from pathlib import Path

import numpy as np
import trimesh

VERSION = 'severe_scene_collision_pose_v1'
HARD_M, SOFT_M = .10, .05
CROSSING_CLEARANCE_M = .05  # both bone endpoints must extend >=5 cm across the intersected face
LIMBS = {'left_thigh': (1, 4), 'right_thigh': (2, 5), 'left_shin': (4, 7), 'right_shin': (5, 8),
         'left_upper_arm': (16, 18), 'right_upper_arm': (17, 19), 'left_forearm': (18, 20), 'right_forearm': (19, 21)}
ALLOW_M, ALLOW_RADIUS_M = .03, .15
# Padded supports compress: every body-on-pad support (seat, back pad, rollers: gluteal, back, thigh, calf, instep, knee) allows ALLOW_M
# near its target; seat-like targets use a wider radius so a straddled seat edge under the thighs is covered. Hard soles and hands get none.
PADDED = re.compile(r'glute|pelvis|buttock|ischial|sacr|knee|thigh|calf|shin|instep|back', re.I)
SEATED = re.compile(r'glute|pelvis|buttock|ischial|sacr', re.I)
SEAT_RADIUS_M = .25


def contains_bounded(mesh, points, batch=256, device=None):
    """Exact all-hit parity, with bounded ray/triangle intermediates.

    Some shared environments have a modified trimesh contains_points that asks
    for only the first hit while still counting parity. Force ALL intersections:
    two hits must mean outside, including the space between disconnected parts
    or concave limbs. Do not modify the shared package.
    """
    from trimesh.ray.ray_util import contains_points
    from hsi.guided_motion.collision_rays import AllHits
    ray=AllHits(mesh,device=device)
    return np.concatenate([contains_points(ray,points[i:i+batch]) for i in range(0,len(points),batch)]) if len(points) else np.zeros(0,dtype=bool)


def closest_bounded(mesh, points, batch=128):
    rows=[trimesh.proximity.closest_point(mesh,points[i:i+batch]) for i in range(0,len(points),batch)]
    return tuple(np.concatenate([r[k] for r in rows]) for k in range(3))


def limb_crossings(joints, mesh):
    """Finite segment/triangle intersections, including coarse open scans.

    Merely touching a limb end or grazing a plane is not a severe crossing. No
    infinite support plane is invented from a normal or a contact target.
    """
    J = np.asarray(joints, float); tri = mesh.triangles; rows = []
    if J.shape[0] < 22 or not np.isfinite(J[:22]).all(): raise ValueError('Collision check needs finite SMPL-X body joints')
    for name, (i, j) in LIMBS.items():
        a, b = J[i], J[j]; d = b-a
        if np.linalg.norm(d) < 2*CROSSING_CLEARANCE_M: continue
        t = tri[((tri.max(1) >= np.minimum(a,b)-1e-8) & (tri.min(1) <= np.maximum(a,b)+1e-8)).all(1)]
        if not len(t): continue
        e1, e2 = t[:,1]-t[:,0], t[:,2]-t[:,0]; h = np.cross(d, e2); det = np.einsum('ij,ij->i', e1, h)
        good = np.abs(det) > 1e-10
        inv = np.divide(1., det, out=np.zeros_like(det), where=good)
        s = a-t[:,0]; u = inv*np.einsum('ij,ij->i',s,h); q = np.cross(s,e1)
        v = inv*(q @ d); along = inv*np.einsum('ij,ij->i',e2,q)
        normal = np.cross(e1,e2); norm = np.linalg.norm(normal,axis=1)
        normal = np.divide(normal,norm[:,None],out=np.zeros_like(normal),where=norm[:,None]>1e-12)
        hit = a+along[:,None]*d
        clearance = np.minimum(np.abs(np.einsum('ij,ij->i',a-hit,normal)),np.abs(np.einsum('ij,ij->i',b-hit,normal)))
        good &= (u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(along>0)&(along<1)&(clearance>=CROSSING_CLEARANCE_M-1e-9)
        if good.any():
            k = np.flatnonzero(good)[np.argmax(clearance[good])]
            rows.append(dict(body_part=name, point_world=hit[k].tolist(), endpoint_plane_clearance_m=float(clearance[k]),
                             kind='limb_axis_crosses_finite_surface', joint_ids=[i,j]))
    return rows


def pose_collision(vertices, faces, joints, contacts, parts):
    """Same severe-only metric for the draft and repaired candidate geometry."""
    v = np.asarray(vertices); J = np.asarray(joints); lo, hi = v.min(0)-.02, v.max(0)+.02
    body = trimesh.Trimesh(v, faces, process=False); sources = []; crossings = []
    pads = [(c['target_world'], SEAT_RADIUS_M if SEATED.search(str(c.get('feature',''))) else ALLOW_RADIUS_M)
            for c in contacts if PADDED.search(str(c.get('feature','')))]
    for part in parts:
        mesh = part['mesh']; tri = mesh.triangles
        # The reverse test is needed when a whole limb lies INSIDE a closed solid:
        # its boundary need not intersect the body at all. Open scans have no
        # trustworthy inside/outside and keep the finite-surface tests below.
        if mesh.is_volume and ((mesh.bounds[1]>=lo)&(mesh.bounds[0]<=hi)).all():
            probes=v[::max(1,len(v)//512)]
            inside=contains_bounded(mesh,probes); p=probes[inside]
            if len(p):
                _, depth, _=closest_bounded(mesh,p);allowed=np.zeros(len(p))
                for target,radius in pads:
                    distance=np.linalg.norm(p-np.asarray(target),axis=1)
                    allowed=np.maximum(allowed,ALLOW_M*np.clip((1.25*radius-distance)/(.25*radius),0,1))
                excess=depth-allowed;k=int(np.argmax(excess))
                sources.append(dict(source_id=part['id'],geometry_status=part['kind'],
                    kind='body_inside_closed_scene_volume',max_depth_m=float(max(excess[k],0.)),
                    points_inside=len(p),deepest_body_point_world=p[k].tolist(),allowance_at_deepest_m=float(allowed[k])))
        keep = np.flatnonzero(((tri.max(1)>=lo)&(tri.min(1)<=hi)).all(1))
        if not len(keep): continue
        local = mesh.submesh([keep], append=True)
        crossings += [dict(r, source_id=part['id'], geometry_status=part['kind']) for r in limb_crossings(J,local)]
        # Original vertices alone miss large triangles passing through a body.
        # Add projections of actual joints/centroid onto those finite triangles.
        probes = np.concatenate([J[:22],v.mean(0)[None]])
        nearest, _, _ = closest_bounded(local,probes)
        pts = np.concatenate([local.vertices,nearest]); pts = np.unique(pts[((pts>=lo)&(pts<=hi)).all(1)],axis=0)
        if not len(pts): continue
        inside = contains_bounded(body,pts); p = pts[inside]
        if not len(p): continue
        _, depth, _ = closest_bounded(body,p); allowed = np.zeros(len(p))
        for target,radius in pads:
            distance = np.linalg.norm(p-np.asarray(target),axis=1)
            allowed = np.maximum(allowed,ALLOW_M*np.clip((1.25*radius-distance)/(.25*radius),0,1))
        excess = depth-allowed; k = int(np.argmax(excess))
        sources.append(dict(source_id=part['id'],geometry_status=part['kind'],max_depth_m=float(max(excess[k],0.)),
                            points_inside=len(p),deepest_scene_point_world=p[k].tolist(),allowance_at_deepest_m=float(allowed[k])))
    depth = max([s['max_depth_m'] for s in sources] or [0.])
    severe = depth >= HARD_M or bool(crossings)
    return dict(max_depth_m=depth,points_inside=sum(s['points_inside'] for s in sources),sources=sources,limb_crossings=crossings,
                inside_test='all_hit_ray_parity; bounded CUDA projected-bounds broad phase when available; exact float64 intersections',
                severe=severe,passed=not severe,warning=SOFT_M<=depth<HARD_M,
                reasons=(['deep_scene_penetration'] if depth>=HARD_M else [])+(['limb_pass_through'] if crossings else []))


def keyframe_scene_in_body(scene_dir, data, frame_specs, ids):
    from hsi.guided_motion.target_surface import surface_meshes
    scene_dir=Path(scene_dir);spec=json.loads((scene_dir/'motion_spec.json').read_text());keyed={p['frame']:p for p in frame_specs}
    rows=[]
    for f,parts in surface_meshes(scene_dir,spec,frame_specs,ids):
        rows.append(dict(frame=f,**pose_collision(data['vertices_world'][f-1],data['faces'],data['world_joints'][f-1],keyed[f].get('contacts',[]),parts)))
    worst = max(rows, key=lambda r: r['max_depth_m']) if rows else dict(max_depth_m=0.)
    return dict(policy=VERSION,status='checked',passed=not any(r['severe'] for r in rows),severe_frames=[r['frame'] for r in rows if r['severe']],
                max_depth_m=worst['max_depth_m'],hard_limit_m=HARD_M,soft_limit_m=SOFT_M,frames=rows,crossing_clearance_m=CROSSING_CLEARANCE_M,
                note='Representative frames only; actual transformed scan/completed geometry. >=10 cm effective depth or a limb axis crossing a finite face with >=5 cm clearance on both sides triggers only affected-pose repair. Smaller penetration is diagnostic. Geometry labels preserve measured/inferred provenance; missing scene geometry cannot be certified.')


REVIEW_INSTRUCTION = '''
SCENE/BODY COLLISION: default on, severe failures only, SINGLE-POSE repair only.
5-10 cm depth without a limb pass-through is a warning. Minor grazing, compression
and ambiguous occlusion must not become failure findings. For a clear severe
collision in a shown frame, use scope="scene_body_collision", severe=true,
body_parts=[anatomical names], collision_kind="whole_limb_pass_through" or
"deep_penetration", and evidence explaining the visible geometry. Contact IDs may
be empty. Missing geometry is uncertainty, not collision evidence. Numerical
severe collisions remain failed even if hidden in the image. Collision alone,
many colliding frames, and failure to repair a pose never justify strategy_conflict
or whole-motion redrafting. Preserve the plan and repair only the affected poses.
'''


def blocked(validation):
    return validation.get('scene_collision_policy')==VERSION and validation.get('next_action')=='blocked_pose_repair'


def require_ready(validation):
    if blocked(validation): raise ValueError('Scene/body collision review or local repair dependency is unresolved; retain the draft, do not bypass with best effort.')
