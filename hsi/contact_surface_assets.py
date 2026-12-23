"""Evidence-labelled contact geometry shared by draft rendering and surface queries.

Geometry is object-local. Optional motion uses the same world matrix everywhere.
No body points enter surface prediction or asset construction.
"""
import hashlib
import json
import re
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def validate(manifest):
    assert manifest['version'] == 'contact_surface_assets_v1'
    assert manifest['units'] == 'metres' and manifest['coordinate_system'] == 'world_z_up'
    ids = set()
    for p in manifest['parts']:
        assert re.fullmatch(r'[a-zA-Z0-9_-]+',p['id'])
        assert p['id'] not in ids
        ids.add(p['id'])
        assert p['geometry_status'] == 'inferred' and p['evidence'] and p['assumptions']
        assert p['primitive'] == 'box'
        c, B, size = (np.asarray(p[k], float) for k in ['center_world', 'basis_columns_world', 'size_m'])
        assert c.shape == (3,) and B.shape == (3,3) and size.shape == (3,)
        assert np.isfinite(c).all() and np.isfinite(B).all() and np.isfinite(size).all()
        assert np.allclose(B.T @ B, np.eye(3), atol=1e-4) and np.linalg.det(B) > .999
        assert np.all(size > .001) and np.all(size < 4)
        assert p['contact_face']['axis'] in [0,1,2] and p['contact_face']['side'] in [-1,1]
        assert 0 < p['position_uncertainty_m'] < 1
        # (video-chain scan-hole completion): optional per-edge outward growth allowance of a truncated slab, metres
        if p.get('extendable_m') is not None:
            assert set(p['extendable_m']) <= {'x-', 'x+', 'y-', 'y+', 'z-', 'z+'} and all(0 <= float(v) <= 2 for v in p['extendable_m'].values())
        if p.get('motion'):
            m=p['motion'];axis=np.asarray(m['axis_world'],float);pivot=np.asarray(m['pivot_world'],float)
            assert m['type']=='orbit_translation' and axis.shape==(3,) and pivot.shape==(3,)
            assert np.isfinite(pivot).all() and abs(np.linalg.norm(axis)-1)<1e-4
            assert m['evidence'] and 0 < m['preview_period_frames'] <= 240
    return manifest


def matrix_at(part, frame=1, object_transforms=None):
    """Explicit draft transform overrides preview motion. Angles are in degrees."""
    T=np.eye(4);T[:3,:3]=part['basis_columns_world'];T[:3,3]=part['center_world']
    if object_transforms is not None:
        # a part's OWN draft transform wins over its controller's. Authors may keep the controller as an identity phase carrier and move the
        # pedals by their own translation; using only the controller pinned the pedal contact targets to the rest pose, so the feet never
        # pedalled.
        oid=part['id'] if part['id'] in object_transforms else (part.get('motion') or {}).get('controller_id')
        if oid and oid in object_transforms:
            t=object_transforms[oid]
            R=rotation(t['axis'],np.deg2rad(t['angle_degrees']))
            o=np.asarray(t['origin']);A=np.eye(4);A[:3,:3]=R;A[:3,3]=o+np.asarray(t['translation'])-R@o
            T=A@T
    elif part.get('motion'):
        m=part['motion'];pivot=np.asarray(m['pivot_world']);R=rotation(m['axis_world'],2*np.pi*(frame-1)/m['preview_period_frames'])
        T[:3,3]=pivot+R@(T[:3,3]-pivot)
    return T


def rotation(axis, angle):
    a=np.asarray(axis,float);a=a/np.linalg.norm(a);x,y,z=a
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)


def box_mesh(part):
    h=np.asarray(part['size_m'])/2
    vertices=np.array([[x,y,z] for x in [-h[0],h[0]] for y in [-h[1],h[1]] for z in [-h[2],h[2]]])
    faces=np.array([[0,3,2],[0,1,3],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    return vertices, faces


def contact_world(part, local_point=None, frame=1, object_transforms=None):
    """Face centre by default, or an explicitly chosen point on the finite face."""
    h=np.asarray(part['size_m'])/2;face=part['contact_face'];axis=face['axis'];side=face['side']
    q=np.zeros(3) if local_point is None else np.asarray(local_point,float).copy()
    assert q.shape==(3,) and np.all(np.abs(q)<=h+1e-7)
    q[axis]=side*h[axis];T=matrix_at(part,frame,object_transforms)
    n=np.zeros(3);n[axis]=side
    return T[:3,:3]@q+T[:3,3],T[:3,:3]@n


def query_surface(part, world_points, frame=1, object_transforms=None):
    """Finite designated-face projection and oriented-box signed distance."""
    T=matrix_at(part,frame,object_transforms);h=np.asarray(part['size_m'])/2
    local=(np.asarray(world_points)-T[:3,3])@T[:3,:3]
    q=np.clip(local,-h,h);face=part['contact_face'];q[...,face['axis']]=face['side']*h[face['axis']]
    d=np.abs(local)-h;sdf=np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(np.max(d,axis=-1),0)
    return dict(projection_world=q@T[:3,:3].T+T[:3,3],signed_distance_m=sdf,
                contact_normal_world=contact_world(part,frame=frame,object_transforms=object_transforms)[1])


def bind_frame_contacts(manifest, frames):
    """Resolve explicitly authored local contact bindings before procedural IK."""
    parts={p['id']:p for p in validate(manifest)['parts']};records=[]
    for frame in frames:
        for c in frame.get('contacts',[]):
            if 'surface_asset_id' not in c:continue
            part=parts[c['surface_asset_id']];clearance=float(c.get('surface_clearance_m',0))
            if not 0<=clearance<=.05:raise ValueError('Unsupported skin clearance')
            q,n=contact_world(part,c['surface_point_local'],frame['frame'],frame.get('object_transforms',{}))
            target=q+clearance*n
            c.update(target_world=target.tolist(),surface_normal_world=n.tolist(),
                     surface=part['id'],geometry_status='inferred')
            # Four-limb controls must agree with a bound palm/sole contact;
            # other anatomical features remain active in runtime skin feedback.
            for control in frame.get('constraints',[]):
                if control.get('body_point')==c['feature']:
                    control.update(target_world=target.tolist(),support=part['id'],contact=True)
            records.append(dict(frame=frame['frame'],contact_id=c['id'],feature=c['feature'],
                surface_asset_id=part['id'],surface_point_local=c['surface_point_local'],
                surface_world=q.tolist(),target_world=target.tolist(),normal_world=n.tolist()))
    return records


def export_assets(manifest, folder, frame_specs=None):
    """Write local triangle meshes and exact transforms for downstream consumers."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);validate(manifest)
    write(folder/'manifest.json',manifest)
    n=len(frame_specs) if frame_specs is not None else int(manifest.get('preview_frames',60))
    for p in manifest['parts']:
        vertices,faces=box_mesh(p)
        header=f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n'
        (folder/(p['id']+'.ply')).write_text(header+'\n'.join(' '.join(map(str,v)) for v in vertices)+'\n'+'\n'.join('3 '+' '.join(map(str,f)) for f in faces)+'\n')
        poses=[matrix_at(p,f,frame_specs[f-1].get('object_transforms',{}) if frame_specs is not None else None) for f in range(1,n+1)]
        np.savez_compressed(folder/(p['id']+'_transforms.npz'),frame_ids=np.arange(1,n+1),matrix_world=np.array(poses))
    write(folder/'provenance.json',dict(manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest(),
          body_targets_used=False,original_scan_modified=False,
          motion_source='authored frame_specs' if frame_specs is not None else 'isolated apparatus cycle preview; NOT an authored human draft'))
