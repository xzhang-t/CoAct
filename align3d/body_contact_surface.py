"""Any-point contact on bounded anatomical SMPL-X triangle regions.

Back = existing posterior-trunk mask excluding the gluteal mask. Gluteal =
existing bilateral buttock mask. Left / right gluteal = the gluteal triangles on that side of the
body (template x > 0 = the body's left; 140 / 140 triangles). Only original mesh triangles whose three
vertices belong to the mask are eligible; no hull or bridging faces are added.
The original contact target stays fixed. Other anatomical contacts are unchanged.
"""
import functools
import json
from pathlib import Path
import numpy as np

VERSION = 'body_contact_surface_v1'
FEATURES = ('back', 'gluteal', 'left_gluteal', 'right_gluteal')
MAPPING = Path(__file__).with_name('body_contact_surfaces.json')


def enabled(record):
    return record.get('body_part', record.get('feature')) in FEATURES




@functools.lru_cache(maxsize=1)
def mapping():
    doc=json.loads(MAPPING.read_text())
    if doc['version']!=VERSION or not set(FEATURES)<=set(doc['regions']):
        raise ValueError('Unsupported body contact surface mapping')
    return doc


@functools.lru_cache(maxsize=2)
def definition(feature):
    """The saved global mapping, shared across cases and stages."""
    if feature not in FEATURES:raise ValueError('Unknown contact surface: '+feature)
    return dict(mapping()['regions'][feature],mapping_source=str(MAPPING.resolve()))






def faces_for(record, vertex_count):
    feature = record.get('body_part', record.get('feature'))
    explicit = (record.get('body_patch') or {}).get('contact_surface')
    spec = explicit if explicit is not None else definition(feature)
    faces = np.asarray(spec['faces'], dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.min()<0 or faces.max()>=vertex_count:
        raise ValueError('Invalid anatomical surface triangles for '+str(feature))
    return faces


def _ops(value):
    if type(value).__module__.startswith('torch'):
        import torch
        return torch, lambda x: x.clamp_min(1e-20), lambda x: x.clamp(0.,1.), lambda x: x.sum(-1)
    return np, lambda x: np.maximum(x,1e-20), lambda x: np.clip(x,0.,1.), lambda x: x.sum(-1)


def _triangle_points(tri, target):
    """Closest point on each triangle, including interiors and degenerate edges."""
    xp,safe,clip,dot = _ops(tri)
    a,b,c = tri[...,0,:],tri[...,1,:],tri[...,2,:]
    ab,ac,ap = b-a,c-a,target-a
    d00,d01,d11,d20,d21 = dot(ab*ab),dot(ab*ac),dot(ac*ac),dot(ap*ab),dot(ap*ac)
    det = d00*d11-d01*d01
    u=(d11*d20-d01*d21)/safe(det);v=(d00*d21-d01*d20)/safe(det)
    plane=a+u[...,None]*ab+v[...,None]*ac
    inside=(det>1e-20)&(u>=0)&(v>=0)&(u+v<=1)
    candidates=[plane]
    for start,end in ((a,b),(b,c),(c,a)):
        edge=end-start;t=clip(dot((target-start)*edge)/safe(dot(edge*edge)))
        candidates.append(start+t[...,None]*edge)
    q=xp.stack(candidates,-2);dist=dot((q-target[...,None,:])**2)
    valid=xp.stack([inside,inside|True,inside|True,inside|True],-1)
    if xp is np: dist=np.where(valid,dist,np.inf)
    else: dist=dist.masked_fill(~valid,float('inf'))
    idx=dist.argmin(-1)
    if xp is np: return np.take_along_axis(q,idx[...,None,None],axis=-2)[...,0,:]
    return q.gather(-2,idx[...,None,None].expand(*idx.shape,1,3))[...,0,:]


def query(vertices, record, target=None, region=None):
    """Closest surface point and residual; numpy/torch, optional leading batches.

Fixed targets use exact point-to-triangle distance. Explicit target disks retain
their existing bound through per-triangle alternating projections (32 steps).
"""
    xp,safe,clip,dot = _ops(vertices)
    faces=faces_for(record,vertices.shape[-2])
    value=record.get('target_position_world',record.get('target_world')) if target is None else target
    if xp is np:
        t=np.asarray(value,dtype=vertices.dtype);tri=vertices[...,faces,:]
    else:
        t=xp.as_tensor(value,device=vertices.device,dtype=vertices.dtype)
        faces=xp.as_tensor(faces,device=vertices.device);tri=vertices[...,faces,:]
    target_points=t[...,None,:]
    point=_triangle_points(tri,target_points)
    disk=record.get('allowed_surface_region') or {}
    if disk:
        # Validate the same disk contract as the common solver, including normals.
        from contact_target_region import ContactTargetRegion
        region=region or ContactTargetRegion(record,'cpu' if xp is np else vertices.device)
        if xp is np:
            n=region.normal.detach().cpu().numpy();center=region.center.detach().cpu().numpy()
            def closest(p):
                delta=p-center;tangent=delta-dot(delta*n)[...,None]*n
                scale=np.minimum(1.,region.radius/np.maximum(np.linalg.norm(tangent,axis=-1),1e-12))
                return center+tangent*scale[...,None]
        else: closest=region.closest
        for _ in range(32): point=_triangle_points(tri,closest(point))
        effective=closest(point)
    else: effective=target_points+point*0
    residual=point-effective;dist=dot(residual**2);idx=dist.argmin(-1)
    def choose(values):
        if xp is np:return np.take_along_axis(values,idx[...,None,None],axis=-2)[...,0,:]
        return values.gather(-2,idx[...,None,None].expand(*idx.shape,1,3))[...,0,:]
    chosen=choose(point);res=choose(residual)
    face=faces[idx]
    xyz=tri
    normal=np.cross(xyz[...,1,:]-xyz[...,0,:],xyz[...,2,:]-xyz[...,0,:]) if xp is np else xp.cross(xyz[...,1,:]-xyz[...,0,:],xyz[...,2,:]-xyz[...,0,:],dim=-1)
    normal=normal/safe(dot(normal*normal)**.5)[...,None]
    norm = (lambda x: np.linalg.norm(x,axis=-1)) if xp is np else (lambda x: x.norm(dim=-1))
    return dict(point=chosen,residual=res,face=face,normal=choose(normal),
                original_point_error=norm(chosen-t),
                distance=norm(res),
                position_constraint='body_surface_to_target',surface_version=VERSION,
                target_region_method='alternating_projections_32' if disk else 'exact_point_triangle')


