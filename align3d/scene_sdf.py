"""Static scene-volume SDF sampled at moving human points.

Positive in free space, negative in occupied scene voxels, metres/world XYZ.
The field is a half-cell-corrected Euclidean grid distance to an explicit
collision volume. Its sign never depends on human normals or closest human
vertices. Trilinear interpolation supplies the spatial autograd derivative.
The collision volume, resolution and completion assumptions must be archived.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


class SceneSDF:
    def __init__(self,path,device='cpu',scene_path=None):
        self.path=Path(path).resolve()
        with np.load(self.path,allow_pickle=False) as d:
            field=np.asarray(d['sdf'],dtype=np.float32)
            origin=np.asarray(d['origin'],dtype=np.float32)
            pitch=float(d['pitch']);meta=json.loads(str(d['metadata'].item()))
        if field.ndim!=3 or min(field.shape)<2 or origin.shape!=(3,) or not np.isfinite(field).all() or pitch<=0:
            raise ValueError('Invalid scene SDF grid')
        if meta.get('sign_convention')!='negative_occupied_positive_free':raise ValueError('Unknown SDF sign')
        if scene_path:
            digest=hashlib.sha256(Path(scene_path).read_bytes()).hexdigest()
            if digest!=meta['source_scene_sha256']:raise ValueError('SDF was built for a different scene; rebuild explicitly')
        self.grid=torch.as_tensor(np.ascontiguousarray(field.transpose(2,1,0)),device=device)[None,None]
        self.origin=torch.as_tensor(origin,device=device);self.extent=torch.tensor((np.array(field.shape)-1)*pitch,dtype=torch.float32,device=device)
        self.pitch=pitch;self.metadata=meta
        self.info=dict(path=str(self.path),sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),shape=list(field.shape),pitch_m=pitch,metadata=meta,
            method='World body points -> trilinear scene-volume signed distance. The gradient comes only from this static scene field.')
        self.allowance=None
        self.free_value=max(float(field.max()),1.);self.last_outside_count=0   # query(outside='free') value / count (whole-motion scoring)

    def set_support_allowance(self,centers,radius,depth,ids=()):
        """Seated/kneeling support: within `radius` of a support-contact target,
        overlap up to `depth` is not penetration (soft tissue and padding compress; a box proxy
        is blunter than the real object). Smooth falloff to zero between radius and 1.25*radius."""
        centers=torch.as_tensor(np.asarray(centers,dtype=np.float32).reshape(-1,3),device=self.grid.device)
        if len(centers)==0 or depth<=0:return
        self.allowance=(centers,float(radius),float(depth))
        self.info['support_contact_allowance']=dict(depth_m=float(depth),radius_m=float(radius),falloff_to_m=1.25*float(radius),contacts=list(ids),
            centers_world=centers.cpu().tolist(),note='Reported depths in this run already subtract this allowance near seat/knee support targets.')

    def query(self,points,raw=False,outside='raise'):
        """raw=True: without the seat-target allowance (callers that combine it with the body-region allowance).
        outside: 'raise' = default, the optimizer contract (no silent border clamp); 'free' = explicit opt-in for whole-motion
        scoring against a keyframe-crop SDF: points off the grid count as free space (value max(grid max, 1 m)), self.last_outside_count
        reports how many."""
        if outside not in ('raise','free'):raise ValueError(f"outside must be 'raise' or 'free', not {outside!r}")
        normalized=2*(points-self.origin)/self.extent-1
        if outside=='free':
            off=(normalized.detach().abs()>1+1e-6).any(-1);self.last_outside_count=int(off.sum())
        elif bool((normalized.detach().abs()>1+1e-6).any()):
            raise ValueError('Human query left the precomputed scene SDF bounds; rebuild with larger padding. No silent border clamp.')
        else:self.last_outside_count=0
        values=F.grid_sample(self.grid,normalized.reshape(1,1,1,-1,3),mode='bilinear',padding_mode='border',align_corners=True)
        values=values.reshape(points.shape[:-1])
        if outside=='free' and self.last_outside_count:values=torch.where(off,torch.full_like(values,self.free_value),values)
        if self.allowance is not None and not raw:
            values=values+self.allowance_at(points)
        return values

    def allowance_at(self,points):
        """Seat-target allowance (m) at the points; zeros when none is set."""
        if self.allowance is None:return points.new_zeros(points.shape[:-1])
        centers,radius,depth=self.allowance
        dist=torch.cdist(points.reshape(-1,3),centers).min(dim=1).values.reshape(points.shape[:-1])
        weight=torch.clamp((1.25*radius-dist)/(.25*radius),0,1)
        return depth*weight

    @torch.no_grad()
    def metrics(self,points,tolerance=.005):
        s=self.query(points);inside=s<-tolerance
        return dict(samples=s.numel(),inside_samples=int(inside.sum()),max_depth_cm=float(torch.relu(-s).max()*100),
            mean_inside_cm=float(-s[inside].mean()*100) if inside.any() else 0.,
            deep_samples_2cm=int((s<-.02).sum()),min_clearance_m=float(s.min()),tolerance_m=tolerance)


def occupied_to_sdf(occupied,pitch):
    """CPU build helper; scipy is not needed for optimization/query."""
    if occupied.ndim!=3 or not occupied.any() or occupied.all():raise ValueError('Need occupied and free grid cells')
    # exact EDT on the GPU (gpu_voxel.edt == scipy distance_transform_edt, verified identical)
    from gpu_voxel import edt
    outside=edt(~occupied,pitch);inside=edt(occupied,pitch)
    return np.where(occupied,-inside+pitch*.5,outside-pitch*.5).astype(np.float32)


class BodyVolumeSamples:
    """Material points between skin and skinning-weighted joint anchors.

The body-distance check only rejects candidates outside the current human;
it contributes no collision energy or gradient. All push directions still
come from SceneSDF.query. Candidates/owners have stable indices across poses.
"""
    def __init__(self,lbs_weights,faces,stride=2,levels=(.25,.5,.75)):
        self.weights=lbs_weights.detach();self.faces=faces
        self.ids=torch.arange(0,len(lbs_weights),stride,device=lbs_weights.device)
        self.levels=levels;self.valid=None
        self.owners=torch.cat([torch.arange(len(lbs_weights),device=lbs_weights.device),self.ids.repeat(len(levels))])

    def points(self,vertices,joints,refresh=False):
        anchors=self.weights[self.ids]@joints[:self.weights.shape[1]]
        candidates=torch.cat([(1-a)*vertices[self.ids]+a*anchors for a in self.levels])
        if self.valid is None or refresh:
            from check_collision_floating import _vertex_normals,_sdf_to_body
            with torch.no_grad():
                normals=_vertex_normals(vertices.detach()[None],self.faces)[0]
                distance,_=_sdf_to_body(candidates.detach(),vertices.detach(),normals)
                self.valid=torch.cat([torch.ones(len(vertices),dtype=torch.bool,device=vertices.device),distance<-.002])
        return torch.cat([vertices,candidates]),self.valid,self.owners
