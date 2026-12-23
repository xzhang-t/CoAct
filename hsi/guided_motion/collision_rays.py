"""CUDA conservative ray broad phase; exact float64 CPU triangle intersections.

Projection onto the plane perpendicular to each ray direction replaces huge
3-D ray AABBs. CUDA filters projected triangle bounds in bounded chunks. All
surviving intersections use the same trimesh plane/barycentric tests and unique
hit counting, including all hits on concave or disconnected surfaces.
"""
import os
import numpy as np
import trimesh


class AllHits:
    def __init__(self,mesh,device=None):
        self.mesh=mesh;self.projected={};self.device='cpu'
        requested=device or os.environ.get('SCENE_COLLISION_DEVICE','auto')
        if requested not in ('cpu','cuda','auto'):raise ValueError('SCENE_COLLISION_DEVICE must be auto, cpu or cuda')
        if requested!='cpu':
            try:import torch
            except ImportError:
                if requested=='cuda':raise
            else:
                if torch.cuda.is_available():self.device='cuda'
                elif requested=='cuda':raise RuntimeError('CUDA collision queries requested without CUDA')

    def intersects_location(self,ray_origins,ray_directions,**kwargs):
        if self.device=='cpu':return self.mesh.ray.intersects_location(ray_origins,ray_directions,multiple_hits=True)
        import torch
        origins=np.asarray(ray_origins,dtype=np.float64);directions=np.asarray(ray_directions,dtype=np.float64)
        candidate_faces=[];candidate_rays=[]
        # contains_points uses one direction and its reverse. Canonicalize the
        # sign to reuse the same projected triangle bounds for both directions.
        canonical=directions.copy();major=np.abs(canonical).argmax(1)
        canonical*=np.where(canonical[np.arange(len(canonical)),major]<0,-1.,1.)[:,None]
        for direction in np.unique(canonical,axis=0):
            ids=np.flatnonzero((canonical==direction).all(1));key=tuple(direction)
            if key not in self.projected:
                d=direction/np.linalg.norm(direction);axis=np.eye(3)[np.argmin(np.abs(d))]
                u=np.cross(d,axis);u/=np.linalg.norm(u);basis=np.stack([u,np.cross(d,u)],axis=1)
                xy=self.mesh.triangles@basis
                lo=torch.as_tensor(xy.min(1)-1e-5,dtype=torch.float64,device='cuda')
                hi=torch.as_tensor(xy.max(1)+1e-5,dtype=torch.float64,device='cuda')
                self.projected[key]=(basis,lo,hi)
            basis,lo,hi=self.projected[key]
            points=torch.as_tensor(origins[ids]@basis,dtype=torch.float64,device='cuda')
            step=max(1,4_000_000//max(1,len(ids)))
            for begin in range(0,len(lo),step):
                lower,upper=lo[begin:begin+step],hi[begin:begin+step]
                mask=(points[:,None,0]>=lower[None,:,0])&(points[:,None,0]<=upper[None,:,0])
                mask&=(points[:,None,1]>=lower[None,:,1])&(points[:,None,1]<=upper[None,:,1])
                ri,fi=torch.nonzero(mask,as_tuple=True)
                candidate_faces.append(fi.cpu().numpy()+begin);candidate_rays.append(ids[ri.cpu().numpy()])
        faces=np.concatenate(candidate_faces);rays=np.concatenate(candidate_rays)
        if not len(faces):return np.zeros((0,3)),np.zeros(0,dtype=int),np.zeros(0,dtype=int)
        triangles=self.mesh.triangles[faces]
        locations,valid=trimesh.intersections.planes_lines(triangles[:,0],self.mesh.face_normals[faces],origins[rays],directions[rays])
        bary=trimesh.triangles.points_to_barycentric(triangles[valid],locations)
        tol=trimesh.constants.tol.zero
        hit=(bary>-tol).all(1)&(bary<1+tol).all(1)
        faces=faces[valid][hit];rays=rays[valid][hit];locations=locations[hit]
        forward=np.einsum('ij,ij->i',locations-origins[rays],directions[rays])>-1e-6
        faces,rays,locations=faces[forward],rays[forward],locations[forward]
        if len(faces):
            unique=trimesh.grouping.unique_rows(np.column_stack([locations,rays]))[0]
            faces,rays,locations=faces[unique],rays[unique],locations[unique]
        return locations,rays,faces
