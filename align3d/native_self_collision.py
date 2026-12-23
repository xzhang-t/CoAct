"""Native SMPL-X nonadjacent body-part self collision.

Skinning weights define coarse anatomical regions. Their boundary loops are
closed ONLY for winding-number inside/outside tests. Virtual cap triangles are
never collision obstacles. Real skin triangles provide differentiable surface
separation. Topologically adjacent skin is excluded around natural joins.
This is a vertex/surface penalty, not continuous triangle collision detection.
"""
import math
from self_collision_policy import VERSION as CROSS_BODY_POLICY, PAIRS as CROSS_BODY_PAIRS
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F

GROUPS = {
    'torso':[0,3,6,9,12,13,14],
    'left_arm':[16,18,20,*range(25,40)],
    'right_arm':[17,19,21,*range(40,55)],
    'left_leg':[1,4,7,10], 'right_leg':[2,5,8,11],
    'left_thigh':[1], 'left_shin':[4],
    'right_thigh':[2], 'right_shin':[5],
    'head':[15,22,23,24],
}
DEFAULT_PAIRS = ['@left_arm:@torso','@right_arm:@torso',
                 '@left_arm:@right_arm','@left_leg:@right_leg',
                 '@left_thigh:@left_shin','@right_thigh:@right_shin']
SAME_LEG_PAIRS = {frozenset(['left_thigh','left_shin']), frozenset(['right_thigh','right_shin'])}

def graded_penalty(gap, margin, scale=1., deep_scale=0., deep_threshold=.01):
    return scale*torch.relu(margin-gap).square()+deep_scale*torch.relu(-gap-deep_threshold).square()


def closest_barycentric(points,triangles):
    """Closest point on candidate triangles, including edges; vectorized N,K."""
    a,b,c=triangles.unbind(-2);p=points[:,None,:]
    ab=b-a;ac=c-a;ap=p-a
    d00=(ab*ab).sum(-1);d01=(ab*ac).sum(-1);d11=(ac*ac).sum(-1)
    d20=(ap*ab).sum(-1);d21=(ap*ac).sum(-1)
    den=(d00*d11-d01*d01).clamp_min(1e-16)
    v=(d11*d20-d01*d21)/den;w=(d00*d21-d01*d20)/den
    bary=torch.stack([1-v-w,v,w],-1)
    interior=(bary>=0).all(-1)
    candidates=[bary];distances=[((bary[...,None]*triangles).sum(-2)-p).square().sum(-1).masked_fill(~interior,float('inf'))]
    for i,j in [(0,1),(1,2),(2,0)]:
        edge=triangles[...,j,:]-triangles[...,i,:]
        t=((p-triangles[...,i,:])*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-16);t=t.clamp(0,1)
        bb=torch.zeros_like(bary);bb[...,i]=1-t;bb[...,j]=t
        candidates.append(bb);distances.append(((bb[...,None]*triangles).sum(-2)-p).square().sum(-1))
    d=torch.stack(distances,-1);best=d.argmin(-1)
    bs=torch.stack(candidates,-2)
    selected=bs.gather(-2,best[...,None,None].expand(*best.shape,1,3)).squeeze(-2)
    return d.min(-1).values,selected


def _winding_rows(points, triangles):
    # Float64 avoids near-surface sign noise. Triangles may be shared or per query.
    a,b,c=(triangles.double()-points.double()[:,None,None]).unbind(-2)
    la=a.norm(dim=-1);lb=b.norm(dim=-1);lc=c.norm(dim=-1)
    numerator=(a*torch.cross(b,c,dim=-1)).sum(-1)
    denominator=la*lb*lc+(a*b).sum(-1)*lc+(b*c).sum(-1)*la+(c*a).sum(-1)*lb
    omega=2*torch.atan2(numerator,denominator)
    return omega.sum(-1).abs()/(4*math.pi)>.5


@torch.no_grad()
def winding_inside(points,triangles,chunk=128):
    tri=triangles.double()
    results=[_winding_rows(p,tri) for p in points.split(chunk)]
    return torch.cat(results) if results else torch.empty(0,dtype=torch.bool,device=points.device)


@torch.no_grad()
def winding_inside_frames(points, triangles, frames, chunk=128):
    """Same volume test, batching queries from different motion frames."""
    results=[_winding_rows(points[i:i+chunk],triangles[frames[i:i+chunk]])
             for i in range(0,len(points),chunk)]
    return torch.cat(results) if results else torch.empty(0,dtype=torch.bool,device=points.device)


class NativeSelfCollision:
    def __init__(self,faces,weights,specs,device,margin=.005,adjacency_rings=4,groups=None,
                 same_leg_weight_scale=.25,same_leg_deep_scale=1.,same_leg_deep_threshold=.01,same_leg_margin=0.,same_leg_peak_scale=5.,
                 policy='legacy',tolerance=.02,depth_scale=.03,peak_scale=.25):
        if policy not in ('legacy',CROSS_BODY_POLICY):raise ValueError('Unknown self-collision policy')
        if not all(math.isfinite(x) and x>=0 for x in (tolerance,depth_scale,peak_scale)) or depth_scale==0:raise ValueError('Invalid cross-body collision settings')
        self.policy=policy;self.tolerance=tolerance;self.depth_scale=depth_scale;self.peak_scale=peak_scale
        self.device=device;self.margin=0. if policy==CROSS_BODY_POLICY else margin;self.rings=adjacency_rings;self.parts={};self.pairs=[];self.cache=[]
        self.same_leg_policy=dict(weight_scale=same_leg_weight_scale,deep_scale=same_leg_deep_scale,deep_threshold_m=same_leg_deep_threshold,margin_m=same_leg_margin,peak_scale=same_leg_peak_scale)
        if any(not math.isfinite(v) or v<0 for v in self.same_leg_policy.values()):raise ValueError('Invalid same-leg collision settings')
        faces=np.asarray(faces,dtype=np.int64);labels=np.asarray(weights).argmax(1)
        groups=GROUPS if groups is None else groups
        edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
        def part(name):
            if name in self.parts:return self.parts[name]
            if name not in groups:raise ValueError('Unknown native self-collision region '+name)
            ids=np.flatnonzero(np.isin(labels,groups[name]));fs=faces[np.isin(faces,ids).all(1)]
            if len(fs)==0:raise ValueError('Empty native self-collision surface '+name)
            oriented=np.concatenate([fs[:,[0,1]],fs[:,[1,2]],fs[:,[2,0]]])
            _,inverse,count=np.unique(np.sort(oriented,axis=1),axis=0,return_inverse=True,return_counts=True)
            boundary=oriented[count[inverse]==1];adj=defaultdict(set)
            for a,b in boundary:adj[int(a)].add(int(b));adj[int(b)].add(int(a))
            if any(len(v)!=2 for v in adj.values()) or (count>2).any():
                raise ValueError('Nonmanifold anatomical region '+name)
            components=[];left=set(adj)
            while left:
                todo=[next(iter(left))];component=set()
                while todo:
                    v=todo.pop()
                    if v in component:continue
                    component.add(v);todo.extend(adj[v]-component)
                left-=component;components.append(sorted(component))
            cap_edges=[]
            for comp in components:
                mask=np.isin(boundary[:,0],comp)
                cap_edges.append(torch.as_tensor(boundary[mask][:,::-1].copy(),device=device))
            result=dict(name=name,ids=torch.as_tensor(ids,device=device),faces=torch.as_tensor(fs,device=device),
                cap_vertices=[torch.as_tensor(c,device=device) for c in components],cap_edges=cap_edges)
            self.parts[name]=result;return result
        def eligible(ids,target_ids):
            excluded=np.zeros(len(labels),bool);excluded[target_ids]=True
            for _ in range(adjacency_rings):
                near=excluded[edges].any(1);excluded[edges[near].ravel()]=True
            return ids[~excluded[ids]]
        for spec in specs:
            a,b=[x.strip().lstrip('@') for x in spec.split(':')]
            if policy==CROSS_BODY_POLICY and frozenset([a,b]) not in {frozenset(x.replace('@','').split(':')) for x in CROSS_BODY_PAIRS}:
                raise ValueError('Cross-body policy excludes same-limb or unsupported pairs: '+spec)
            pa,pb=part(a),part(b)
            if a==b:raise ValueError('Self-collision pair must use different regions')
            for source,target in [(pa,pb),(pb,pa)]:
                ids=eligible(source['ids'].cpu().numpy(),target['ids'].cpu().numpy())
                self.pairs.append(dict(name=source['name']+'->'+target['name'],source=source,target=target,ids=torch.as_tensor(ids,device=device)))

    def triangles(self,p,vertices):
        real=vertices[p['faces']];caps=[]
        for ids,edges in zip(p['cap_vertices'],p['cap_edges']):
            center=vertices[ids].mean(0).expand(len(edges),3)
            caps.append(torch.stack([vertices[edges[:,0]],vertices[edges[:,1]],center],1))
        return torch.cat([real,*caps]) if caps else real

    @torch.no_grad()
    def detect(self,vertices,candidate_count=32,exact=False):
        detected=[];metrics=[]
        for pair in self.pairs:
            p=pair['target'];tri=self.triangles(p,vertices);ids=pair['ids'];points=vertices[ids]
            same_leg=frozenset(pair['name'].split('->')) in SAME_LEG_PAIRS
            pair_margin=self.same_leg_policy['margin_m'] if same_leg else self.margin
            # Only nearby vertices can be inside or within the clearance band.
            lo=tri.amin((0,1))-pair_margin;hi=tri.amax((0,1))+pair_margin
            mask=((points>=lo)&(points<=hi)).all(-1);ids=ids[mask];points=points[mask]
            if not len(ids):
                metrics.append(dict(pair=pair['name'],inside_vertices=0,max_depth_cm=0.,mean_depth_cm=0.,vertex_ids=[],depths_m=[],near_vertices=0));continue
            inside=winding_inside(points,tri)
            # Candidate triangle search; exact=True checks ALL triangles for final diagnostics.
            best_faces=[];best_bary=[];best_dist=[]
            for pts in points.split(128):
                if exact or same_leg:
                    inds=torch.arange(len(tri),device=vertices.device)[None].expand(len(pts),-1)
                else:
                    inds=torch.cdist(pts,tri.mean(1)).topk(min(candidate_count,len(tri)),largest=False).indices
                d,bar=closest_barycentric(pts,tri[inds]);i=d.argmin(1);row=torch.arange(len(pts),device=vertices.device)
                best_faces.append(inds[row,i]);best_bary.append(bar[row,i]);best_dist.append(d[row,i].sqrt())
            face=torch.cat(best_faces);bary=torch.cat(best_bary);dist=torch.cat(best_dist)
            # Ignore virtual caps. They classify volume, never create support/force.
            real=face<len(p['faces']);active=real&(inside|(dist<pair_margin))
            penetrating=real&inside&(dist>1e-5)
            depth=dist[penetrating];deep_ids=ids[penetrating]
            metrics.append(dict(pair=pair['name'],inside_vertices=int(penetrating.sum()),
                max_depth_cm=float(depth.max()*100) if len(depth) else 0.,mean_depth_cm=float(depth.mean()*100) if len(depth) else 0.,
                vertex_ids=deep_ids.cpu().tolist(),depths_m=depth.cpu().tolist(),near_vertices=int(active.sum())))
            if self.policy==CROSS_BODY_POLICY:active=real&inside&(dist>self.tolerance)
            if active.any():
                face=face[active];target_faces=p['faces'][face];t=vertices[target_faces]
                normal=F.normalize(torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1),dim=-1)
                detected.append(dict(pair=pair['name'],ids=ids[active],faces=target_faces,bary=bary[active],normal=normal,inside=inside[active]))
        return detected,metrics

    def loss(self,vertices,refresh=True):
        # Folded adjacent limbs require current inside/outside and exact nearest
        # surface correspondence: a stale tangent plane can underestimate depth.
        if any(frozenset(p['name'].split('->')) in SAME_LEG_PAIRS for p in self.pairs):
            refresh=True
        if refresh:self.cache,_=self.detect(vertices)
        penalties=[];peaks=[]
        for c in self.cache:
            surface=(vertices[c['faces']]*c['bary'][...,None]).sum(1)
            gap=((vertices[c['ids']]-surface)*c['normal']).sum(-1)
            same_leg=frozenset(c['pair'].split('->')) in SAME_LEG_PAIRS
            if self.policy==CROSS_BODY_POLICY:
                distance=(vertices[c['ids']]-surface).norm(dim=-1)
                depth=torch.where(c['inside'],distance,-distance)
                penalty=(torch.relu(depth-self.tolerance)/self.depth_scale).square()
                penalties.append(penalty);peaks.append(self.peak_scale*penalty.max())
            elif same_leg:
                p=self.same_leg_policy
                distance=(vertices[c['ids']]-surface).norm(dim=-1)
                gap=torch.where(c['inside'],-distance,distance)
                penalties.append(graded_penalty(gap,p['margin_m'],p['weight_scale'],p['deep_scale'],p['deep_threshold_m']))
                peaks.append(p['peak_scale']*torch.relu(-gap-p['deep_threshold_m']).square().max())
            else:penalties.append(graded_penalty(gap,self.margin))
        if not penalties:return vertices.sum()*0
        values=torch.cat(penalties)
        return values.sum()/(values>0).sum().clamp_min(1)+(torch.stack(peaks).max() if peaks else 0.)

    @torch.no_grad()
    def metrics(self,vertices,exact=True):
        _,pairs=self.detect(vertices,exact=exact)
        for p,definition in zip(pairs,self.pairs):
            same_leg=frozenset(p['pair'].split('->')) in SAME_LEG_PAIRS
            p['same_leg']=same_leg
            p['eligible_source_vertices']=len(definition['ids'])
            p['excluded_adjacent_source_vertices']=len(definition['source']['ids'])-len(definition['ids'])
            p['deep_inside_vertices']=sum(d>self.same_leg_policy['deep_threshold_m'] for d in p['depths_m']) if same_leg else None
        maximum=max((p['max_depth_cm'] for p in pairs),default=0.)
        return dict(policy=self.policy,tolerance_m=self.tolerance if self.policy==CROSS_BODY_POLICY else 0.,
            max_excess_depth_cm=max(0.,maximum-100*self.tolerance) if self.policy==CROSS_BODY_POLICY else maximum,
            depth_scale_m=self.depth_scale if self.policy==CROSS_BODY_POLICY else None,peak_scale=self.peak_scale if self.policy==CROSS_BODY_POLICY else None,
            same_leg_policy=self.same_leg_policy,
            method='Capped-region winding classification; real-skin closest triangles; virtual caps excluded',
            exact_nearest_triangles=exact,adjacency_exclusion_rings=self.rings,margin_m=self.margin,pairs=pairs,
            inside_vertex_direction_count=sum(p['inside_vertices'] for p in pairs),
            max_depth_cm=max((p['max_depth_cm'] for p in pairs),default=0.),
            limitation='Vertex-surface detection on skinning-defined regions; not continuous or exhaustive triangle-triangle collision detection')
