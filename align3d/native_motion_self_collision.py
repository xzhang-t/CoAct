"""Sequence adapter of the public native self-collision tool.

Topology is shared; correspondences from all frames are packed on the GPU.
Every frame is checked; loss uses the common refresh cadence and frame mean. No new root,
joint, keyframe-unpinning or collision-pair policy is introduced here.
"""
import numpy as np
import torch
from native_self_collision import NativeSelfCollision, winding_inside_frames, closest_barycentric
from self_collision_policy import PAIRS, VERSION, options


class NativeMotionSelfCollision:
    def __init__(self, faces, weights, config, device, weight=None):
        c = config['self_collision']
        if c['policy'] != VERSION: raise ValueError('Motion requires the shared cross-body policy')
        self.weight = float(c['weight'] if weight is None else weight)
        if not np.isfinite(self.weight) or not 0 <= self.weight <= .05:
            raise ValueError('w_self must be in the common 0–0.05 search range')
        self.refresh_every = max(1, int(c['refresh_every']))
        self.engine = NativeSelfCollision(faces, weights, PAIRS, device, **options(config))
        self._cache = None

    @torch.no_grad()
    def _refresh(self, vertices):
        """Batch by target region, never run the single-pose reporter in the loop.

        The same capped winding test, 32 nearest candidate triangles, real-skin
        filter and tolerance as NativeSelfCollision.detect are retained. Outside
        points cannot contribute to cross_body_v1, so skip their closest search.
        """
        frame_rows=[]; id_rows=[]; face_rows=[]; bary_rows=[]; pair_rows=[]
        engine=self.engine
        for target in engine.parts.values():
            pairs=[(i,p) for i,p in enumerate(engine.pairs) if p['target'] is target]
            if not pairs: continue
            ids=torch.cat([p['ids'] for _,p in pairs])
            pair_ids=torch.cat([torch.full_like(p['ids'],i) for i,p in pairs])
            real=vertices[:,target['faces']]; caps=[]
            for vi,edges in zip(target['cap_vertices'],target['cap_edges']):
                center=vertices[:,vi].mean(1)[:,None].expand(-1,len(edges),-1)
                caps.append(torch.stack([vertices[:,edges[:,0]],vertices[:,edges[:,1]],center],2))
            triangles=torch.cat([real,*caps],1) if caps else real
            points=vertices[:,ids]
            lo=triangles.amin((1,2)); hi=triangles.amax((1,2))
            frames,cols=torch.nonzero(((points>=lo[:,None])&(points<=hi[:,None])).all(-1),as_tuple=True)
            if not len(frames): continue
            points=points[frames,cols]; source_ids=ids[cols]; query_pairs=pair_ids[cols]
            inside=winding_inside_frames(points,triangles,frames)
            frames=frames[inside]; source_ids=source_ids[inside]; points=points[inside]; query_pairs=query_pairs[inside]
            centers=triangles.mean(2)
            for start in range(0,len(points),128):
                f=frames[start:start+128]; pts=points[start:start+128]
                candidates=torch.cdist(pts[:,None],centers[f]).squeeze(1).topk(
                    min(32,triangles.shape[1]),largest=False).indices
                d,bary=closest_barycentric(pts,triangles[f[:,None],candidates])
                best=d.argmin(1); row=torch.arange(len(pts),device=vertices.device)
                face=candidates[row,best]; distance=d[row,best].sqrt()
                active=(face<len(target['faces']))&(distance>engine.tolerance)
                frame_rows.append(f[active]); id_rows.append(source_ids[start:start+128][active])
                face_rows.append(target['faces'][face[active]]); bary_rows.append(bary[row,best][active])
                pair_rows.append(query_pairs[start:start+128][active])
        self._frames=len(vertices)
        self._cache=tuple(torch.cat(rows) for rows in (frame_rows,id_rows,face_rows,bary_rows,pair_rows)) if frame_rows else None

    def loss(self, vertices, iteration):
        if self.weight == 0: return vertices.sum()*0
        if getattr(self,'_frames',None)!=len(vertices) or iteration % self.refresh_every == 0:
            self._refresh(vertices)
        if self._cache is None: return vertices.sum()*0
        frames,ids,faces,bary,pairs=self._cache
        surface=(vertices[frames[:,None],faces]*bary[...,None]).sum(1)
        depth=(vertices[frames,ids]-surface).norm(dim=-1)
        penalty=(torch.relu(depth-self.engine.tolerance)/self.engine.depth_scale).square()
        sums=vertices.new_zeros(len(vertices)).scatter_add(0,frames,penalty)
        counts=vertices.new_zeros(len(vertices)).scatter_add(0,frames,(penalty>0).to(vertices.dtype))
        npairs=len(self.engine.pairs)
        peaks=vertices.new_zeros(len(vertices)*npairs).scatter_reduce(
            0,frames*npairs+pairs,penalty,reduce='amax',include_self=True).reshape(len(vertices),npairs).amax(1)
        return self.weight*(sums/counts.clamp_min(1)+self.engine.peak_scale*peaks).mean()

    @torch.no_grad()
    def metrics(self, vertices, frames=None):
        rows = []
        for i in range(len(vertices)) if frames is None else frames:
            v = vertices[i]
            r = self.engine.metrics(v, exact=True)
            # No per-vertex copies in the motion report; retain pair depths and counts.
            pairs = [{k:x for k,x in p.items() if k not in ('vertex_ids','depths_m')} for p in r['pairs']]
            rows.append(dict(frame=i, max_depth_cm=r['max_depth_cm'],
                             max_excess_depth_cm=r['max_excess_depth_cm'], pairs=pairs))
        return dict(policy=VERSION, weight=self.weight, tolerance_m=self.engine.tolerance,
            depth_scale_m=self.engine.depth_scale, peak_scale=self.engine.peak_scale,
            refresh_every=self.refresh_every, reduction='mean over all frames', exact_nearest_triangles=True,
            max_depth_cm=max((r['max_depth_cm'] for r in rows), default=0.),
            max_excess_depth_cm=max((r['max_excess_depth_cm'] for r in rows), default=0.),
            per_frame=rows, limitation='Discrete vertex-to-skin detection; not continuous triangle-triangle collision')


def combine_scene_depth(scene_groups, report, group_names):
    """Same effective penetration as pose scoring: max(scene, self beyond 2 cm)."""
    result = np.array(scene_groups, copy=True)
    for row in report['per_frame']:
        for pair in row['pairs']:
            depth = max(0., pair['max_depth_cm'] - 100*report['tolerance_m'])
            for name in pair['pair'].split('->'):
                name = 'trunk' if name == 'torso' else name
                if name in group_names:
                    gi = list(group_names).index(name)
                    result[row['frame'], gi] = max(result[row['frame'], gi], depth)
    return result
