"""SMPL-X/VPoser solver plus candidate-independent evaluation criteria."""
import copy
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import hsi_paths
sys.path.insert(0, str(hsi_paths.HUMAN_BODY_PRIOR))
from optimize_sparse_pose import load_body, load_prior, decode_pose, read_vertex_groups
from .schema import POINTS, active_constraints, dump


class PoseEngine:
    def __init__(self, case, model, prior, gender='male', device='cuda', mode='soft', lr=.025):
        self.case, self.device, self.mode, self.lr = case, device, mode, lr
        self.body, self.model_path = load_body(Path(model), gender, 'npz', device)
        self.prior, self.prior_info = load_prior(Path(prior), device)
        self.groups = read_vertex_groups()
        self.groups.update(case.get('patches', {}))
        from smplx.joint_names import JOINT_NAMES
        self.names = dict(zip(JOINT_NAMES, range(len(JOINT_NAMES))))
        self.names['chest'] = self.names['spine3']
        self.faces = torch.as_tensor(self.body.faces.astype(np.int64), device=device)
        self.patch_faces = {}
        for name, ids in self.groups.items():
            if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(self.body.v_template):
                raise ValueError(f'Invalid patch {name}')
            mask = np.isin(self.body.faces, ids).sum(1) >= 2
            self.patch_faces[name] = self.faces[mask]
        self.criteria = case.get('evaluation', {})
        self.model_evaluations = 0

    def t(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def forward(self, state):
        pose = decode_pose(self.prior, state['z']) if self.mode == 'latent' else state['body_pose']
        zero = lambda n: torch.zeros(1, n, device=self.device)
        out = self.body(body_pose=pose, global_orient=state['global_orient'], transl=state['transl'],
                        left_hand_pose=state['left_hand_pose'], right_hand_pose=state['right_hand_pose'],
                        betas=zero(10), expression=zero(10), jaw_pose=zero(3), leye_pose=zero(3), reye_pose=zero(3), return_verts=True)
        self.model_evaluations += 1
        return out, pose

    def point(self, out, name):
        if name in self.groups:
            return out.vertices[0, self.groups[name]].mean(0)
        if name not in self.names or self.names[name] >= out.joints.shape[1]:
            raise ValueError(f'Unknown anatomical feature {name}; use SMPL-X joint name or configured patch')
        return out.joints[0, self.names[name]]

    def normal(self, out, name):
        faces = self.patch_faces.get(name)
        if faces is None or not len(faces):
            raise ValueError(f'{name}: mesh patch with triangles required for a normal')
        tri = out.vertices[0, faces]
        return F.normalize(torch.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0], dim=-1).sum(0), dim=0)

    def surface_distance(self, point, surface):
        if surface['kind'] == 'plane':
            return abs((point-self.t(surface['origin'])) @ F.normalize(self.t(surface['normal']), dim=0))
        tri = self.t(surface['triangles']); a,b,c = tri.unbind(1)
        ab,ac,ap = b-a,c-a,point-a
        d00,d01,d11 = (ab*ab).sum(-1),(ab*ac).sum(-1),(ac*ac).sum(-1)
        den = (d00*d11-d01*d01).clamp_min(1e-14)
        u = (d11*(ap*ab).sum(-1)-d01*(ap*ac).sum(-1))/den
        v = (d00*(ap*ac).sum(-1)-d01*(ap*ab).sum(-1))/den
        projected = a+u[:,None]*ab+v[:,None]*ac
        distances = [torch.where((u>=0)&(v>=0)&(u+v<=1), (point-projected).square().sum(-1), torch.full_like(u, 1e8))]
        for start,end in [(a,b),(b,c),(c,a)]:
            edge=end-start; q=start+(((point-start)*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-12)).clamp(0,1)[:,None]*edge
            distances.append((point-q).square().sum(-1))
        return torch.stack(distances).min().clamp_min(1e-16).sqrt()

    def residual(self, out, c):
        kind = c['kind']
        if kind == 'point': return (self.point(out,c['feature'])-self.t(c['target'])).norm()
        if kind in {'direction','normal'}:
            direction = self.normal(out,c['feature']) if kind=='normal' else F.normalize(self.point(out,c['end'])-self.point(out,c['start']),dim=0)
            # Chord distance between unit vectors: tolerance is dimensionless.
            return (direction-F.normalize(self.t(c['target']),dim=0)).norm()
        if kind == 'separation':
            gap = (self.point(out,c['a'])-self.point(out,c['b'])) @ F.normalize(self.t(c['axis']),dim=0)
            return torch.relu(self.t(c['minimum'])-gap)
        return self.surface_distance(self.point(out,c['feature']), self.case['surfaces'][c['surface']])

    def initialize(self, original, target, parent=None):
        source = parent['parameters'] if parent else original.get('initial_parameters', {})
        z = self.t(source.get('z', np.zeros((1,int(self.prior.latentD))))).reshape(1,-1)
        pose = self.t(source['body_pose']).reshape(1,63) if 'body_pose' in source else decode_pose(self.prior,z).detach()
        if self.mode == 'latent' and 'z' not in source and 'body_pose' in source:
            if not hasattr(self.prior,'encode'): raise ValueError('Draft warm start requires VPoser encode')
            z = self.prior.encode(pose).mean.detach()
        state = dict(z=z, body_pose=pose,
                     global_orient=self.t(source.get('global_orient',[0,0,0])).reshape(1,3),
                     transl=self.t(source.get('transl',[0,0,0])).reshape(1,3),
                     left_hand_pose=self.t(source.get('left_hand_pose',np.zeros(45))).reshape(1,45),
                     right_hand_pose=self.t(source.get('right_hand_pose',np.zeros(45))).reshape(1,45))
        if 'transl' not in source:
            with torch.no_grad():
                out,_=self.forward(state)
                state['transl'] += self.t(target['pelvis'])-out.joints[:,0]
        return {k:v.detach().clone() for k,v in state.items()}

    def prior_loss(self, state, pose):
        if self.mode == 'latent': return state['z'].square().mean()
        z=self.prior.encode(pose).mean
        return z.square().mean() + 10*(pose-decode_pose(self.prior,z)).square().mean()

    def solve(self, proposal, parent, folder, iterations):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
        start = time.monotonic(); level = proposal['level']; solved = []
        for i,(original,frame) in enumerate(zip(self.case['frames'], proposal['frames'])):
            pframe = parent['frames'][i] if parent else None
            state = self.initialize(original,frame['targets'],pframe)
            if level < 3:
                state['left_hand_pose'].zero_(); state['right_hand_pose'].zero_()
            keys = ['z' if self.mode=='latent' else 'body_pose','global_orient','transl']
            if level >= 3: keys += ['left_hand_pose','right_hand_pose']
            for k in keys: state[k] = torch.nn.Parameter(state[k])
            optim = torch.optim.Adam([state[k] for k in keys],lr=self.lr)
            constraints = active_constraints(original,frame,level)
            initial_root=state['global_orient'].detach().clone(); best=None; best_loss=float('inf'); history=[]
            for step in range(iterations+1):
                optim.zero_grad(); out,pose=self.forward(state)
                target_loss=sum(((self.point(out,k)-self.t(frame['targets'][k]))/.03).square().sum() for k in POINTS)
                extra=sum(c.get('weight',1)*(self.residual(out,c)/c.get('tolerance',.02)).square() for c in constraints)
                hand=sum(state[k].square().mean() for k in ['left_hand_pose','right_hand_pose'])
                loss=target_loss+extra+.05*self.prior_loss(state,pose)+.002*(state['global_orient']-initial_root).square().sum()+.05*hand
                value=float(loss.detach())
                if not np.isfinite(value): raise RuntimeError('Nonfinite optimization loss')
                if value < best_loss:
                    best_loss=value; best={k:v.detach().clone() for k,v in state.items()}
                if step in {0,iterations} or step%50==0: history.append(dict(iteration=step,loss=value))
                if step < iterations:
                    loss.backward(); torch.nn.utils.clip_grad_norm_([state[k] for k in keys],100); optim.step()
                    # Conservative numerical box, not a calibrated hand anatomy model.
                    if level >= 3:
                        with torch.no_grad():
                            state['left_hand_pose'].clamp_(-1.6,1.6); state['right_hand_pose'].clamp_(-1.6,1.6)
            with torch.no_grad():
                out,pose=self.forward(best)
                features=set(self.groups)|{name for name,index in self.names.items() if index<out.joints.shape[1]}
                points={name:self.point(out,name).cpu().tolist() for name in sorted(features)}
                normals={name:self.normal(out,name).cpu().tolist() for name in self.groups if len(self.patch_faces[name])}
                parameters={k:v.cpu().numpy().tolist() for k,v in best.items()}
                parameters['body_pose']=pose.cpu().tolist()
                metrics={c['id']:float(self.residual(out,c)) for c in active_constraints(original,frame,level,False)}
                prior=float(self.prior_loss(best,pose))
            np.savez_compressed(folder/f'frame_{frame["frame"]:04d}.npz',**{k:np.asarray(v) for k,v in parameters.items()},vertices=out.vertices.cpu().numpy(),joints=out.joints.cpu().numpy(),faces=self.body.faces)
            solved.append(dict(frame=frame['frame'],parameters=parameters,points=points,normals=normals,
                               checks=metrics,prior=prior,history=history,mesh=str(folder/f'frame_{frame["frame"]:04d}.npz')))
        result=dict(id=proposal['id'],level=level,proposal=copy.deepcopy(proposal),frames=solved,
                    elapsed_seconds=time.monotonic()-start,optimizer_steps=iterations*len(solved))
        self.score(result,level); dump(folder/'result.json',result)
        return result

    def score(self, result, level):
        violations=[]; checks=[]; drift=[]; fit=[]; prior=[]; joints=[]
        with torch.no_grad():
            for original,proposed,frame in zip(self.case['frames'],result['proposal']['frames'],result['frames']):
                state={k:self.t(v) for k,v in frame['parameters'].items()}; out,_=self.forward(state)
                for c in active_constraints(original,proposed,level,False):
                    error=float(self.residual(out,c)); normalized=error/c.get('tolerance',.02)
                    checks.append(normalized)
                    if c.get('required',True) and normalized>1:
                        violations.append(dict(frame=frame['frame'],check=c['id'],error=error,ratio=normalized))
                for name in POINTS:
                    actual=np.asarray(frame['points'][name]); original_target=np.asarray(original['targets'][name])
                    drift.append(float(np.linalg.norm(actual-original_target)))
                    fit.append(float(np.linalg.norm(actual-np.asarray(proposed['targets'][name]))))
                prior.append(frame['prior']); joints.append(out.joints[0,:55].cpu().numpy())
        maxfit=max(fit); max_allowed=self.criteria.get('max_fit_error_m',.10)
        if maxfit>max_allowed: violations.append(dict(check='five_target_fit',error=maxfit,ratio=maxfit/max_allowed))
        velocity=[]
        for a,b,fa,fb in zip(joints,joints[1:],self.case['frames'],self.case['frames'][1:]):
            dt=(fb['frame']-fa['frame'])/self.case.get('fps',30)
            velocity.append(float(np.linalg.norm(b-a,axis=1).mean()/dt))
        # Common score never includes proposal-only auxiliary constraints.
        score=(float(np.mean(np.minimum(checks,20)**2)) if checks else 0)+.02*float(np.mean(prior))
        score+=self.criteria.get('draft_drift_weight',.1)*float(np.mean(np.square(drift)))/.1**2
        score+=self.criteria.get('temporal_weight',.02)*float(np.mean(np.square(velocity)) if velocity else 0)
        result['evaluation']=dict(level=level,feasible=not violations,violations=violations,
            score=score,max_fit_error_m=maxfit,mean_draft_drift_m=float(np.mean(drift)),
            mean_joint_speed_m_s=float(np.mean(velocity)) if velocity else 0,
            independent_checks=len(checks),geometry_verified=False,full_scene_collision_checked=False,
            hand_model='neutral' if level<3 else 'SMPL-X hand parameters with L2 and component bounds; no learned grasp prior',
            unresolved=['No dynamics/force closure check','Intermediate motion and full-scene collision are not evaluated'])
        return result['evaluation']
