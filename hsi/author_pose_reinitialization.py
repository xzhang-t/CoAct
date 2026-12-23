"""Realize an explicit Astra-authored world-joint proposal as native SMPL-X.
This is FK/IK initialization, not VPoser refinement or contact prediction.
Run on a compute node. Input contacts and body identity are immutable.
"""
import hsi_paths
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'align3d'))

NECK_TWIST_W=50.   # per rad^2: 0.7 rad (40 deg) costs ~25, far above the whole joint-guide loss (~1.6)


def _quat(rv):
 import torch
 a=rv.norm(dim=-1,keepdim=True).clamp_min(1e-8);return torch.cat([torch.cos(a/2),torch.sin(a/2)*rv/a],-1)   # w x y z


def _qmul(p,q):
 import torch
 w1,x1,y1,z1=p.unbind(-1);w2,x2,y2,z2=q.unbind(-1)
 return torch.stack([w1*w2-x1*x2-y1*y2-z1*z2,w1*x2+x1*w2+y1*z2-z1*y2,w1*y2-x1*z2+y1*w2+z1*x2,w1*z2+x1*y2-y1*x2+z1*w2],-1)


def _angle(q):
 import torch
 return 2*torch.atan2(q[...,1:].norm(dim=-1),q[...,0].abs())   # rotation angle (rad)


def neck_twist_loss(bp,ref):
 """Squared rotation (rad^2) of the neck and of chest->head (neck*head) away from the input pose; body_pose idx 11 neck, 14 head.
 Neck/head are never contact parts; the authored neck/head joint positions alone turned (ops vf83, 70 deg twist) or tilted
 (first officer vf152, 46 deg roll + 56 deg nod) the head, so the input (video) head orientation is kept."""
 b=bp.reshape(-1,21,3)[0];r=ref.reshape(-1,21,3)[0];conj=lambda q:q*q.new_tensor([1.,-1.,-1.,-1.])
 out=0.
 for cur,inp in ((_quat(b[11]),_quat(r[11])),(_qmul(_quat(b[11]),_quat(b[14])),_qmul(_quat(r[11]),_quat(r[14])))):
  out=out+_angle(_qmul(conj(inp),cur)).square()
 return out


def main(root, candidate, pose_profile='astra_initialization'):
 import torch,smplx,trimesh
 from scipy.spatial.transform import Rotation
 from joint_pose_regularization import weighted_pose_loss
 from rich_contact_loss import RichContactLoss
 from knee_pose_guard import KneePoseGuard
 assert hsi_paths.on_compute()
 proposal=root/('authored_proposal.json' if candidate=='candidate_0000' else candidate+'_proposal.json');spec=json.loads(proposal.read_text());data=dict(np.load(root/'baseline.npz',allow_pickle=True));dev='cuda'
 model=smplx.SMPLX(spec.get('model_path',str(Path(hsi_paths.smplx('neutral')))),gender=spec.get('gender','neutral'),use_pca=False,flat_hand_mean=True).to(dev).eval()
 for p in model.parameters():p.requires_grad_(False)
 t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=dev)
 bp=torch.nn.Parameter(t(data['body_pose']).clone());go=torch.nn.Parameter(t(data['global_orient']).clone());tr=torch.nn.Parameter(t(data['transl']).clone())
 fixed={k:t(data[k]) for k in ['betas','left_hand_pose','right_hand_pose','expression','jaw_pose','leye_pose','reye_pose'] if k in data}
 with torch.no_grad():orig=model(body_pose=bp,global_orient=go,transl=tr,**fixed)
 assert np.allclose(orig.vertices.cpu().numpy(),data['verts_world'],atol=1e-6)
 baseJ=orig.joints[0,:22].detach();J=baseJ.cpu().numpy();pivot=J[0];R=Rotation.from_euler('z',spec['root_yaw_delta_deg'],degrees=True).as_matrix();offset=np.array(spec['pelvis_offset_world_m'])
 targets=(J-pivot)@R.T+pivot+offset
 for n,xyz in spec['joint_targets_world'].items():targets[spec['joint_names'].index(n)]=xyz
 doc=json.loads((root/'contacts.json').read_text())
 if pose_profile=='astra_initialization':
  from astra_initialization_contacts import compile_contacts
  doc=compile_contacts(doc)
 contacts=doc['contacts'];rich=RichContactLoss(contacts,data['faces'],len(data['verts_world'][0]),dev)
 guard=KneePoseGuard(rich.entries,orig.vertices[0],orig.joints[0],bp.detach());rich.joint_position_features={'left_knee_surface','right_knee_surface'}
 # Targets for the knee centres follow the existing input offset policy exactly.
 for e in guard.entries:targets[e['knee']]=e['target'].cpu().numpy()
 # Legacy proposals retain their original left-palm binding. New proposals
 # explicitly list all wrist/ankle bindings; a binding is a posture guide,
 # while the original rich surface contact remains the actual constraint.
 bindings=spec.get('contact_joint_bindings',{'left_palm':'left_wrist'})
 for feature,joint in bindings.items():
  matches=[c for c in contacts if c['body_part']==feature]
  if len(matches)!=1:raise ValueError('Expected one contact for binding '+feature)
  c=matches[0];idx=spec['joint_names'].index(joint)
  targets[idx]=np.array(c['target_position_world'])+J[idx]-data['verts_world'][0,c['body_patch']['vertices']].mean(0)
 weights=np.ones(22);weights[[0,4,5,7,8]]=8;weights[20]=3;weights[[1,2]]=2
 if 'joint_weights' in spec:
  weights=np.array([spec['joint_weights'][n] for n in spec['joint_names']],dtype=float)
  assert len(weights)==22 and np.isfinite(weights).all() and (weights>=0).all()
 (root/(candidate+'_joint_targets.json')).write_text(json.dumps({'joint_names':spec['joint_names'],'targets_world':targets.tolist(),'weights':weights.tolist(),'contact_positions_unchanged':True,'type':'Authored posture guides, not new surface contacts'},indent=2))
 go_ref=Rotation.from_matrix(R@Rotation.from_rotvec(data['global_orient'].reshape(3)).as_matrix()).as_rotvec()[None]
 with torch.no_grad():go.copy_(t(go_ref));tr.add_(t(offset)[None])
 opt=torch.optim.Adam([bp,go,tr],lr=.01);ref=t(data['body_pose']);best=None;bestloss=float('inf');history=[]
 reg_weights=torch.ones(21,device=dev)
 if pose_profile=='astra_initialization':
  # Body-joint indices minus the root; no wrist/ankle/foot input rotation prior.
  reg_weights[[6,7,9,10,19,20]]=0.
 for i in range(601):
  opt.zero_grad();o=model(body_pose=bp,global_orient=go,transl=tr,**fixed)
  jl=(((o.joints[0,:22]-t(targets))/.05).square().sum(-1)*t(weights)).mean()
  cl=sum(rich.losses(o.vertices[0],o.joints[0],normal_scale=1,direction_scale=1).values())
  # Keep contact centre/plane and anatomical limits, but permit newly authored shin directions.
  gl=guard.losses(o.vertices[0],o.joints[0],bp);gl={k:v for k,v in gl.items() if k not in ['shin_preserve','knee_flex_preserve']}
  reg=(.02 if pose_profile=='astra_initialization' else .08)*weighted_pose_loss(bp,ref,reg_weights,'geodesic')
  orient=.05*weighted_pose_loss(go,t(go_ref),torch.ones(1,device=dev),'geodesic')
  # the IK on authored neck/head joint positions turned / tilted the head 60-70 deg against the chest. Keep the neck and chest->head
  # rotation of the input pose (strong prior, not a hard freeze).
  twist=NECK_TWIST_W*neck_twist_loss(bp,ref)
  loss=jl+cl+sum(gl.values())+reg+orient+twist
  if not torch.isfinite(loss):raise ValueError('Nonfinite initialization')
  if loss.item()<bestloss:bestloss=loss.item();best=[x.detach().clone() for x in [bp,go,tr]];best_i=i
  if i%50==0:history.append({'iteration':i,'total':loss.item(),'joint':jl.item(),'contact':cl.item()});print(history[-1],flush=True)
  if i<600:loss.backward();opt.step()
 with torch.no_grad():
  bp,go,tr=best;o=model(body_pose=bp,global_orient=go,transl=tr,**fixed)
 result=dict(data,body_pose=bp.cpu().numpy(),global_orient=go.cpu().numpy(),transl=tr.cpu().numpy(),verts_world=o.vertices.cpu().numpy())
 dest=root/candidate;dest.mkdir(exist_ok=False)
 (dest/'initialization_settings.json').write_text(json.dumps({'pose_profile':pose_profile,'input_rotation_weights':reg_weights.cpu().tolist(),'pose_reg_weight':.02 if pose_profile=='astra_initialization' else .08},indent=2))
 (dest/'contacts.json').write_text(json.dumps(doc,indent=2))
 if 'contact_policy_report' in doc:(dest/'contact_policy_report.json').write_text(json.dumps(doc['contact_policy_report'],indent=2))
 np.savez_compressed(dest/'initial.npz',**result);trimesh.Trimesh(result['verts_world'][0],data['faces'],process=False).export(dest/'initial.ply')
 (dest/'history.json').write_text(json.dumps(history,indent=2));(dest/'initialization_report.json').write_text(json.dumps({'complete':True,'method':'Astra-authored full-body world-joint guides realized by differentiable SMPL-X FK/IK','best_iteration':best_i,'objective':bestloss,'root_movement_m':(o.joints[0,0]-baseJ[0]).cpu().tolist(),'contacts':rich.metrics(o.vertices[0],o.joints[0]),'knee_guard':guard.metrics(o.vertices[0],o.joints[0],bp),'collision_evaluated':False,'not_yet_stage_ABC_optimized':True},indent=2))
 manifest=json.loads((root/'render_manifest.json').read_text());manifest['poses']['new_initial' if candidate=='candidate_0000' else candidate+'_initial']=str(dest/'initial.npz');(root/'render_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('INITIALIZATION_READY',dest/'initial.npz',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--candidate',default='candidate_0000');p.add_argument('--pose-profile',choices=['shared','astra_initialization'],default='astra_initialization');a=p.parse_args();main(a.root.resolve(),a.candidate,a.pose_profile)
