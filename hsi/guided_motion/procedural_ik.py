"""Guided draft copy of the original analytical two-bone IK with explicit, saved scene/body-point constraints.

No previous poses, VPoser, collision optimization or hand-refinement model.
Joint rotations remain a baked SMPL-X pose. Small endpoint corrections account
for pose-corrective skinning when matching a mesh patch instead of a joint.
"""
import numpy as np
from direct_pose_math import norm,rot,align,NAMES
PATCHES={'left_palm':[4598,4665,4666,4691,4794,4851,4852,4853,4879,5394],
 'right_palm':[7334,7355,7402,7427,7530,7587,7588,7589,7615,8128],
 'left_sole':[5791,5794,5806,5813,5850,5851,5906,5907,5908,5909,5912,5913],
 'right_sole':[8485,8488,8500,8510,8511,8544,8545,8600,8601,8602,8603,8606,8607,8608,8609],
 'right_index_tip':[7669]}

def skin(model,J,P,G,parents):
 local=np.array([np.eye(3)]+[G[parents[i]].T@G[i] for i in range(1,55)])
 corrected=model['v_template']+(model['posedirs'].reshape(-1,486)@(local[1:]-np.eye(3)).reshape(-1)).reshape(-1,3)
 offset=P-np.einsum('nij,nj->ni',G,J)
 # Contract joint weights first. The three-input einsum otherwise performs
 # the much larger unfactored contraction for every vertex and IK iteration.
 blended=(model['weights']@G.reshape(len(G),9)).reshape(-1,3,3)
 verts=np.einsum('vab,vb->va',blended,corrected)+model['weights']@offset
 return verts,local,corrected

def frame_rotation(a,n,b,m):
 a=norm(a);n=norm(np.asarray(n)-a*np.dot(n,a));b=norm(b);m=norm(np.asarray(m)-b*np.dot(m,b))
 return np.column_stack([b,np.cross(m,b),m])@np.column_stack([a,np.cross(n,a),n]).T

def solve(model,spec):
 v=model['v_template'];J=model['J_regressor']@v;parents=model['kintree_table'][0].astype(int);parents[0]=-1
 F=norm([*spec['facing_xy'],0]);U=np.array([0.,0.,1.]);L=np.cross(U,F);base=np.column_stack([L,U,F])
 G=np.repeat(np.eye(3)[None],55,axis=0);P=np.zeros((55,3));P[0]=spec['pelvis_world'];G[0]=base@rot([1,0,0],spec.get('pelvis_pitch',0))
 def fk(i):P[i]=P[parents[i]]+G[parents[i]]@(J[i]-J[parents[i]]);G[i]=G[parents[i]].copy()
 for i in range(1,25):
  fk(i)
  if i in [3,6,9]:G[i]=base@rot([0,1,0],spec.get('trunk_twist',0))@rot([0,0,1],spec.get('sidebend',0))@rot([1,0,0],spec.get('spine_angles',[5,8,10])[[3,6,9].index(i)])
  if i in [12,15]:G[i]=base@rot([1,0,0],spec.get('head_pitch',spec.get('spine_angles',[5,8,10])[-1]))
 # Template patch normals are geometry definitions, independent of scene data.
 if '_normals' not in model:
  f=model['f'];tri=v[f];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);vn=np.zeros_like(v,dtype=float)
  for k in range(3):np.add.at(vn,f[:,k],fn)
  model['_normals']={key:norm(vn[ids].sum(0)) for key,ids in PATCHES.items()}
 constraints=spec['constraints'];prepared=[]
 for c in constraints:
  limb=c['limb'];side=0 if limb.startswith('left') else 1;leg=limb.endswith('leg');a,b,j=(1+side,4+side,7+side) if leg else (16+side,18+side,20+side)
  kind=c.get('body_point',NAMES[j]);target=np.array(c['target_world'],float);R=base@rot([1,0,0],c.get('pitch',0))
  if leg and 'foot_rotation_world' in c:R=np.array(c['foot_rotation_world'])
  if not leg:
   finger=J[28 if side==0 else 43]-J[j]
   if kind=='right_index_tip':R=align(base@(v[7669]-J[j]),np.array(c['finger_direction']))@base
   elif 'finger_direction' in c:
    if 'palm_normal' in c:R=frame_rotation(finger,model['_normals']['left_palm' if side==0 else 'right_palm'],c['finger_direction'],c['palm_normal'])
    else:R=align(base@finger,c['finger_direction'])@base
   if 'hand_rotation_world' in c:R=np.array(c['hand_rotation_world'])
  offset=np.zeros(3) if kind not in PATCHES else R@(v[PATCHES[kind]].mean(0)-J[j])
  pole=np.array(c.get('pole_world',F if leg else -F-.4*U+L*(.4 if side==0 else -.4)),float)
  prepared.append(dict(c=c,a=a,b=b,j=j,kind=kind,target=target,R=R,wrist=target-offset,pole=pole,knee_mode=kind==NAMES[b]))
 def ik(e):
  a,b,j=e['a'],e['b'],e['j'];target=e['wrist'];delta=target-P[a];distance=np.linalg.norm(delta);l1=np.linalg.norm(J[b]-J[a]);l2=np.linalg.norm(J[j]-J[b]);d=float(np.clip(distance,abs(l1-l2)+1e-5,l1+l2-1e-5));direction=norm(delta)
  if e['knee_mode']:
   G[a]=align(G[parents[a]]@(J[b]-J[a]),direction)@G[parents[a]];P[b]=P[a]+G[a]@(J[b]-J[a]);G[b]=align(G[a]@(J[j]-J[b]),e['c']['shin_direction'])@G[a];P[j]=P[b]+G[b]@(J[j]-J[b]);G[j]=e['R'];e['reach_error']=abs(distance-l1);return
  along=(l1*l1-l2*l2+d*d)/(2*d);h=np.sqrt(max(0,l1*l1-along*along));bend=e['pole']-direction*np.dot(e['pole'],direction)
  if np.linalg.norm(bend)<1e-5:bend=np.cross(direction,L)
  mid=P[a]+direction*along+norm(bend)*h;G[a]=align(G[parents[a]]@(J[b]-J[a]),mid-P[a])@G[parents[a]];P[b]=mid
  G[b]=align(G[a]@(J[j]-J[b]),P[a]+direction*d-mid)@G[a];P[j]=mid+G[b]@(J[j]-J[b]);G[j]=e['R'];e['reach_error']=abs(distance-d)
 for iteration in range(5):
  for e in prepared:ik(e)
  for i in [10,11]:fk(i)
  for i in range(25,55):
   fk(i);side=0 if i<40 else 1;finger=(i-25)%15//3;curl=spec.get('finger_curl',[0,0])[side]
   if finger==4:curl*=.25
   if side==1 and spec.get('point_right_index',False) and finger==0:curl=0
   G[i]=G[parents[i]]@rot([0,1,0],curl*(1 if side==0 else -1))
  vertices,local,corrected=skin(model,J,P,G,parents)
  for e in prepared:
   predicted=vertices[PATCHES[e['kind']]].mean(0) if e['kind'] in PATCHES else P[e['b'] if e['knee_mode'] else e['j']]
   e['predicted']=predicted;e['error']=np.linalg.norm(predicted-e['target'])
   if iteration<4:e['wrist']+=e['target']-predicted
 errors=[dict(limb=e['c']['limb'],body_point=e['kind'],target_world=e['target'].tolist(),predicted_world=e['predicted'].tolist(),error_m=float(e['error']),reach_clamping_m=float(e['reach_error']),support=e['c'].get('support'),contact=e['c'].get('contact',False)) for e in prepared]
 return dict(vertices=vertices,joints=P,local=local,global_rotations=G,corrected_template=corrected,parents=parents,rest_joints=J,constraint_errors=errors)
