"""Reusable geometry and anatomical patch definitions; no scene target values."""
import numpy as np

def unit(x):return x/max(np.linalg.norm(x),1e-10)


def anatomical_patches(body):
 """Select fixed patches using template joints, skin weights and normals.

 These definitions describe human anatomy only. They never inspect the scene.
 Save the resulting indices, template positions and normals for review.
 """
 v=body.v_template.detach().cpu().numpy();J=(body.J_regressor@body.v_template).detach().cpu().numpy();w=body.lbs_weights.detach().cpu().numpy();f=body.faces;tri=v[f];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);vn=np.zeros_like(v)
 for k in range(3):np.add.at(vn,f[:,k],fn)
 vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-9);patches={}
 def select(name,mask,center,count=18):
  ids=np.flatnonzero(mask);assert len(ids)>=count,(name,len(ids));ids=ids[np.argsort(np.linalg.norm(v[ids]-center,axis=1))[:count]];face_ids=np.flatnonzero(np.isin(f,ids).sum(1)>=2)
  patches[name]=dict(vertices=ids.tolist(),faces=face_ids.tolist(),template_center=v[ids].mean(0).tolist(),template_normal=unit(vn[ids].mean(0)).tolist())
 for s,side in enumerate(['left','right']):
  hip,knee,ankle,toe=1+s,4+s,7+s,10+s;sign=1 if s==0 else -1
  center=J[ankle]+.42*(J[toe]-J[ankle])+[0,.014,0]
  select(side+'_instep',(w[:,ankle]+w[:,toe]>.5)&(vn[:,1]>.4)&(v[:,2]>J[ankle,2]+.025),center)
  center=J[knee]+.32*(J[ankle]-J[knee])+[0,0,-.055]
  select(side+'_calf',(w[:,knee]>.55)&(vn[:,2]<-.45),center)
  center=J[hip]+[sign*.025,-.035,-.08]
  select(side+'_gluteal',(w[:,0]+w[:,hip]>.55)&(vn[:,2]<-.5)&(v[:,0]*sign>.02)&(abs(v[:,1]-J[hip,1])<.10),center)
  select(side+'_sole',(w[:,ankle]+w[:,toe]>.5)&(vn[:,1]<-.5),J[toe]+[0,-.025,0])
  # Plantar heel: downward-facing hindfoot, behind the ankle's anterior edge.
  # Template +Y is up and +Z is anterior. This is distinct from the existing
  # forefoot sole patch; no scene coordinates or arbitrary vertex IDs enter it.
  heel_mask=(w[:,ankle]+w[:,toe]>.5)&(vn[:,1]<-.5)&(v[:,2]<J[ankle,2]+.01)
  heel_ids=np.flatnonzero(heel_mask);assert len(heel_ids)>=18,(side,'heel candidates',len(heel_ids))
  heel_center=np.array([J[ankle,0],np.quantile(v[heel_ids,1],.15),np.median(v[heel_ids,2])])
  select(side+'_heel',heel_mask,heel_center)
  patches[side+'_heel']['definition']='Plantar hindfoot, downward template normal, posterior to ankle Z + 1 cm; independent of all scene inputs'
 return patches
