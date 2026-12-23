"""One contact-feature registry shared by grounding, draft fitting and S4 export.

Surface features are template skin patches, never joint centres. Heuristic
patch selection is deterministic, scene-independent, and exported for review.
"""
import numpy as np
from hsi.ik_pose_math import PATCHES
from hsi.contact_motion.contact_geometry import anatomical_patches

FEATURES={
    **{f'{s}_{part}':f'{s} {description}' for s in ('left','right') for part,description in [
        ('palm','palmar skin centre'),('sole','plantar forefoot centre'),
        ('heel','plantar hindfoot'),('instep','dorsal midfoot'),
        ('calf','posterior lower-leg skin'),('gluteal','posterior buttock skin'),
        ('knee_surface','anterior skin over the knee; NOT knee joint centre'),
        ('shin_surface','anterior lower-leg skin'),
        ('elbow_surface','posterior skin over the elbow; NOT elbow joint centre'),
        ('thigh_surface','posterior thigh skin')]},
    'gluteal':'bilateral buttock skin centre','back':'posterior trunk skin',
    'chest_surface':'anterior upper-trunk skin',
}

def build_registry(body):
    v=body.v_template.detach().cpu().numpy();J=(body.J_regressor@body.v_template).detach().cpu().numpy()
    w=body.lbs_weights.detach().cpu().numpy();faces=body.faces
    tri=v[faces];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);vn=np.zeros_like(v)
    for k in range(3):np.add.at(vn,faces[:,k],fn)
    vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-9)
    registry=anatomical_patches(body)
    def put(name,ids,method):
        ids=np.asarray(ids,dtype=int);faceids=np.flatnonzero(np.isin(faces,ids).sum(1)>=2)
        if len(ids)<3 or not len(faceids):raise ValueError('Insufficient template patch geometry: '+name)
        normal=vn[ids].mean(0);normal/=max(np.linalg.norm(normal),1e-9)
        registry[name]=dict(vertices=ids.tolist(),faces=faceids.tolist(),template_center=v[ids].mean(0).tolist(),template_normal=normal.tolist(),definition=FEATURES[name],selection=method)
    def select(name,mask,center):
        ids=np.flatnonzero(mask)
        if len(ids)<18:raise ValueError('Not enough anatomical template candidates for '+name)
        ids=ids[np.argsort(np.linalg.norm(v[ids]-center,axis=1),kind='stable')[:18]]
        put(name,ids,'18 nearest template vertices after skin-weight, normal and anatomical-side filtering; no scene inputs')
    for name,ids in PATCHES.items():
        if name!='right_index_tip':put(name,ids,'Existing canonical five-point patch definition')
    for i,s in enumerate(('left','right')):
        hip,knee,ankle,elbow=1+i,4+i,7+i,18+i;sign=1 if i==0 else -1
        side=v[:,0]*sign>0
        select(s+'_knee_surface',side&(w[:,hip]+w[:,knee]>.55)&(vn[:,2]>.35),J[knee]+[0,0,.045])
        select(s+'_shin_surface',side&(w[:,knee]>.55)&(vn[:,2]>.35),J[knee]+.35*(J[ankle]-J[knee])+[0,0,.035])
        select(s+'_elbow_surface',side&(w[:,16+i]+w[:,elbow]>.55)&(vn[:,2]<-.25),J[elbow]+[0,0,-.025])
        select(s+'_thigh_surface',side&(w[:,hip]>.55)&(vn[:,2]<-.35),.5*(J[hip]+J[knee])+[0,0,-.05])
    put('gluteal',registry['left_gluteal']['vertices']+registry['right_gluteal']['vertices'],'Union of left/right buttock patches')
    select('back',(w[:,[3,6,9]].sum(1)>.65)&(vn[:,2]<-.4),J[9]+[0,0,-.08])
    select('chest_surface',(w[:,[6,9]].sum(1)>.55)&(vn[:,2]>.4),J[9]+[0,0,.08])
    for name in registry:registry[name].setdefault('definition',FEATURES[name])
    assert set(registry)==set(FEATURES)
    return registry
