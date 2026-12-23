"""SMPL-X forward kinematics for directly authored poses; no targets or IK."""
import numpy as np

NAMES=['pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3','left_foot','right_foot','neck','left_collar','right_collar','head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist','jaw','left_eye','right_eye']
NAMES += [f'{side}_{finger}{j}' for side in ['left','right'] for finger in ['index','middle','pinky','ring','thumb'] for j in [1,2,3]]

def norm(v):
    v=np.asarray(v,float);return v/max(np.linalg.norm(v),1e-12)

def rot(axis,degrees):
    a=np.deg2rad(degrees);x,y,z=norm(axis);K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K

def align(a,b):
    a,b=norm(a),norm(b);axis=np.cross(a,b);c=np.clip(a@b,-1,1)
    if c<-.999999:return rot(np.cross(a,[1,0,0]) if abs(a[0])<.9 else np.cross(a,[0,1,0]),180)
    K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3)+K+K@K/max(1+c,1e-10)

