"""Compare heuristic and VPoser-projection joint diagnostics with one local fit.

Both branches warm-start from the same saved pose and share fixed contact targets.
Projection discrepancy is a learned-prior diagnostic, not proof of bad anatomy.
Run on a compute node with the VPoser-v2 dependency checkout on PYTHONPATH.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'align3d'),str(ROOT)]
from joint_pose_regularization import weighted_pose_loss
from optimize_sparse_pose import decode_pose

JOINTS=['left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3',
    'left_foot','right_foot','neck','left_collar','right_collar','head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
POLICY=dict(direction_trigger_deg=25.,direction_tolerance_deg=15.,direction_weight_floor=.4,direction_scale=.875,
    drift_thresholds_deg=dict(distal=12.,limb=30.,trunk_head=20.),projection_trigger_deg=12.,
    max_adjusted_joints=4,selected_weight_base=300.,selected_weight_cap=600.,
    projection_iterations=250,projection_lr=.03,projection_latent_weight=.001,refinement_iterations=400,
    update_rounds=1,notes='Prototype global heuristics fixed before observing diagnostics; not learned thresholds or universal anatomical bounds.')
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def delta(a,b):return np.rad2deg((Rotation.from_rotvec(a.reshape(21,3))*Rotation.from_rotvec(b.reshape(21,3)).inv()).magnitude())

def project(prior,pose,output,policy=None):
    """Nearest regularized VPoser decode under equal local-joint rotation loss."""
    policy=POLICY if policy is None else policy
    output.mkdir(exist_ok=False)
    target=torch.as_tensor(pose.reshape(1,63),dtype=torch.float32,device='cuda')
    with torch.no_grad():encoded=prior.encode(target);start=encoded if torch.is_tensor(encoded) else encoded.mean
    z=torch.nn.Parameter(start.detach().clone());opt=torch.optim.Adam([z],lr=policy['projection_lr'])
    ones=torch.ones(21,device='cuda');history=[];best=float('inf');best_z=None;best_pose=None
    for step in range(policy['projection_iterations']+1):
        opt.zero_grad();decoded=decode_pose(prior,z)
        rotation=weighted_pose_loss(decoded,target,ones,'geodesic')
        latent=z.square().mean();loss=rotation+policy['projection_latent_weight']*latent
        if not torch.isfinite(loss):raise ValueError('Nonfinite latent projection')
        score=float(loss.detach())
        if score<best:best=score;best_z=z.detach().clone();best_pose=decoded.detach().clone();best_step=step
        if step%10==0 or step==policy['projection_iterations']:history.append(dict(iteration=step,total=score,rotation=float(rotation.detach()),latent=float(latent.detach())))
        if step<policy['projection_iterations']:loss.backward();opt.step()
    result=best_pose.cpu().numpy();angles=delta(result,pose)
    ranking=sorted([dict(joint=n,index=i,rotation_change_deg=float(angles[i])) for i,n in enumerate(JOINTS)],key=lambda r:-r['rotation_change_deg'])
    np.savez_compressed(output/'projection.npz',body_pose=result,z=best_z.cpu().numpy(),input_body_pose=pose.reshape(1,63))
    report=dict(best_iteration=best_step,best_objective=best,mean_joint_rotation_deg=float(angles.mean()),ranking=ranking,
        objective='mean(local SO(3) squared angle)/3 + 0.001 * mean(z^2)',initialization='frozen encoder mean',
        limitation='Regularized nearest-pose search from one initialization; not a guaranteed global projection or per-joint probability. No scene/contact loss in diagnostic projection.')
    dump(output/'report.json',report);dump(output/'history.json',history)
    return result,report

def body_mesh(params,pose,model):
    keys=['betas','global_orient','transl','left_hand_pose','right_hand_pose','expression','jaw_pose','leye_pose','reye_pose']
    args={k:torch.as_tensor(params[k],device='cuda',dtype=torch.float32) for k in keys if k in params}
    args['body_pose']=torch.as_tensor(pose.reshape(1,63),device='cuda',dtype=torch.float32)
    with torch.no_grad():v=model(**args).vertices.detach().cpu().numpy()
    return v


