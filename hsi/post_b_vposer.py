"""One automatic VPoser diagnostic/correction after a completed shared Stage B.

Reuses the existing projection method and selected-joint policy. No rules branch,
new target prediction, recursive refinement or silent fallback to the input.
"""
import hsi_paths
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):return json.loads(Path(path).read_text())
def write(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_option(command, flag, value):
    """Replace scalar options including repeated historical overrides."""
    result=[];i=0
    while i<len(command):
        if command[i]==flag:i+=2
        else:result.append(command[i]);i+=1
    return result+[flag,str(value)]


def correction_constraints(doc, metrics, ranking, initial, projected, policy, *, excluded_joints=()):
    """Pure policy logic; target vectors and source evidence remain unchanged."""
    selected=[dict(r,threshold_deg=policy['projection_trigger_deg'],
                   severity=r['rotation_change_deg']/policy['projection_trigger_deg'])
              for r in ranking if r['joint'] not in excluded_joints and r['rotation_change_deg']>policy['projection_trigger_deg']][:policy['max_adjusted_joints']]
    reference=initial.reshape(21,3).copy();weights={}
    for r in selected:
        reference[r['index']]=projected.reshape(21,3)[r['index']]
        weights[r['joint']]=min(policy['selected_weight_cap'],policy['selected_weight_base']*r['severity']**2)
    contacts=copy.deepcopy(doc);changes=[]
    byid={c['id']:c for c in metrics['rich_contacts']['after']}
    for c in contacts['contacts']:
        m=byid[c['id']]
        # direction_weight_floor None: orientation belongs to B; C is VPoser-only.
        if policy.get('direction_weight_floor') is None:continue
        if m.get('direction_constraint_enabled') and m.get('direction_error_deg') is not None and m['direction_error_deg']>policy['direction_trigger_deg']:
            settings=c.setdefault('optimization',{})
            settings.setdefault('weights',{})['direction']=max(m['weights']['direction'],policy['direction_weight_floor'])
            settings['direction_tolerance_deg']=policy['direction_tolerance_deg']
            changes.append(dict(id=c['id'],error_deg=m['direction_error_deg'],old_weight=m['weights']['direction'],
                new_weight=settings['weights']['direction'],new_tolerance_deg=settings['direction_tolerance_deg']))
    return reference,weights,selected,contacts,changes


def preserve_reference(reference, weights, original, joints, weight, joint_names):
    """C must retain the explicit soft-preservation target, not its projected rotation."""
    import numpy as np
    original=np.asarray(original).reshape(21,3)
    if not np.isfinite(original).all() or not np.isfinite(weight) or not 0<=weight<=1000:
        raise ValueError('Invalid joint preservation reference/weight')
    result=reference.reshape(21,3).copy();weights=dict(weights)
    for joint in joints:
        index=joint_names.index(joint);result[index]=original[index];weights[joint]=float(weight)
    return result,weights


def fixed_parameters(command, params, bounded_root_shift=False):
    """Use actual solver degrees of freedom, including explicitly free roots."""
    keys=['betas','expression','jaw_pose','leye_pose','reye_pose','left_hand_pose','right_hand_pose']
    if '--free_global_orient' not in command:keys.append('global_orient')
    if '--freeze_transl' in command and not bounded_root_shift:keys.append('transl')
    return [k for k in keys if k in params]


def run(request_path):
    assert hsi_paths.on_compute(),'Use srun'
    import numpy as np
    import smplx
    import torch
    import trimesh
    from automatic_pose_refinement import project, body_mesh, delta, JOINTS
    from vposer_pose_prior import load_pose_prior

    torch.set_num_threads(1);torch.manual_seed(0);start=time.monotonic()
    request=read(request_path);policy=request['policy'];out=Path(request['output_dir'])
    out.mkdir(parents=True,exist_ok=False)
    files={k:Path(request[k]) for k in ['input_npz','contacts','baseline_report','stage_b_command']}
    hashes={k:sha(p) for k,p in files.items()}
    write(out/'inputs.json',dict(files={k:str(p) for k,p in files.items()},sha256=hashes,method='Warm-start from this frame Stage B; one VPoser correction'))
    write(out/'policy.json',policy)
    # Trusted artifacts produced by the local solver include object metadata.
    params=dict(np.load(files['input_npz'],allow_pickle=True));initial=params['body_pose'].reshape(1,63)
    doc=read(files['contacts']);metrics=read(files['baseline_report']);command=read(files['stage_b_command'])
    preservation=request.get('joint_preservation') or {};preserved=preservation.get('joints',[])
    # Explicit freezes and soft-preserved rotations are not C projection targets.
    # Other joints still receive the ordinary one-round VPoser correction.
    from optimize_frame_pose import JOINT_GROUPS
    freeze=[command[i+1] for i,t in enumerate(command[:-1]) if t=='--freeze_joints']
    frozen_joints=[]
    for token in (freeze[-1] if freeze else '').replace(',',' ').split():
        frozen_joints.extend(JOINT_GROUPS[token[1:]] if token.startswith('@') else [token])
    excluded=set(preserved)|set(frozen_joints)
    if preserved:
        files['joint_preservation_reference']=Path(preservation['reference_npz'])
        hashes['joint_preservation_reference']=sha(files['joint_preservation_reference'])
        if hashes['joint_preservation_reference']!=preservation['reference_sha256']:raise ValueError('Joint preservation reference changed')
        write(out/'joint_preservation.json',preservation)
    if not doc['contacts']:raise ValueError('Empty-contact frames must bypass post-B refinement')
    if request.get('free_root'):
        assert '--freeze_transl' not in command and '--free_global_orient' in command,'Free-root request and Stage B command disagree'
    prior,prior_info=load_pose_prior(request['vposer'],'cuda');write(out/'vposer_checkpoint.json',prior_info)
    projected,projection_report=project(prior,initial,out/'vposer_diagnostic',policy=policy)
    modelpath=command[command.index('--native_smplx_model')+1]
    gender=command[command.index('--native_gender')+1]
    model=smplx.SMPLX(modelpath,gender=gender,ext=Path(modelpath).suffix.lstrip('.'),use_pca=False,
        flat_hand_mean=True,num_betas=params['betas'].shape[-1],num_expression_coeffs=params.get('expression',np.zeros((1,10))).shape[-1]).cuda().eval()
    reconstructed=body_mesh(params,initial,model)
    assert np.allclose(reconstructed,params['verts_world'],atol=2e-5,rtol=0),'SMPL-X identity/convention mismatch'
    projection_params=dict(params,body_pose=projected,verts_world=body_mesh(params,projected,model))
    np.savez_compressed(out/'vposer_diagnostic/body.npz',**projection_params)
    trimesh.Trimesh(projection_params['verts_world'][0],model.faces,process=False).export(out/'vposer_diagnostic/body.ply')
    reference,weights,selected,contacts,changes=correction_constraints(doc,metrics,projection_report['ranking'],initial,projected,policy,excluded_joints=excluded)
    if preserved:
        with np.load(files['joint_preservation_reference'],allow_pickle=False) as z:original_reference=z['body_pose']
        reference,weights=preserve_reference(reference,weights,original_reference,preserved,preservation['weight'],JOINTS)
    np.savez_compressed(out/'pose_reg_reference.npz',body_pose=reference.reshape(1,63))
    write(out/'diagnostic.json',dict(ranking=projection_report['ranking'],selected=selected,joint_weights=weights,
        reference='Explicitly preserved rotations use the original B input; projected rotations for selected free joints; Stage B for others',
        joint_preservation=preservation,projection_excluded_joints=sorted(excluded),
        common_direction_changes=changes,no_manual_joint_selection=True,
        no_joint_selected=not bool(selected)))
    write(out/'contacts.json',contacts);write(out/'contact_adjustments.json',changes)
    # Preserve the actual B solver flags, including collision weights and model.
    # Only warm start, output paths, diagnostic constraints and iteration budget change.
    command[0]=sys.executable
    for flag,value in [('--input_npz',files['input_npz']),('--output_npz',request['output_npz']),
                       ('--rich_contacts',out/'contacts.json'),('--n_iters',policy['iterations']),
                       ('--rich_direction_scale',policy['direction_scale']),
                       ('--pose_reg_reference_npz',out/'pose_reg_reference.npz')]:
        command=replace_option(command,flag,value)
    for name,weight in weights.items():command+=['--joint_reg_weight',f'{name}={weight}']
    write(out/'command.json',command)
    output=Path(request['output_npz']);write(output.parent/'stage_C_command.json',command)
    with (out/'optimization.log').open('w') as log:
        subprocess.run(command,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,check=True)
    final=dict(np.load(output,allow_pickle=True));final_metrics=read(output.with_suffix('.metrics.json'))
    # --support_root_shift may move the root translation within its bound. a plan-forbidden pair still violated at C's start frees the root
    # too (--forbidden_root_shift, logged 'root translation free within' in optimization.log), bounded at 10 cm here.
    fshift='root translation free within' in (out/'optimization.log').read_text()
    # the shift bound is enforced inside optimize_frame_pose; these plausibility checks only warn (run.json 'warnings'), the A/B/C driver
    # decides.
    warnings=[]
    def soft(ok,msg):
        if not ok:warnings.append(msg);print('WARN',msg,flush=True)
    if fshift and 'transl' in params:soft(np.abs(final['transl']-params['transl']).max()<=.1+1e-6,'C root shift beyond 10 cm')
    frozen=fixed_parameters(command,params,fshift)
    for key in frozen:soft(np.array_equal(final[key],params[key]),f'C changed frozen {key}')
    soft(np.array_equal(final['pose_reg_reference'].reshape(21,3),reference),'C pose_reg_reference differs')
    assert np.isfinite(final['verts_world']).all()
    trimesh.Trimesh(final['verts_world'][0],final['faces'],process=False).export(output.with_suffix('.ply'))
    _,post_report=project(prior,final['body_pose'],out/'post_vposer_diagnostic',policy=policy)
    assert all(sha(p)==hashes[k] for k,p in files.items()),'Post-B modified its source inputs'
    write(out/'run.json',dict(status='completed',input_stage='B',output_stage='C',update_rounds=1,warnings=warnings,
        output_pose=str(output),warm_start=str(files['input_npz']),selected_joints=[r['joint'] for r in selected],
        joint_preservation=preservation,projection_excluded_joints=sorted(excluded),
        root_degrees_of_freedom=dict(translation='free' if '--freeze_transl' not in command else ('bounded' if fshift else 'fixed'),
                                    orientation='free' if '--free_global_orient' in command else 'fixed'),
        projection_mean_joint_deg_before=projection_report['mean_joint_rotation_deg'],
        projection_mean_joint_deg_after=post_report['mean_joint_rotation_deg'],
        pen_before_cm=final_metrics['before']['max_cm'],pen_after_cm=final_metrics['after']['max_cm'],
        self_collision=final_metrics.get('self_collision'),vposer=final_metrics.get('vposer'),
        per_joint_change_from_B_deg=dict(zip(JOINTS,map(float,delta(final['body_pose'],initial)))),
        fixed_parameters=frozen,inputs_unchanged=True,target_positions_and_vectors_unchanged=True,
        contact_weight_changes=changes,seconds=time.monotonic()-start,quality_certified=False,
        limitations=['Independent pose correction, no temporal consistency or collision-free guarantee.',
            'Projection discrepancy is a coupled prior diagnostic, not a per-joint anomaly probability.',
            'Scene-free projected body is diagnostic only; the final pose is the contact-aware correction.']))
    print('POST_B_COMPLETE',output,'selected',list(weights),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',type=Path,required=True)
    run(p.parse_args().request.resolve())
