"""Extract verified draft keyframes and run ONLY the original first latent fit."""
import hsi_paths
import argparse,json,sys,hashlib,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'hsi'))
from hsi.canonical_motion.latent_solver import ExactLatentEngine
from hsi.motion_refinement.schema import dump,baseline,validate_case
from hsi.ik_pose_math import PATCHES
from hsi.guided_motion.fixed_pose_policy import can_fit,local_repair
from hsi.guided_motion.surface_repair_policy import require_fit_allowed

def main(b):
 require_fit_allowed(json.loads((b/'validation.json').read_text()))
 cfg=json.loads((b/'run_config.json').read_text());validation=json.loads((b/'validation.json').read_text());assert can_fit(validation) or (json.loads((b/'validation_relaxed.json').read_text())['passed'] if (b/'validation_relaxed.json').exists() else (b/'best_effort.json').exists()),'Draft must pass or carry an explicit fixed-pose repair route (or legacy relaxed/best-effort label)';assert cfg['max_refinement_proposals']==0
 scene=b/'draft'/cfg['example'];data=np.load(scene/'planned_motion.npz');spec=json.loads((scene/'motion_spec.json').read_text());plan=json.loads((b/'planner/interaction_plan.json').read_text());phases={p['id']:p for p in plan['phases']}
 report=json.loads((b/'draft_review_selection.json').read_text())
 assert report['quality_scope']=='representative_frames_only_v1'
 assert report['draft_sha256']==hashlib.sha256((scene/'planned_motion.npz').read_bytes()).hexdigest(),'Reviewed draft changed'
 events=report['events'];assert [e['frame'] for e in events]==validation['evaluated_frames'],'Fit exactly the reviewed representative frames'
 dump(b/'keyframe_selection_report.json',report)
 initial=b/'initial_pose';initial.mkdir(exist_ok=True);frames=[];patches={k:v for k,v in PATCHES.items() if k!='right_index_tip'}
 for e in events:
  fid=e['frame'];i=fid-1;local=data['local_rotations'][i];root=data['global_rotations'][i];J=data['rest_joints'];world=data['world_joints'][i];vertices=data['vertices_world'][i]
  params=dict(body_pose=Rotation.from_matrix(local[1:22]).as_rotvec().reshape(1,63),global_orient=Rotation.from_matrix(root).as_rotvec()[None],transl=(world[0]-J[0])[None],left_hand_pose=Rotation.from_matrix(local[25:40]).as_rotvec().reshape(1,45),right_hand_pose=Rotation.from_matrix(local[40:55]).as_rotvec().reshape(1,45),betas=np.zeros((1,10)))
  path=initial/f'frame_{fid:04d}.npz';np.savez_compressed(path,**params,vertices=vertices[None],joints=world[None],faces=data['faces']);targets=dict(pelvis=world[0].tolist(),**{name:vertices[ids].mean(0).tolist() for name,ids in patches.items()});dump(initial/f'frame_{fid:04d}_targets.json',targets)
  phase=phases[e['phase_id']];frames.append(dict(frame=fid,phase=phase['id'],phase_name=phase['name'],posture=phase['posture'],targets=targets,initial_parameters={k:v.tolist() for k,v in params.items()},checks=[],contact_hypotheses=[],body_contacts=e['body_contacts'],selection_reason=e['selection_reason']))
 case=dict(version='motion_refinement_v1',fps=cfg['fps'],frames=frames,surfaces={},patches=patches,semantic_plan=plan,evaluation=dict(max_fit_error_m=.08,max_target_shift_m=.5),provenance=dict(target_source='Five body points measured from this run verified procedural draft',draft_sha256=hashlib.sha256((scene/'planned_motion.npz').read_bytes()).hexdigest(),previous_targets_used=False,refinement_disabled=True))
 case['provenance'].update(draft_quality_passed=validation['passed'],contact_pose_repair_pending=local_repair(validation))
 if validation.get('surface_distance_exceptions'):
  case['provenance'].update(surface_quality_status=validation['surface_quality_status'],surface_distance_exceptions=validation['surface_distance_exceptions'])
 if local_repair(validation):case['provenance']['target_source']='Five body points from this same-run draft; contact pose repair pending after first fit'
 validate_case(case);dump(b/'case.json',case);dump(b/'keyframe_selection.json',events)
 engine=ExactLatentEngine(case,cfg,Path(hsi_paths.BODY_MODELS)/'smplx',hsi_paths.VPOSER);proposal=baseline(case);proposal['id']='candidate_0000';result=engine.solve(proposal,None,b/'a/candidate_0000')
 # arm polish of hands without a contact (hsi/arm_polish.py; ARM_POLISH=0 disables; a failure keeps the unpolished pose) -- in place on the
 # candidate, before it is copied to vposer_fit/ and rendered
 from hsi.arm_polish import polish_candidate
 try:polish_candidate(b,b/'a/candidate_0000')
 except Exception as e:print('ARM_POLISH_SKIPPED',type(e).__name__,str(e)[-300:],flush=True)
 # a vposer_fit/ written by draft_fit_fallback.py (fallback.json + draft-pose output_pose.npz) survived a later successful fit (copytree
 # dirs_exist_ok) and prepare_keyframe_abc.py labelled the real fit frames 'draft_fallback'. Moved aside, never merged.
 if (b/'vposer_fit'/'fallback.json').exists():import time;(b/'vposer_fit').rename(b/f'vposer_fit_fallback_before_refit_{time.strftime("%m%d_%H%M%S")}')
 shutil.copytree(b/'a/candidate_0000',b/'vposer_fit',dirs_exist_ok=True)
 entries=[]
 for stage in ['initial','vposer']:
  for f in frames:
   path=initial/f"frame_{f['frame']:04d}.npz" if stage=='initial' else b/'a/candidate_0000'/f"frame_{f['frame']:04d}.npz"
   entries.append(dict(stage=stage,frame=f['frame'],path=str(path),targets=f['targets']))
 dump(b/'pose_render_entries.json',entries);dump(b/'first_fit_status.json',dict(status='completed',refinement_executed=False,frames=len(frames),evaluation=result['evaluation'],initialization=result['initialization']));print('FIRST_FIT_COMPLETE_NO_REFINEMENT',len(frames),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);a=p.parse_args();assert hsi_paths.on_compute();main(a.folder.resolve())
