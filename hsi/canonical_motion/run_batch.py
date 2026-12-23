"""Input folder of the planning stage of one example (used by guided_motion/plan_batch.py)."""
import hsi_paths
import hashlib,json,os
from pathlib import Path
import shutil,time
ROOT=Path(__file__).resolve().parents[2]
ENVS={k:hsi_paths.python(k) for k in ('agent','gvhmr','blender')}

def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)

def move_aside_unplanned(out,plans):
    """an output folder of an earlier run that holds NO finished plan (`plans` = the plan files it would
    have) is moved to <out>_before_rerun_<MMDD_HHMMSS> so the same key can be retried; one with a plan is still refused (FileExistsError)."""
    if not out.exists():return None
    kept=[p for p in plans if p.exists()]
    if kept:raise FileExistsError(f'{out} exists and holds a plan ({kept[0]}); use a new key')
    to=out.with_name(out.name+'_before_rerun_'+time.strftime('%m%d_%H%M%S'));shutil.move(str(out),str(to));print('OUTPUT_MOVED_ASIDE',out,'->',to,flush=True);return to

def prepare(out,names):
    move_aside_unplanned(out,[out/n/'planner/interaction_plan.json' for n in names]+sorted(out.glob('*/planner/interaction_plan.json')))
    out.mkdir(parents=True,exist_ok=False)
    state=dict(version='canonical_batch_s1_s7_v1',status='prepared_not_started',scope='S1-S7; initial/refined RGB, masks and camera are output attachments; no S8',previous_experiment_data_used=False,example_count=len(names),examples={})
    for name in names:
        source=Path(hsi_paths.EXAMPLES)/name;info=json.loads((source/'scene_info.json').read_text())
        image=source/info['image']['name'];action=source/'motion_prompt.txt'
        # PLAN_ACTION_FILE replaces the example's motion_prompt.txt for this run only
        if os.environ.get('PLAN_ACTION_FILE'):action=Path(os.environ['PLAN_ACTION_FILE'])
        folder=out/name;folder.mkdir();shutil.copy2(action,folder/'action.txt')
        data=dict(example=name,image=str(image),mesh=info['paths']['mesh']['path'],action_source=str(action),action=action.read_text(),image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),scene_info=str(source/'scene_info.json'),previous_targets_used=False,previous_plans_used=False)
        if not Path(data['mesh']).exists():raise FileNotFoundError(data['mesh'])
        dump(folder/'inputs.json',data)
        config=dict(workflow='README.md',version='1.8-s7-batch',scope='refined_keyframes',example=name,action_file=str(folder/'action.txt'),original_image=str(image),fps=30,draft_frames=300,gender='male',shape='zero',world_units='metres',world_up='+Z',keyframe_count=5,max_keyframes=8,solver_workers=4,solver_threads=1,solver='optimize_sparse_pose.SparsePoseProblem + optimize; latent-only',adam_iterations=500,adam_lr=.03,lbfgs_iterations=50,lambda_prior=.001,lambda_orient=.0001,pelvis_weight=5,palm_weight=1,sole_weight=1,fine_constraints=dict(point=dict(weight=1,tolerance_m=.06),direction=dict(weight=.0025,tolerance=.5),contact=dict(weight=1,tolerance_m=.05)),max_refinement_proposals=1,max_structural_attempts_per_model_stage=2,hand_articulation='neutral',previous_targets_used=False,previous_plans_used=False,previous_anchor_caches_used=False,continuous_refined_motion=False,refinement_policy='one_attempt_per_hypothesis',defer_final_render=True,zip_output=False,required_object_motion=(name=='move_chair'),final_render=dict(stages=['initial','refined'],views=['side'],resolution=[1024,768],shared_camera_across_hypotheses=True,camera_position='Original calibrated camera, re-aimed once to the union of this example poses',human_masks=True,camera_in_each_render_folder=True))
        dump(folder/'config.json',config);state['examples'][name]=dict(status='prepared')
    dump(out/'batch_status.json',state)
    dump(out/'external_model_scope.json',dict(destination='Anthropic Claude Opus via logged-in Claude subscription (claude_agent_sdk)' if os.environ.get('WORKFLOW_AGENT','opus').strip().lower()=='opus' else 'OpenAI model service via currently logged-in Codex CLI, configured model',agent=os.environ.get('WORKFLOW_AGENT','opus'),stages=['semantic planner','grounding interpretation','contact locations','draft numerical compiler','visual report and target revision'],data=['original scene images','action text','current-run scene geometry measurements','current-run body/scene renderings','current-run poses, targets and numerical reports'],examples=names,not_started=True))
    return state
