"""Prepare fresh guidance plans; no old results, coordinates or poses."""
import hsi_paths
import json,os,sys,subprocess,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from hsi.canonical_motion.run_batch import prepare,dump,ENVS
if __name__=='__main__':
 assert hsi_paths.on_compute()
 out=Path(sys.argv[1]).resolve();names=sys.argv[2:] or sorted(p.name for p in (Path(hsi_paths.EXAMPLES)).iterdir() if (p/'motion_prompt.txt').exists())
 state=prepare(out,names);state.update(version='guided_procedural_draft_v2_first_fit_only',scope='guidance plan, procedural draft, draft video, original verification, keyframes, first VPoser fit; NO refinement',status='planning');lock=threading.Lock()
 for name in names:
  p=out/name/'config.json';cfg=json.loads(p.read_text());cfg.update(version='guided_procedural_draft_v2',draft_frames=120,max_refinement_proposals=0,scope='motion_draft_and_first_vposer_fit',refinement_policy='disabled_by_user',final_render=dict(stages=['initial','vposer'],views=['reference'],resolution=[1024,768],human_masks=True),draft_video_required=True);dump(p,cfg)
 dump(out/'batch_status.json',state)
 def work(name):
  f=out/name;inputs=json.loads((f/'inputs.json').read_text());(f/'logs').mkdir(exist_ok=True)
  # the scan's camera-ray grid (plan-independent, ~1 min Blender) measured once per example before planning; a failure only drops the points
  # from the planner input (recorded in logs/scene_prepare.log)
  meas=f/'scene_prepare'/name/'scene_measurements.json'
  if os.environ.get('PLANNER_SCENE_POINTS','1')!='0' and not meas.exists():
   with (f/'logs/scene_prepare.log').open('w') as log:
    subprocess.run([ENVS['blender'],'-u',str(ROOT/'hsi/prepare_direct_pose_scene.py'),'--output-dir',str(f/'scene_prepare'),'--example',name,'--method','motion'],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
  points=['--scene-measurements',str(meas)] if os.environ.get('PLANNER_SCENE_POINTS','1')!='0' and meas.exists() else []
  with (f/'logs/planner.log').open('w') as log:
   r=subprocess.run([ENVS['agent'],'-u',str(ROOT/'hsi/interaction_planner/plan.py'),'--image',inputs['image'],'--action-file',str(f/'action.txt'),'--output-dir',str(f/'planner'),'--max-attempts','3',*points],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)   # 3 attempts (was 2); only structural breakage retries
  with lock:
   state['examples'][name]=dict(status='planned' if r.returncode==0 else 'planner_failed',exit_code=r.returncode);dump(out/'batch_status.json',state)
  print('PLAN',name,r.returncode,flush=True)
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(work,names))
 state['status']='plans_ready' if all(r['status']=='planned' for r in state['examples'].values()) else 'plans_partial';dump(out/'batch_status.json',state)
