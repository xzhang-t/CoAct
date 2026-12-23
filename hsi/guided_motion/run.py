"""Guidance plan -> executable procedural draft/video -> verification -> first VPoser.
Never invokes run_refinement or target-revision code. Reuses the active holder.
"""
import hsi_paths
import argparse,json,os,re,sys,subprocess,time,shutil,traceback,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from hsi.canonical_motion.model_stages import dump
from hsi.canonical_motion.hypothesis_search import assignments,branch_plan
from hsi.guided_motion.fixed_pose_policy import can_fit,local_repair,require_redraft_allowed,queue_key,repair_queue,rejected,require_not_rejected
from hsi.guided_motion import surface_repair_policy as surface_policy
from hsi.guided_motion.scene_in_body_check import blocked as collision_blocked
from hsi.guided_motion import execution_repair
from hsi.interaction_planner import replan as plan_replan
ENVS={n:hsi_paths.python(n) for n in ['agent','blender','gvhmr']}
def read(p):return json.loads(p.read_text())
import threading
STATUS_LOCK=threading.Lock()
def dump_status(path,state):
 # hypotheses run in threads; execution_status.json is written whole and atomically
 with STATUS_LOCK:tmp=path.with_name(path.name+f'.tmp{threading.get_ident()}');dump(tmp,state);os.replace(tmp,path)
DRY=os.environ.get('DRAFT_DRY_RUN')   # dry run of the scheduling only: stages sleep, verify passes for hypothesis_0000
def stage(b,key,env,script,*args):
 if DRY:
  t0=time.time();time.sleep(float(DRY));(b/'draft'/json.loads((b/'run_config.json').read_text())['example']).mkdir(parents=True,exist_ok=True)
  if key.startswith('verify'):dump(b/'validation.json',dict(passed=b.name=='hypothesis_0000',visual=dict(passed=False),numerical={}))
  with STATUS_LOCK:
   with (b.parent.parent.parent/'dry_run_stages.jsonl').open('a') as f:f.write(json.dumps(dict(h=b.name,stage=key,start=t0,end=time.time()))+'\n')
  return
 logs=b/'logs';logs.mkdir(exist_ok=True);cmd=[ENVS[env],'-u',str(ROOT/script),*map(str,args)];dump(logs/(key+'_command.json'),cmd)
 dump(b/'stage_status.json',dict(stage=key,status='running',time=time.time()));start=time.monotonic()
 with (logs/(key+'.log')).open('w') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 dump(logs/(key+'_execution.json'),dict(returncode=r.returncode,seconds=time.monotonic()-start))
 dump(b/'stage_status.json',dict(stage=key,status='failed' if r.returncode else 'completed',time=time.time(),returncode=r.returncode,seconds=time.monotonic()-start))
 if r.returncode:raise RuntimeError(f'{key} failed: '+(logs/(key+'.log')).read_text()[-2500:])
 print(b.parent.parent.name,b.name,key,'DONE',flush=True)
SCENE_INPUTS=['original_scene.blend','scene_measurements.json','object_scene_samples.json','reference_camera.json','action.txt','inputs.json','contact_surface_assets.json','contact_surface_assets','surface_prediction']
DRAFT_B=['validation.json','validation.md','draft_error.json','draft_preview_poses','draft_review_entries.json','case.json','draft_review_selection.json','surface_repair_status.json','draft_stage_repairs.json','draft_content_repair.json','review_execution_error.json']
def preserve_attempt(b,attempt,cfg,dest=None):
 dest=dest or b/'failed_draft_attempts'/f'attempt_{attempt:02d}';dest.mkdir(parents=True,exist_ok=True);scene=b/'draft'/cfg['example'];moved=dict(scene=[],b=[])
 for p in list(scene.iterdir()):
  # the bake's scene validation.json would collide with the verification's b/validation.json
  if p.name not in SCENE_INPUTS:shutil.move(str(p),dest/('bake_validation.json' if p.name=='validation.json' else p.name));moved['scene'].append(p.name)
 # also the review selection + sheets (an archived attempt can be restored as best_effort; fit.py checks the selection hash)
 for name in DRAFT_B+[p.name for p in b.glob('draft_representative_sheet_*.jpg')]:
  p=b/name
  if p.exists():shutil.move(str(p),dest/name);moved['b'].append(name)
 old=json.loads((dest/'archive_manifest.json').read_text()) if (dest/'archive_manifest.json').exists() else dict(scene=[],b=[])
 dump(dest/'archive_manifest.json',dict(old,scene=old['scene']+moved['scene'],b=old['b']+moved['b']));return dest

def author_stage(b,attempt):
 """Retry execution of saved source once; never hide another motion author call."""
 try:stage(b,f'author_{attempt}','gvhmr','hsi/guided_motion/author.py','--folder',b,'--attempt',attempt);return
 except RuntimeError as e:err=str(e)
 folder=b/'authoring'/f'attempt_{attempt:02d}'
 if not (folder/'output.json').exists():raise RuntimeError(err)
 dump(folder/'execution_retry.json',dict(attempt=attempt,error=err[-3000:],new_author_calls=0))
 stage(b,f'author_{attempt}_resume','gvhmr','hsi/guided_motion/author.py','--folder',b,'--attempt',attempt,'--resume')

COMPLETION_SCOPE='Every surface this plan contacts, both supports (floors, steps, rungs, mattresses, pedals) and grasped parts (rails, stiles, ladder sides, handles, bar hoods, shelf lips): add a slab only where that surface is missing or fragmented in the scan. Never add slabs for seats or saddles that the body sits on or straddles (a box is blunter than the real seat). Preserve uncertainty and avoid unrelated geometry.'
def shared_completion(b,cfg,scene):
 """Per-example contact-surface completion (see prepare_scene). Raises when the shared completion failed (caller falls back to the raw scan)."""
 ex=b.parent.parent;shared=ex/'surface_completion';shared.mkdir(exist_ok=True)
 with (shared/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if not (shared/'contact_surface_assets.json').exists() and not (shared/'error.json').exists():
   if (shared/'surface_prediction').exists():shutil.move(str(shared/'surface_prediction'),shared/f'surface_prediction_failed_{time.strftime("%m%d_%H%M%S")}')
   plan=ex/'planner/interaction_plan.json'
   try:stage(b,'contact_surface_completion','agent','hsi/predict_contact_surfaces.py','--folder',scene,'--plan',plan if plan.exists() else b/'planner/interaction_plan.json',
             '--destination',shared,'--scope',cfg.get('surface_completion_scope',COMPLETION_SCOPE))
   except Exception as e:
    dump(shared/'error.json',dict(error=str(e)[-6000:],computed_by=b.name,time=time.time()));raise
   dump(shared/'provenance.json',dict(computed_by=b.name,scene=str(scene),plan=str(plan),time=time.time()))
  if (shared/'error.json').exists():raise RuntimeError('shared surface completion failed (reused, not retried): '+read(shared/'error.json')['error'][-1500:])
 for n in ['contact_surface_assets.json','contact_surface_assets']:
  if (scene/n).exists():shutil.move(str(scene/n),scene/f'{n}_before_shared_{time.strftime("%m%d_%H%M%S")}')
 shutil.copy2(shared/'contact_surface_assets.json',scene/'contact_surface_assets.json')
 if (shared/'contact_surface_assets').exists():shutil.copytree(shared/'contact_surface_assets',scene/'contact_surface_assets')
 dump(scene/'surface_completion_source.json',dict(shared=str(shared),parts=len(read(shared/'contact_surface_assets.json').get('parts',[]))))

def shared_object_samples(b,cfg,scene):
 """object-focused author samples (object_scene_samples.py:
 VLM box + SAM mask + GT depth -> mesh samples per plan object, occluded faces included, sparse background), ONE per example under a
 file lock like the shared completion; the objects are the union over all hypotheses' plans (author.py keeps its own + background).
 Raises when it failed (caller keeps the full-scene view samples)."""
 ex=b.parent.parent;shared=ex/'object_samples';shared.mkdir(exist_ok=True)
 with (shared/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if not (shared/'object_scene_samples.json').exists() and not (shared/'error.json').exists():
   plans=sorted(ex.glob('hypotheses/*/planner/interaction_plan.json')) or [b/'planner/interaction_plan.json']
   try:stage(b,'object_scene_samples','agent','hsi/object_scene_samples.py','--folder',scene,'--plan',*plans,'--destination',shared)
   except Exception as e:
    dump(shared/'error.json',dict(error=str(e)[-6000:],computed_by=b.name,time=time.time()));raise
  if (shared/'error.json').exists():raise RuntimeError('shared object samples failed (reused, not retried): '+read(shared/'error.json')['error'][-1500:])
 shutil.copy2(shared/'object_scene_samples.json',scene/'object_scene_samples.json')

def prepare_scene(b,cfg):
 """prepare (scene import + measurements), then the contact-surface completion. Returns the warnings to record in the outcome.
 a completion error (Opus
 call, per-slab asserts, surface_prediction/ left by a crash) no longer kills the hypothesis: the author runs on the raw scan
 (author.py skips an absent contact_surface_assets.json); the error is kept in surface_completion_error.json + the outcome."""
 scene=b/'draft'/cfg['example'];warn={}
 stage(b,'prepare','blender','hsi/prepare_direct_pose_scene.py','--output-dir',b/'draft','--example',cfg['example'],'--method','motion')
 # Completion is on by default; set complete_contact_surfaces=false to skip it. ONE completion per example, shared by its hypotheses: the
 # scene is the same, only the set of contacted surfaces differs, so the model gets the example plan (all hypotheses' contacts) once; the
 # first hypothesis computes <example>/surface_completion/ under a file lock, the others reuse it (also a recorded failure: no second call).
 # Each hypothesis copies the shared contact_surface_assets(.json) into its own draft scene, the format downstream is unchanged. the
 # up-front completion is OFF by default; missing surfaces are completed locally after authoring (surface_repair, focus-cropped samples) or
 # on the author's request. upfront_surface_completion=true restores it.
 if cfg.get('complete_contact_surfaces',True) and cfg.get('upfront_surface_completion',os.environ.get('UPFRONT_SURFACE_COMPLETION','0')=='1'):
  try:shared_completion(b,cfg,scene)
  except Exception as e:
   err=str(e)[-3000:];warn['surface_completion_error']=err;warn['surface_completion']='failed; draft authored on the raw scan without contact_surface_assets.json'
   for n in ['contact_surface_assets.json','contact_surface_assets']:   # a partial result must not be picked up by author.py / run_draft_keyframes.sh
    if (scene/n).exists():shutil.move(str(scene/n),scene/f'partial_{n}')
   dump(b/'surface_completion_error.json',dict(error=str(e)[-6000:],traceback=traceback.format_exc()[-4000:],time=time.time()));print('SURFACE_COMPLETION_FALLBACK',b,err[-300:],flush=True)
 # author samples: 'object' (object_scene_samples.py) or 'view' (the full-scene camera grid of scene_measurements.json). A failure falls
 # back to the view samples and is recorded (a stage never kills a case).
 if cfg.get('scene_samples',os.environ.get('SCENE_SAMPLES','object'))=='object':
  try:shared_object_samples(b,cfg,scene)
  except Exception as e:
   warn['object_samples_error']=str(e)[-3000:];warn['object_samples']='failed; author uses the full-scene view samples'
   if (scene/'object_scene_samples.json').exists():shutil.move(str(scene/'object_scene_samples.json'),scene/'partial_object_scene_samples.json')
   print('OBJECT_SAMPLES_FALLBACK',b,str(e)[-300:],flush=True)
 return warn

def check_draft(b,cfg,attempt,resume=False):
 """Local surface completion/grounding precedes baking and visual verification.
 A crash in this local dependency is not a reason to spend another author attempt.
 """
 try:
  stage(b,f'surface_repair_{attempt}','gvhmr','hsi/guided_motion/surface_repair.py','--folder',b,'--attempt',attempt)
 except Exception as e:
  report=dict(status='unresolved',attempt=attempt,error=str(e),author_attempts_added=0)
  dump(b/'surface_repair_status.json',report);dump(b/'validation.json',surface_policy.blocked(report,[],str(e)));return
 if not execution_repair.execute(b,cfg,attempt,stage,resume=resume):return
 v=read(b/'validation.json')
 if v.get('next_action')=='repair_draft_content':content_repair(b,cfg,attempt)

def content_repair(b,cfg,attempt,resume=False):
 """Bounded frame/control patch, followed by the same surface, bake and review chain.
 resume=True continues a pass that crashed (failed_stage content_repair): the patch is redone only when it
 has no saved result or saved an error (local_content_repair.propose allows one retry), otherwise only its follow-up stages rerun."""
 done=read(b/'draft_content_repair.json') if (b/'draft_content_repair.json').exists() else {}
 spent=done.get('attempt')==attempt and done.get('attempted') and not done.get('error')
 if spent and not resume:return
 try:
  if not spent:stage(b,f'content_repair_{attempt}'+('_resume' if resume else ''),'gvhmr','hsi/guided_motion/local_content_repair.py','--folder',b,'--attempt',attempt)
  report=read(b/'draft_content_repair.json')
  if report.get('status')=='resolved':
   stage(b,f'surface_repair_{attempt}_after_content'+('_resume' if resume else ''),'gvhmr','hsi/guided_motion/surface_repair.py','--folder',b,'--attempt',attempt)
   execution_repair.execute(b,cfg,attempt,stage,resume=resume)
  elif report.get('status')=='unresolved' and not report.get('error'):
   # A fresh reviewer, not the patch author, decides whether a strategy conflict remains.
   stage(b,f'verify_{attempt}_after_local'+('_resume' if resume else ''),'agent','hsi/guided_motion/verify.py','--folder',b,'--attempt',attempt,'--recheck-existing')
 except Exception as e:dump(b/'validation.json',execution_repair.blocked('content_repair',attempt,e))

def surface_pending_outcome(b,cfg):
 v=read(b/'validation.json') if (b/'validation.json').exists() else {}
 if rejected(v):
  return dict(status='plan_rejected',draft_quality_passed=False,refinement_executed=False,
              next_action='reject_hypothesis',whole_draft_retry_allowed=False,
              plan_rejection=v['plan_rejection'],reason=v['reason'])
 if execution_repair.pending(v):
  return dict(status='draft_local_repair_pending',draft_quality_passed=False,refinement_executed=False,
              next_action=v['next_action'],failed_stage=v.get('failed_stage'),whole_draft_retry_allowed=False,
              reason=v.get('reason','Retain the draft; local correction is unresolved.'))
 if collision_blocked(v):
  # was 'draft_pose_repair_pending', which is in READY (a fittable local-repair draft) although blocked_pose_repair refuses the fit
  # (require_ready): best_effort was skipped, resume scripts treated it as done and the director's abc_keyframes raised. Own status, not in
  # READY: the draft is retained, nothing fits it.
  return dict(status='draft_collision_blocked',draft_quality_passed=False,refinement_executed=False,
              next_action=v['next_action'],whole_draft_retry_allowed=False,contact_pose_repairs=repair_queue(v),
              reason='Retain the draft; severe collision or its review/dependencies require local resolution, never whole-motion redraft.')
 if surface_policy.pending(v):
  return dict(status='draft_surface_repair_pending',draft_quality_passed=False,refinement_executed=False,
              video=str(b/'draft'/cfg['example']/'output.mp4'),surface_repairs=v.get('surface_repairs'),
              next_action='repair_contact_surfaces',whole_draft_retry_allowed=False,reason=v['reason'])

def surface_redraft_ok(pending,b):
 """the one automatic re-author after an unresolved contact-surface check (draft attempt 1 only). Only when the local
 completion/grounding pass RAN and judged the contacts unresolved; a crashed/errored pass resumes instead (execution failure, not a
 bad draft). SURFACE_REDRAFT=0 = old stop."""
 if pending.get('status')!='draft_surface_repair_pending' or os.environ.get('SURFACE_REDRAFT','1')=='0':return False
 v=read(b/'validation.json') if (b/'validation.json').exists() else {}
 return not v.get('surface_repair_error') and (v.get('surface_repairs') or {}).get('status')=='unresolved'

def surface_redraft_evidence(b):
 """Puts a compact list of the off-surface contacts at the top of validation.json (the attempt-2 author reads it as CURRENT-RUN FAILURE).
 WW2 ladder h0/h1: the author interpolated an unmeasured rung at z 2.19 (lowest real rung top 2.65); both feet stood on it."""
 v=read(b/'validation.json');sr=v.get('surface_repairs') or {};rows=[]
 for c in ((sr.get('after') or {}).get('off_surface') or []):
  rows.append({k:c.get(k) for k in ('frame','contact_id','feature','target_world','nearest_surface_world','gap_m','geometry_status')})
 ev=[dict(frame=c.get('frame'),contact_id=c.get('contact_id'),evidence=str(c.get('evidence',''))[:600]) for c in (sr.get('unresolved_contacts') or [])]
 v=dict(surface_redraft=dict(attempt=2,reason='Contact targets of attempt 1 are not on any measured scene surface (local completion/grounding could not resolve them).',
          off_surface_contacts=rows,repair_evidence=ev,
          instruction='Re-author with the SAME plan (phases, contacts, surfaces, sides). Put every contact on a MEASURED sample of its planned '
                      'surface/side (an object sample within 2 cm); never infer, extrapolate or interpolate unmeasured geometry (e.g. assume evenly '
                      'spaced rungs or steps) -- pick from the samples that exist.'),**v)
 dump(b/'validation.json',v)

def dependency_pending(v):return rejected(v) or surface_policy.pending(v) or collision_blocked(v) or execution_repair.pending(v)

def local_plan_conflict(b,attempt):
 """the author's local control/coverage fixer reported a measured plan conflict (local_content_repair.check_conflict):
 reject the plan like an author infeasibility declaration so the batch's single replan runs, instead of a pending local repair that no
 local step can resolve. Returns True when the rejection was written."""
 p=b/'local_author_repair'/f'attempt_{attempt:02d}'/'summary.json'
 r=read(p) if p.exists() else {}
 c=r.get('plan_conflict')
 if r.get('status')=='resolved' or not c:return False
 reason='Local author repair found the plan impossible in the measured scene: '+c['evidence']
 dump(b/'validation.json',dict(passed=False,next_action='reject_hypothesis',whole_draft_retry_allowed=False,continuation_allowed=False,attempt=attempt,
      reason=reason,plan_rejection=dict(author=dict(contact_ids=c['contact_ids'],reason=r.get('reason') or c['evidence']),numerical_failures=[],
      coverage_issues=r.get('issues',[]),phase_ids=c['phase_ids'],basis='Local author repair plan conflict corroborated by the plan-coverage check')))
 print('LOCAL_PLAN_CONFLICT_REJECTED',b.name,reason[:300],flush=True);return True

def reach_precheck(b,cfg,scene):
 """before the author, the contacts each phase holds together must
 be reachable by one body (reach_check.py: closest measured object samples vs the stretched SMPL-X chain; <1 s, no model call). A clear
 failure rejects the plan exactly like an author declaration does, so the batch's single replan runs without spending an author call.
 Skipped without object samples or with reach_check=false / REACH_CHECK=0. Returns False when the plan was rejected."""
 if not cfg.get('reach_check',os.environ.get('REACH_CHECK','1')!='0') or not (scene/'object_scene_samples.json').exists():return True
 from hsi.guided_motion import reach_check
 from hsi import body_contact_registry as bcr
 if not bcr.enabled():return True
 try:r=reach_check.check(read(b/'planner/interaction_plan.json'),read(scene/'object_scene_samples.json')['samples'],bcr.patch_definitions())
 except Exception as e:dump(b/'reach_check.json',dict(passed=None,error=str(e)[-2000:]));return True   # a failed check never stops a case
 dump(b/'reach_check.json',r)
 if r['passed']:return True
 reason='Measured reach pre-check: '+'; '.join(f['text'] for f in r['failures'])
 dump(b/'validation.json',dict(passed=False,next_action='reject_hypothesis',whole_draft_retry_allowed=False,continuation_allowed=False,
      reason=reason,plan_rejection=dict(author=None,numerical_failures=[],reach_check=r,phase_ids=r['phase_ids'],basis=reason)))
 print('REACH_PRECHECK_REJECTED',b.name,reason[:300],flush=True);return False

def branch(b,cfg):
 scene=b/'draft'/cfg['example'];warn=prepare_scene(b,cfg)
 if not reach_precheck(b,cfg,scene):return dict(surface_pending_outcome(b,cfg),**warn)
 passed=False
 for attempt in [1,2]:
  try:
   author_stage(b,attempt)
   check_draft(b,cfg,attempt)
   pending=surface_pending_outcome(b,cfg)
   if pending and attempt==1 and surface_redraft_ok(pending,b):
    # attempt 1 left contacts off any measured surface after the local completion/grounding pass -> ONE whole re-author (attempt 2) with the
    # off-surface contacts summarised; attempt 2 is final.
    surface_redraft_evidence(b);evidence={n:read(b/n) for n in ['validation.json','draft_error.json'] if (b/n).exists()};preserve_attempt(b,attempt,cfg)
    for n,data in evidence.items():dump(b/n,data)
    print('SURFACE_REDRAFT',b.name,'attempt 2',flush=True);continue
   if pending:return dict(pending,**warn)
   if can_fit(read(b/'validation.json')):passed=True;break
  except Exception as e:
   dump(b/'draft_error.json',dict(error=str(e),attempt=attempt))
   pc=local_plan_conflict(b,attempt)
   if not pc and author_local_redraft_ok(e,attempt,b):   # the single redraft budget (see author_local_redraft_ok)
    author_local_redraft_evidence(b,e);evidence={n:read(b/n) for n in ['validation.json','draft_error.json'] if (b/n).exists()};preserve_attempt(b,attempt,cfg)
    for n,data in evidence.items():dump(b/n,data)
    print('AUTHOR_LOCAL_REDRAFT',b.name,'attempt 2',flush=True);continue
   if not pc:dump(b/'validation.json',execution_repair.blocked('author',attempt,e))
   return dict(surface_pending_outcome(b,cfg),**warn)
  if attempt==1:
   # a failed verify that forbids a whole redraft (local repair exhausted, no strategy conflict) used to raise here, outside the try, and
   # the hypothesis was recorded as a crash ('failed'). It is draft_failed (a best_effort candidate).
   try:require_redraft_allowed(read(b/'validation.json'))
   except ValueError as e:return dict(status='draft_failed',refinement_executed=False,draft_quality_passed=False,video=str(scene/'output.mp4'),whole_draft_retry_allowed=False,next_action=read(b/'validation.json').get('next_action'),reason=f'Draft did not pass; no second author attempt: {e}',**warn)
   # Keep failure evidence accessible to author attempt 2; archive heavy outputs.
   evidence={n:read(b/n) for n in ['validation.json','draft_error.json'] if (b/n).exists()};preserve_attempt(b,attempt,cfg)
   for n,data in evidence.items():dump(b/n,data)
 if not passed:return dict(status='draft_failed',refinement_executed=False,video=str(scene/'output.mp4'),reason='Draft did not pass original-scope checks after two authoring attempts; no VPoser keyframes extracted',**warn)
 return dict(draft_ready(b,cfg),**warn)

def repair_existing(out,example,hid):
 """Resume this hypothesis's failed stage (see _repair_existing). Marks the hypothesis as resuming for resume_best_effort."""
 # one repair per hypothesis at a time (a manual repair and the Director's repair_draft must not interleave)
 with (out/example/'hypotheses'/hid/'.repair_existing.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  mark=out/example/'hypotheses'/hid/RESUME_MARK;mark.write_text(json.dumps(dict(pid=os.getpid(),host=os.uname()[1],time=time.time())))
  try:return _repair_existing(out,example,hid)
  finally:mark.unlink(missing_ok=True)

def _repair_existing(out,example,hid):
 """Resume this hypothesis's failed stage; a new author attempt only as branch would (attempt 2 after an allowed redraft)."""
 b=out/example/'hypotheses'/hid;cfg=read(b/'run_config.json');v=read(b/'validation.json')
 saved_outcome=read(b/'outcome.json') if (b/'outcome.json').exists() else {}
 if rejected(v):return dict(saved_outcome,**surface_pending_outcome(b,cfg))
 if can_fit(v) and saved_outcome.get('status') in READY and not saved_outcome.get('first_fit_error'):
  return saved_outcome
 attempt=v.get('attempt') or max(attempt_numbers(b) or [1])
 if not v.get('failed_stage') and not can_fit(v) and (b/'draft_stage_repairs.json').exists():
  checkpoints=read(b/'draft_stage_repairs.json')
  if 'verify' in checkpoints.get('stages',{}):checkpoints['stages']['verify']['status']='pending'
  dump(b/'draft_stage_repairs.json',checkpoints)
 if v.get('failed_stage')=='author':
  call=b/'authoring'/f'attempt_{attempt:02d}'
  if not (call/'output.json').exists() and not list(call.glob('response_*.txt')):
   # the call itself failed before any motion source existed, so repeating THIS attempt's call is an execution retry (same attempt number),
   # not a new author attempt. The empty call folder is kept aside; a saved response is never replaced (that path below still only replays
   # it).
   if call.exists():call.rename(call.parent/f'{call.name}_failed_call_{time.strftime("%m%d_%H%M%S")}')
   dump(b/'author_call_retry.json',dict(attempt=attempt,reason='author call produced no response',previous_error=str(v.get('error',''))[-2000:],time=time.time()))
   try:stage(b,f'author_{attempt}_call_retry','gvhmr','hsi/guided_motion/author.py','--folder',b,'--attempt',attempt)
   except Exception as e:
    dump(b/'validation.json',execution_repair.blocked('author',attempt,e))
    r=surface_pending_outcome(b,cfg)
   else:check_draft(b,cfg,attempt);r=surface_pending_outcome(b,cfg)
  else:
   # --resume reuses the recorded source and its bounded local patch, not a new motion response.
   try:stage(b,f'author_{attempt}_resume','gvhmr','hsi/guided_motion/author.py','--folder',b,'--attempt',attempt,'--resume')
   except Exception as e:
    pc=local_plan_conflict(b,attempt)
    if not pc and author_local_redraft_ok(e,attempt,b) and max(attempt_numbers(b) or [1])==1:   # single redraft budget
     dump(b/'draft_error.json',dict(error=str(e),attempt=attempt));author_local_redraft_evidence(b,e)
     print('AUTHOR_LOCAL_REDRAFT',b.name,'attempt 2 (resume)',flush=True);r=second_author_attempt(b,cfg)
    else:
     if not pc:dump(b/'validation.json',execution_repair.blocked('author',attempt,e))
     r=surface_pending_outcome(b,cfg)
   else:check_draft(b,cfg,attempt,resume=True);r=surface_pending_outcome(b,cfg)
 elif v.get('failed_stage')=='content_repair':
  # check_draft only enters content repair on next_action repair_draft_content, so a crashed pass (blocked record, next_action
  # repair_draft_stage) was never resumed. Continue exactly that pass.
  content_repair(b,cfg,attempt,resume=True);r=surface_pending_outcome(b,cfg)
 else:check_draft(b,cfg,attempt,resume=True);r=surface_pending_outcome(b,cfg)
 if not r:
  v=read(b/'validation.json')
  r=draft_ready(b,cfg) if can_fit(v) else dict(status='draft_failed',next_action=v.get('next_action'),whole_draft_retry_allowed=v.get('whole_draft_retry_allowed'),draft_quality_passed=False)
 # branch gives a hypothesis a second author attempt when (and only when) the first verdict allows a whole redraft; a resumed attempt 1
 # ended at draft_failed without it. Same rule here (require_redraft_allowed), still at most 2 attempts.
 if r.get('status')=='draft_failed' and attempt==1 and max(attempt_numbers(b) or [1])==1:
  try:require_redraft_allowed(read(b/'validation.json'))
  except ValueError:pass
  else:r=second_author_attempt(b,cfg)
 elif attempt==1 and max(attempt_numbers(b) or [1])==1 and surface_redraft_ok(r,b):
  surface_redraft_evidence(b);print('SURFACE_REDRAFT',b.name,'attempt 2 (resume)',flush=True);r=second_author_attempt(b,cfg)   # same single re-author as branch
 old=read(b/'outcome.json') if (b/'outcome.json').exists() else dict(id=hid)
 if r.get('status') in READY:
  for key in ('first_fit_error','failed_stage','error','reason'):old.pop(key,None)
 old.update(r,local_stage_resume=True,local_stage_resume_finished_at=time.time());dump(b/'outcome.json',old)
 st=out/'execution_status.json'
 if st.exists():
  s=read(st)
  for x in s.get('examples',{}).get(example,{}).get('branches',[]):
   if x.get('id')==hid:x.clear();x.update(old)
  item=s.get('examples',{}).get(example,{})
  rows=item.get('branches',[])
  if rows:item['status']='completed' if all(x.get('status') in READY for x in rows) else 'running' if any(x.get('status')=='running' for x in rows) else 'partial'
  if s.get('examples') and all(x.get('status')=='completed' for x in s['examples'].values()):s['status']='completed'
  dump_status(st,s)
 if old.get('status') not in READY:resume_best_effort(out,example,hid)
 return old

LOCAL_UNRESOLVED='Local author control/coverage repair unresolved'
def author_local_redraft_ok(e,attempt,b):
 """the author's own control/coverage check
 failed and its local repair FINISHED unresolved (two proposals, reviewer feedback; not a crash) -> spend the hypothesis's single
 redraft budget (attempt 2), like the surface rule. Crashes/errored passes still only resume. AUTHOR_LOCAL_REDRAFT=0 = old stop."""
 if attempt!=1 or os.environ.get('AUTHOR_LOCAL_REDRAFT','1')=='0' or LOCAL_UNRESOLVED not in str(e):return False
 p=b/'local_author_repair'/'attempt_01'/'summary.json';r=read(p) if p.exists() else {}
 return r.get('status')=='unresolved' and not r.get('error') and not r.get('plan_conflict')

def author_local_redraft_evidence(b,e):
 """What attempt 2 reads as CURRENT-RUN FAILURE: the coverage issues, the local fixer's reason and the reviewer's evidence."""
 d=b/'local_author_repair'/'attempt_01';r=read(d/'summary.json')
 rev=[(read(q).get('semantic_review') or {}).get('evidence') for q in sorted(d.glob('summary*.json')) if (read(q).get('semantic_review') or {}).get('evidence')]
 dump(b/'validation.json',dict(passed=False,attempt=1,continuation_allowed=False,whole_draft_retry_allowed=True,next_action='author_redraft',
      author_local_redraft=dict(attempt=2,reason='Attempt 1 failed its own plan control/coverage check and the local repair could not fix it.',
          coverage_issues=r.get('issues',[]),local_repair_reason=r.get('reason'),reviewer_evidence=rev,error=str(e)[-1500:],
          instruction='Re-author with the SAME plan (phases, contacts, surfaces, sides). Each plan contact id keeps ONE consistent measured target '
                      'on its planned surface for its whole maintained span (never two different rungs/steps under one id) and is present on every '
                      'required frame; re-time steps instead of breaking a maintained contact.')))

def second_author_attempt(b,cfg):
 """Attempt 2 exactly as in branch: failure evidence stays readable for the author, heavy outputs are archived."""
 evidence={n:read(b/n) for n in ['validation.json','draft_error.json'] if (b/n).exists()};preserve_attempt(b,1,cfg)
 for n,data in evidence.items():dump(b/n,data)
 try:
  author_stage(b,2);check_draft(b,cfg,2)
  pending=surface_pending_outcome(b,cfg)
  if pending:return pending
  if can_fit(read(b/'validation.json')):return draft_ready(b,cfg)
 except Exception as e:
  dump(b/'draft_error.json',dict(error=str(e),attempt=2));dump(b/'validation.json',execution_repair.blocked('author',2,e))
  return surface_pending_outcome(b,cfg)
 return dict(status='draft_failed',refinement_executed=False,video=str(b/'draft'/cfg['example']/'output.mp4'),reason='Draft did not pass original-scope checks after two authoring attempts (resumed)')

def choose_best_effort(folder,cfg,records):
 """At least one usable draft per example: when no hypothesis is ready, continue the best failed draft
 (visual pass first, then smallest body-to-target error), labelled best_effort. Records are the hypotheses' outcome dicts (updated)."""
 if any(r.get('status') in READY or r.get('best_effort') for r in records):return None
 cands=[]
 for r in records:
  b=folder/'hypotheses'/r['id'];v=b/'validation.json'
  if v.exists() and (b/'draft'/cfg['example']/'output.blend').exists() and not dependency_pending(read(v)):
   d=read(v);cands.append(((not d['visual'].get('passed'),d['numerical'].get('max_anatomical_contact_error_m',9.)),r,b,d))
 if not cands:return None
 _,r,b,d=min(cands,key=lambda c:c[0])
 dump(b/'best_effort.json',dict(reason='no hypothesis passed draft checks',selected=r['id'],visual_passed=d['visual'].get('passed'),body_to_target_m=d['numerical'].get('max_anatomical_contact_error_m')))
 try:r.update(draft_ready(b,cfg,best_effort=True) if not FIT_IN_DRAFT else finish_first_fit(b,cfg),best_effort=True,best_effort_reason=f"no hypothesis passed draft checks; best remaining draft (visual passed={d['visual'].get('passed')}, body-to-target {d['numerical'].get('max_anatomical_contact_error_m',0)*100:.1f} cm)")
 except Exception as e:r.update(best_effort_error=str(e))
 dump(b/'outcome.json',r);return r

RESUME_MARK='.resume_running'
def resume_best_effort(out,example,hid):
 """repair-draft never ran the per-example best_effort choice, so an example whose hypotheses all ended
 unready after a resume had no draft for the optimization stage. The last resumed hypothesis of the example (no sibling still marked
 as resuming) makes the same choice as draft_example, under a file lock."""
 folder=out/example;hyps=folder/'hypotheses'
 with (hyps/'.best_effort.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  sibs=sorted(p for p in hyps.glob('hypothesis_*') if p.is_dir() and (p/'run_config.json').exists())
  if any((p/RESUME_MARK).exists() for p in sibs if p.name!=hid):print('BEST_EFFORT_DEFERRED',hid,'siblings still resuming',flush=True);return
  records=[dict(read(p/'outcome.json'),id=p.name) if (p/'outcome.json').exists() else dict(id=p.name,status='missing') for p in sibs]
  if any(r.get('status')=='running' for r in records):return
  chosen=choose_best_effort(folder,read(hyps/hid/'run_config.json'),records)
 if not chosen:return
 print('BEST_EFFORT_SELECTED',chosen['id'],chosen.get('status'),flush=True)
 st=out/'execution_status.json'
 if st.exists():
  s=read(st)
  for x in s.get('examples',{}).get(example,{}).get('branches',[]):
   if x.get('id')==chosen['id']:x.clear();x.update(chosen)
  dump_status(st,s)

# the DRAFT stage ends at a usable draft; the first VPoser fit (and its keyframe renders) is the first step of the OPTIMIZATION stage
# (run_draft_keyframes.sh / director abc_keyframes run `run.py --first-fit`). FIRST_FIT_IN_DRAFT=1 restores the old behaviour (fit inside
# the draft stage).
FIT_IN_DRAFT=os.environ.get('FIRST_FIT_IN_DRAFT','0')=='1'
READY={'completed_first_fit','draft_passed','draft_pose_repair_pending','draft_best_effort'}   # a draft the optimization stage may start from
def draft_ready(b,cfg,best_effort=False):
 if FIT_IN_DRAFT:return guarded_first_fit(b,cfg)
 if (b/'validation.json').exists():require_not_rejected(read(b/'validation.json'))
 v=read(b/'validation.json');scene=b/'draft'/cfg['example']
 r=dict(status='draft_best_effort' if best_effort else 'draft_pose_repair_pending' if local_repair(v) else 'draft_passed',refinement_executed=False,
        video=str(scene/'output.mp4'),blend=str(scene/'output.blend'),first_fit='pending: first step of the optimization stage',
        next_action='optimization: first fit -> A/B/C',draft_quality_passed=v.get('passed'))
 if v.get('surface_distance_exceptions'):r.update(surface_quality_status=v['surface_quality_status'],surface_distance_exceptions=v['surface_distance_exceptions'])
 if local_repair(v):r.update(pose_quality_status='contact_pose_repair_pending' if v.get('policy')=='contact_pose_repair_v2' else 'fixed_pose_repair_pending',**{queue_key(v):repair_queue(v)})
 return r

def guarded_first_fit(b,cfg):
 """+ an EXECUTION error of the first fit / keyframe renders (crash, exception -- never a pose-quality verdict; the fit has no quality gate) is
 retried once automatically (a completed latent fit is reused, only the renders are redone). A second error -> draft_fit_fallback.py: the
 completed fit is kept without renders, otherwise the draft poses are the A/B/C input (vposer_fit/fallback.json). The case continues as
 completed_first_fit + first_fit_fallback. Rule refusals (plan rejected, unresolved surface/collision dependency, draft not fittable) are
 not execution errors: they are raised before any attempt and never fall back."""
 if (b/'validation.json').exists():
  v0=read(b/'validation.json');require_not_rejected(v0);surface_policy.require_fit_allowed(v0)
  if not (can_fit(v0) or (b/'best_effort.json').exists() or ((b/'validation_relaxed.json').exists() and read(b/'validation_relaxed.json').get('passed'))):
   raise RuntimeError(f'{b.name}: the draft is not fittable (validation.next_action {v0.get("next_action")!r}); not an execution error, no fallback')
 scene=b/'draft'/cfg['example'];errors=[]
 for attempt in (1,2):
  try:
   result=finish_first_fit(b,cfg);break
  except Exception as e:
   errors.append(dict(attempt=attempt,error=str(e)[-6000:],traceback=traceback.format_exc()[-6000:],time=time.time()))
   dump(b/'first_fit_error.json',dict(errors[-1],attempts=errors));print('FIRST_FIT_FAILURE',attempt,b,str(e)[-300:],flush=True)
 else:
  try:
   stage(b,'first_fit_draft_fallback','gvhmr','hsi/guided_motion/draft_fit_fallback.py','--folder',b)
   fb=read(b/'vposer_fit/fallback.json')
   result=dict(status='completed_first_fit',refinement_executed=False,video=str(scene/'output.mp4'),blend=str(scene/'output.blend'),
               first_fit_fallback=dict(draft_pose_frames=fb['frames'],fit_kept_frames=fb['fit_kept'],reason=fb['reason'],errors=str(b/'first_fit_error.json')),
               renders=None)
  except Exception as e:
   # The fallback itself is a few numpy/SMPL-X lines; only an environment failure ends here. Keep the draft, report, the director can resume.
   dump(b/'first_fit_fallback_error.json',dict(error=str(e)[-6000:],traceback=traceback.format_exc()[-6000:],time=time.time()))
   v=read(b/'validation.json')
   return dict(status='draft_pose_repair_pending' if local_repair(v) else 'draft_passed',refinement_executed=False,video=str(scene/'output.mp4'),blend=str(scene/'output.blend'),first_fit_error=errors[-1]['error'][-3000:],reason='draft retained; first fit failed twice and the draft-pose fallback could not run',draft_quality_passed=v.get('passed'))
 v=read(b/'validation.json')
 if v.get('surface_distance_exceptions'):result.update(surface_quality_status=v['surface_quality_status'],surface_distance_exceptions=v['surface_distance_exceptions'])
 if errors and 'first_fit_fallback' not in result:result['first_fit_retried']=len(errors)
 # completed_first_fit describes execution, not quality; run_draft_keyframes.sh
 # uses that existing status to enter A/B/C. Keep quality explicitly separate.
 if local_repair(v):result.update(draft_quality_passed=False,pose_quality_status='contact_pose_repair_pending' if v.get('policy')=='contact_pose_repair_v2' else 'fixed_pose_repair_pending',**{queue_key(v):repair_queue(v)},next_action='abc_keyframes_then_contact_pose_repair')
 return result

def first_fit_only(out,example,hid):
 """rerun the first VPoser fit + keyframe renders of a hypothesis whose draft passed but whose
 fit failed (status draft_passed, first_fit_error.json): run.py --hypothesis H --first-fit [--example EX]. fit.py and the renders overwrite
 their outputs (mkdir exist_ok / dirs_exist_ok), nothing is moved aside; outcome.json + execution_status are updated like redraft."""
 b=out/example/'hypotheses'/hid;cfg=read(b/'run_config.json');r=read(b/'outcome.json') if (b/'outcome.json').exists() else dict(id=hid)
 if (b/'validation.json').exists():surface_policy.require_fit_allowed(read(b/'validation.json'))
 if not ((b/'validation.json').exists() and can_fit(read(b/'validation.json'))) and not (b/'best_effort.json').exists():raise RuntimeError(f'{hid}: the first fit needs a passed or explicitly repairable draft; outcome status {r.get("status")!r}')
 for k in ['first_fit_error','reason']:r.pop(k,None)
 r.update(guarded_first_fit(b,cfg),first_fit_rerun=True);dump(b/'outcome.json',r)
 st=out/'execution_status.json'
 if st.exists():
  s=read(st);recs=s.get('examples',{}).get(example,{}).get('branches',[])
  for x in recs:
   if x.get('id')==hid:x.clear();x.update(r)
  dump_status(st,s)
 print('FIRST_FIT_FINISHED',hid,r.get('status'),flush=True);return r

def first_fit_ready(b,cfg):
 """A completed same-input latent fit survives failures in downstream rendering."""
 try:
  import hashlib
  # draft poses written by draft_fit_fallback.py are not a completed latent fit
  if (b/'vposer_fit/fallback.json').exists() and read(b/'vposer_fit/fallback.json').get('frames'):return False
  status=read(b/'first_fit_status.json');selection=read(b/'draft_review_selection.json');case=read(b/'case.json')
  digest=hashlib.sha256((b/'draft'/cfg['example']/'planned_motion.npz').read_bytes()).hexdigest()
  ids=[e['frame'] for e in selection['events']]
  entries=read(b/'pose_render_entries.json')
  return status.get('status')=='completed' and bool(ids) and status.get('frames')==len(ids) and \
   selection['draft_sha256']==case['provenance']['draft_sha256']==digest and \
   sorted(e['frame'] for e in entries if e['stage']=='vposer')==sorted(ids) and \
   all(Path(e['path']).exists() for e in entries) and \
   all((b/'vposer_fit'/f'fit_{f:04d}'/'output_pose.npz').exists() for f in ids)
 except (OSError,ValueError,KeyError,TypeError):return False

def finish_first_fit(b,cfg):
 if (b/'validation.json').exists():surface_policy.require_fit_allowed(read(b/'validation.json'))
 if DRY:
  for k in ['vposer_first_fit','keyframe_rgb','keyframe_masks']:stage(b,k,'gvhmr','-')
  return dict(status='completed_first_fit',dry_run=True)
 reused=first_fit_ready(b,cfg)
 if not reused:stage(b,'vposer_first_fit','gvhmr','hsi/guided_motion/fit.py','--folder',b)
 else:
  # A partial render may contain corrupt PNGs; retain them as evidence and let
  # the renderer recreate only the missing files.
  from PIL import Image
  for sub in ['raw','mask_raw']:
   for image_path in (b/'keyframe_renders'/sub).rglob('*.png'):
    try:
     with Image.open(image_path) as im:im.verify()
    except Exception:
     dest=b/'keyframe_renders/invalid'/f'{time.time_ns()}_{image_path.name}';dest.parent.mkdir(parents=True,exist_ok=True);image_path.rename(dest)
 common=['--animated-scene',b/'draft'/cfg['example']/'output.blend','--folder',b,'--entries-json',b/'pose_render_entries.json','--views','reference','--width',1024,'--height',768,'--body-style','neutral','--hide-targets','--no-export','--threads',cfg['solver_workers'],'--samples',8,'--camera-info-view','reference']
 if not reused:common+=['--force']
 stage(b,'keyframe_rgb','blender','hsi/motion_refinement/render_experiment.py',*common,'--output-subdir','keyframe_renders/raw','--manifest-prefix','keyframe_','--camera-info',b/'keyframe_renders/camera.json')
 stage(b,'keyframe_masks','blender','hsi/motion_refinement/render_experiment.py',*common,'--mask-only','--output-subdir','keyframe_renders/mask_raw','--manifest-prefix','keyframe_mask_','--camera-info',b/'keyframe_renders/mask_camera.json')
 from PIL import Image
 import numpy as np
 for prefix,ismask in [('keyframe_',False),('keyframe_mask_',True)]:
  for e in read(b/(prefix+'render_manifest.json')):
   dest=b/'keyframe_renders'/e['stage'];dest.mkdir(exist_ok=True);name=f"frame_{e['frame']:04d}__reference"+('_mask' if ismask else '')+'.png';source=b/e['images']['reference']
   if ismask:
    pixels=np.asarray(Image.open(source).convert('L'));assert set(np.unique(pixels))<={0,255}
   shutil.copy2(source,dest/name);shutil.copy2(b/'keyframe_renders/camera.json',dest/'camera.json')
 assert read(b/'keyframe_renders/camera.json')==read(b/'keyframe_renders/mask_camera.json')
 return dict(status='completed_first_fit',refinement_executed=False,video=str(b/'draft'/cfg['example']/'output.mp4'),blend=str(b/'draft'/cfg['example']/'output.blend'),renders=str(b/'keyframe_renders'),vposer=read(b/'first_fit_status.json'))
KEEP_ON_REDRAFT={'run_config.json','planner','authoring','failed_draft_attempts','draft','draft_videos','draft_verification','logs','redraft_evidence.json','local_surface_repair'}
def attempt_numbers(b):
 return sorted({int(m.group(1)) for d in ['authoring','failed_draft_attempts'] if (b/d).exists() for p in (b/d).iterdir() for m in [re.match(r'attempt_(\d+)',p.name)] if m})
def score(v):
 # best-effort ranking: visual pass first, then body-to-target / drift
 n=v.get('numerical',{});return (not v.get('visual',{}).get('passed'),max(n.get('max_anatomical_contact_error_m',9.),(n.get('limb_drift') or {}).get('max_multi_contact_limb_drift_m',0.)))
def evidence_of(b):
 """Every earlier failure of this hypothesis, compact (verification summary/findings/checks/conflicts, crashes, best_effort)."""
 ev=[]
 for d in sorted([b]+[p for p in (b/'failed_draft_attempts').glob('attempt_*')] if (b/'failed_draft_attempts').exists() else [b]):
  item=dict(source=str(d.relative_to(b)) if d!=b else 'current')
  if (d/'validation.json').exists():
   v=read(d/'validation.json');n=v.get('numerical',{})
   item.update(attempt=v.get('attempt'),passed=v.get('passed'),failed_checks=[k for k,x in v.get('numerical_checks',{}).items() if not x],warnings=v.get('warnings'),
               visual_summary=v.get('visual',{}).get('summary'),findings=v.get('visual',{}).get('findings'),worst_contacts=[{k:c.get(k) for k in ('frame','contact_id','feature','error_m','ik_role')} for c in n.get('worst_contacts',[])[:6]],
               limb_drift_m=(n.get('limb_drift') or {}).get('max_multi_contact_limb_drift_m'),contact_conflicts=v.get('contact_conflicts') or (n.get('limb_drift') or {}).get('conflicts'),
               moving_asset_contact_failures=v.get('moving_asset_contact_failures'))  # author_lint.moving_asset_contacts
  if (d/'draft_error.json').exists():item['crash']=read(d/'draft_error.json').get('error','')[-1500:]
  if (d/'best_effort.json').exists():item['best_effort']=read(d/'best_effort.json')
  if len(item)>1:ev.append(item)
 for c in sorted((b/'authoring').glob('attempt_*_crashed*/crash.json')):ev.append(dict(source=str(c.parent.relative_to(b)),crash=read(c)['error'][-1500:]))
 return ev
def restore_attempt(b,dest,cfg):
 m=read(dest/'archive_manifest.json');scene=b/'draft'/cfg['example']
 for n in m['scene']:
  src=dest/('bake_validation.json' if n=='validation.json' else n)
  if src.exists():shutil.move(str(src),scene/n)
 for n in m['b']:
  if (dest/n).exists():shutil.move(str(dest/n),b/n)
 dump(dest/'restored.json',dict(to=str(b),time=time.time()))

def redraft(out,example,hid,attempts=2,hint=None):
 """re-author ONE hypothesis with the same plan. The current draft and
 its first-fit outputs go to failed_draft_attempts/attempt_NN (numbering continues), stale downstream folders (contacts, stageabc,
 video chain) are moved aside, every earlier failure is passed to the author (redraft_evidence.json), then author -> bake -> video
 -> verify up to `attempts` times; on pass the first VPoser fit runs. If nothing passes and no other hypothesis of the example
 passed or holds the best_effort label, the best attempt (incl. the old draft) is restored and fitted as best_effort."""
 folder=out/example;b=folder/'hypotheses'/hid;r=dict(id=hid,redraft=True,status='running');st=out/'execution_status.json'
 # Guard before moving ANY artifacts; the CLI enforces the same route as Director.
 if (b/'validation.json').exists():require_redraft_allowed(read(b/'validation.json'))
 # outcome.json + execution_status are ALWAYS written (finally), a crash is recorded as status 'failed' (+ previous_outcome when the old
 # outcome.json was not archived yet); a hypothesis that died in prepare / completion (no run_config / plan / scene_measurements) is
 # prepared here first (as main + prepare_scene) instead of asserting.
 def publish():
  dump(b/'outcome.json',r)
  if st.exists():
   try:
    s=read(st);recs=s.get('examples',{}).get(example,{}).get('branches',[])
    for x in recs:
     if x.get('id')==hid:x.clear();x.update(r)
    dump_status(st,s)
   except Exception as e:print('REDRAFT_STATUS_UPDATE_FAILED',hid,e,flush=True)
 try:
  warn={}
  if not (b/'run_config.json').exists():cfg=read(folder/'config.json');cfg['solver_workers']=3;cfg['max_refinement_proposals']=0;dump(b/'run_config.json',cfg);warn['run_config_rebuilt']=True
  cfg=read(b/'run_config.json');scene=b/'draft'/cfg['example'];nums=attempt_numbers(b);prev=max(nums or [0])
  if not (b/'planner/interaction_plan.json').exists():
   plan=read(folder/'planner/interaction_plan.json');dump(b/'planner/interaction_plan.json',branch_plan(plan,assignments(plan)[int(hid.split('_')[-1])]));warn['hypothesis_plan_rebuilt']=True
  if not (scene/'scene_measurements.json').exists():print('REDRAFT_PREPARE',hid,'no scene_measurements.json: prepare + completion first',flush=True);warn.update(prepare_scene(b,cfg),prepared_in_redraft=True)
  r.update(warn)
  evidence=evidence_of(b);carry={n:read(b/n) for n in ['validation.json','draft_error.json'] if (b/n).exists()}
  if (scene/'planned_motion.npz').exists() or any((b/n).exists() for n in DRAFT_B):
   dest=b/'failed_draft_attempts'/f'attempt_{prev:02d}'
   if (dest/'archive_manifest.json').exists() or (dest/'planned_motion.npz').exists():dest=b/'failed_draft_attempts'/f'attempt_{prev:02d}_pre_redraft_{time.strftime("%m%d_%H%M%S")}'
   preserve_attempt(b,prev,cfg,dest)
  else:dest=b/'failed_draft_attempts'/f'attempt_{prev:02d}_pre_redraft_{time.strftime("%m%d_%H%M%S")}';dest.mkdir(parents=True)
  extra=[p.name for p in b.iterdir() if p.name not in KEEP_ON_REDRAFT]
  for n in extra:shutil.move(str(b/n),dest/n)
  r.update(archived_previous=str(dest))
  if (b/'logs').exists():shutil.copytree(b/'logs',dest/'logs_before_redraft',dirs_exist_ok=True)
  m=read(dest/'archive_manifest.json') if (dest/'archive_manifest.json').exists() else dict(scene=[],b=[]);dump(dest/'archive_manifest.json',dict(m,first_fit_and_downstream=extra))
  run=out.parent;key=out.name;ts=time.strftime('%m%d_%H%M%S');moved_aside=[]
  for base in [run/'contacts'/key,run/'keyframe_abc'/key,run/'video_chains'/key]:
   for p in sorted(base.glob(hid+'*')) if base.exists() else []:
    if p.is_dir() and (p.name==hid or p.name.startswith(hid+'_')):
     to=base/'_before_redraft'/f'{p.name}_{ts}';to.parent.mkdir(exist_ok=True);shutil.move(str(p),to);moved_aside.append(str(to))
  # no earlier failure and no hint (a fresh hypothesis folder) -> no REDRAFT block in the author prompt
  if evidence or hint:dump(b/'redraft_evidence.json',dict(hypothesis=hid,previous_attempt=prev,archived_to=str(dest),director_hint=hint,earlier_failures=evidence))
  for n,data in carry.items():dump(b/n,data)
  tried=[];passed=False
  for k in range(attempts):
   attempt=prev+1+k;tried.append(attempt)
   try:
    author_stage(b,attempt)
    check_draft(b,cfg,attempt)
    pending=surface_pending_outcome(b,cfg)
    if pending:r.update(pending);break
    if can_fit(read(b/'validation.json')):passed=True;break
   except Exception as e:
    dump(b/'draft_error.json',dict(error=str(e),attempt=attempt));dump(b/'validation.json',execution_repair.blocked('author',attempt,e));r.update(surface_pending_outcome(b,cfg));break
   if k<attempts-1:
    require_redraft_allowed(read(b/'validation.json'))
    ev={n:read(b/n) for n in ['validation.json','draft_error.json'] if (b/n).exists()};preserve_attempt(b,attempt,cfg)
    for n,data in ev.items():dump(b/n,data)
    dump(b/'redraft_evidence.json',dict(read(b/'redraft_evidence.json'),earlier_failures=evidence_of(b)))
  # keep the plan assignment in outcome.json (make_contact_configs.py / run_draft_keyframes.sh read it); before, a redraft rewrote
  # outcome.json without it and abc_keyframes failed with KeyError 'assignment'. Source: the old outcome, else the plan.
  try:asg=read(dest/'outcome.json')['assignment'] if (dest/'outcome.json').exists() and 'assignment' in read(dest/'outcome.json') else assignments(read(folder/'planner/interaction_plan.json'))[int(hid.split('_')[-1])]
  except Exception as e:asg=None;print('REDRAFT_NO_ASSIGNMENT',hid,e,flush=True)
  r.update(assignment=asg,previous_attempt=prev,attempts=tried,archived_previous=str(dest),moved_aside=moved_aside)
  if surface_pending_outcome(b,cfg):
   r.update(surface_pending_outcome(b,cfg))
  elif passed:
   r.update(passed_attempt=tried[-1]);r.update(draft_ready(b,cfg))   # a failed fit keeps the passed draft (draft_passed + first_fit_error)
  else:
   others=[p for p in (folder/'hypotheses').glob('hypothesis_*') if p.name!=hid]
   blocked=[p.name for p in others if (p/'best_effort.json').exists() or ((p/'validation.json').exists() and can_fit(read(p/'validation.json')) and ((p/'first_fit_status.json').exists() or ((p/'outcome.json').exists() and read(p/'outcome.json').get('status') in READY)))]
   r.update(status='draft_failed',refinement_executed=False,reason=f'Redraft attempts {tried} did not pass the draft checks')
   if blocked:r.update(best_effort_skipped=f'another hypothesis passed or holds best_effort: {blocked}')
   else:
    cands=[]
    if (b/'validation.json').exists() and (scene/'output.blend').exists() and read(b/'validation.json').get('attempt')==tried[-1] and not dependency_pending(read(b/'validation.json')):cands.append((score(read(b/'validation.json')),'current',None))
    for d in (b/'failed_draft_attempts').glob('attempt_*'):
     if (d/'archive_manifest.json').exists() and (d/'validation.json').exists() and (d/'output.blend').exists() and not (d/'restored.json').exists() and not dependency_pending(read(d/'validation.json')):cands.append((score(read(d/'validation.json')),d.name,d))
    if cands:
     sc,name,d=min(cands,key=lambda c:c[0])
     if d is not None:
      if (scene/'planned_motion.npz').exists():preserve_attempt(b,tried[-1],cfg)
      restore_attempt(b,d,cfg)
     v=read(b/'validation.json');dump(b/'best_effort.json',dict(reason='no hypothesis passed draft checks (redraft_hypothesis)',selected=hid,restored_from=name,visual_passed=v['visual'].get('passed'),body_to_target_m=v['numerical'].get('max_anatomical_contact_error_m'),limb_drift_m=(v['numerical'].get('limb_drift') or {}).get('max_multi_contact_limb_drift_m')))
     try:r.update(draft_ready(b,cfg,best_effort=True) if not FIT_IN_DRAFT else finish_first_fit(b,cfg),best_effort=True,best_effort_from=name,best_effort_reason=f"redraft did not pass; best draft {name} (visual passed={v['visual'].get('passed')}, body-to-target {v['numerical'].get('max_anatomical_contact_error_m',0)*100:.1f} cm)")
     except Exception as e:r.update(best_effort_error=str(e))
 except Exception as e:
  if (b/'outcome.json').exists() and 'archived_previous' not in r:
   # the old outcome goes to a sibling FILE, never inline: run_draft_keyframes.sh greps outcome.json for "completed_first_fit"
   try:keep=b/f'outcome_before_failed_redraft_{time.strftime("%m%d_%H%M%S")}.json';shutil.copy2(b/'outcome.json',keep);r['previous_outcome_file']=str(keep)
   except Exception:pass
  r.update(status='failed',error=str(e)[-3000:],traceback=traceback.format_exc()[-6000:]);print('REDRAFT_CRASH',hid,str(e)[-300:],flush=True)
 finally:publish()
 print('REDRAFT_FINISHED',hid,r.get('status'),r.get('best_effort',False),flush=True);return r

def draft_replacement(out, example, parent_hid, replanning):
 """Draft the one saved replacement, or resume its failed local stage."""
 hid=replanning.get('replacement_hypothesis') if replanning.get('status')=='replacement_planned' else None
 if not hid:return None
 with (out/example/'hypotheses'/hid/'.draft_replacement.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _draft_replacement(out,example,parent_hid,replanning)


def _draft_replacement(out,example,parent_hid,replanning):
 hid=replanning['replacement_hypothesis']
 b=out/example/'hypotheses'/hid;cfg=read(b/'run_config.json')
 old=read(b/'outcome.json') if (b/'outcome.json').exists() else {}
 if old.get('status') in READY and not old.get('first_fit_error'):return old
 started=time.time()
 try:
  if (b/'validation.json').exists():res=repair_existing(out,example,hid)
  else:res=branch(b,cfg)
 except Exception as e:res=dict(status='failed',error=str(e),traceback=traceback.format_exc())
 result=dict(res,id=hid,assignment=replanning['assignment'],replan_parent=parent_hid,
             started=started,finished=time.time())
 dump(b/'outcome.json',result)
 return result


def replan_existing(out,example,hid):
 """Public resume entry point; cached planner response, then the usual draft path."""
 folder=out/example
 replanning=plan_replan.replan(folder,hid)
 outcome=draft_replacement(out,example,hid,replanning)
 return dict(plan_replan=replanning,replacement_outcome=outcome)


def draft_example(out,name,folder,planfile,state):
 plan=read(planfile);options=assignments(plan);assert options,'no compatible assignments';options=options[:3] if len(options)<=3 else print('WARN',name,f'{len(options)} assignments: only the first 3 kept',flush=True) or options[:3];cfg=read(folder/'config.json');cfg['solver_workers']=3;cfg['max_refinement_proposals']=0   # >3 assignments truncated with a warning, never an assert
 parallel=max(1,min(len(options),int(os.environ.get('DRAFT_PARALLEL') or len(options))))
 cfg['solver_workers']=max(1,int(os.environ.get('SLURM_CPUS_PER_TASK','3'))//parallel)
 records=[];state['examples'][name]=dict(status='running',branches=records,hypothesis_parallel=parallel,solver_workers_per_hypothesis=cfg['solver_workers']);dump_status(out/'execution_status.json',state);work=[];ts=time.strftime('%m%d_%H%M%S');moved=[]
 for i,option in enumerate(options):
  b=folder/'hypotheses'/f'hypothesis_{i:04d}'
  if b.exists():
   # a hypothesis folder left by a crashed draft_motion (no planned_motion.npz) is moved to hypotheses/_before_rerun_<ts>/ (P.hypotheses
   # globs hypothesis_*); a folder holding a draft is never overwritten (new key).
   if (b/'draft'/cfg['example']/'planned_motion.npz').exists():raise RuntimeError(f'{b} already holds a draft (planned_motion.npz); a new draft needs a new key')
   to=folder/'hypotheses'/f'_before_rerun_{ts}'/b.name;to.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(b),to);moved.append(str(to));print('HYPOTHESIS_MOVED_ASIDE',b,'->',to,flush=True)
  cfg.setdefault('scene_in_body_check',True);cfg['plan_replan_policy']=plan_replan.POLICY;b.mkdir(parents=True,exist_ok=False);dump(b/'run_config.json',cfg);dump(b/'planner/interaction_plan.json',branch_plan(plan,option));r=dict(id=b.name,assignment=option,status='running');records.append(r);work.append((b,r))
 if moved:state['examples'][name]['moved_aside_before_rerun']=moved
 dump_status(out/'execution_status.json',state)
 def one(item):
  b,r=item;t0=time.time()
  try:res=branch(b,cfg)
  except Exception as e:res=dict(status='failed',error=str(e),traceback=traceback.format_exc())
  with STATUS_LOCK:r.update(res,started=t0,finished=time.time())   # r is serialized by other threads' status dumps
  dump(b/'outcome.json',r);dump_status(out/'execution_status.json',state)
 # every hypothesis is its own worker (prepare -> completion -> author -> bake -> video -> verify -> first fit -> renders; all files under
 # its own folder, separate logs). DRAFT_PARALLEL caps it (default = #hypotheses, max 4) for the Blender/GPU steps on the compute node;
 # the best_effort choice below waits for all of them.
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(max(1,min(4,int(os.environ.get('DRAFT_PARALLEL') or len(work))))) as pool:list(pool.map(one,work))
 # A failed branch may have completed a local continuation while another branch
 # was still drafting. Per-branch outcomes are authoritative for the final status.
 for b,r in work:
  saved=read(b/'outcome.json')
  if saved.get('local_stage_resume'):r.update(saved)
 # Replan sequentially so each request sees all other plans, including any
 # replacement just admitted. Only these original branches get this opportunity.
 replacement_work=[]
 for b,r in work:
  if r.get('status')!='plan_rejected':continue
  try:rp=plan_replan.replan(folder,b.name)
  except Exception as e:rp=dict(status='unresolved',error=str(e))
  r['plan_replan']=rp;dump(b/'outcome.json',r)
  if rp.get('status')=='replacement_planned':replacement_work.append((b.name,rp))
 def replacement(item):
  parent,rp=item
  return draft_replacement(out,name,parent,rp)
 if replacement_work:
  with ThreadPoolExecutor(max(1,min(parallel,len(replacement_work)))) as pool:
   replacements=list(pool.map(replacement,replacement_work))
  for r in replacements:records.append(r);work.append((folder/'hypotheses'/r['id'],r))
 dump_status(out/'execution_status.json',state)
 state['examples'][name]['wall_seconds']=round(max(r['finished'] for _,r in work)-min(r['started'] for _,r in work));state['examples'][name]['sum_hypothesis_seconds']=round(sum(r['finished']-r['started'] for _,r in work))
 # At least one usable draft per example; repairable poses never trigger the best-effort fallback.
 if choose_best_effort(folder,cfg,records):dump_status(out/'execution_status.json',state)
 state['examples'][name]['status']='completed' if all(r['status'] in READY for r in records) else 'partial'

WAIT_MAX_S=float(os.environ.get('DRAFT_WAIT_MAX_S') or 1800)   # longest wait for a plan batch_status.json never reports (planner died before writing it)
def main(out):
 assert hsi_paths.on_compute();state=dict(scope='Guidance-plan procedural draft/video and FIRST VPoser fit ONLY',refinement_executed=False,status='running',examples={});done=set();t0=time.time()
 while True:
  # batch_status.json is advisory: an existing interaction_plan.json is used whatever it says (a missing / half-written status file no
  # longer kills the batch); without a plan the wait ends after WAIT_MAX_S (status planner_timeout); an example whose drafting crashes is
  # recorded as failed and the others continue.
  try:planned=read(out/'batch_status.json');names=list(planned['examples'])
  except Exception as e:planned=dict(examples={});names=sorted(p.parent.name for p in out.glob('*/config.json'));print('BATCH_STATUS_UNREADABLE',str(e)[-200:],flush=True)
  for name in names:
   if name in done:continue
   folder=out/name;planfile=folder/'planner/interaction_plan.json'
   if not planfile.exists():
    pst=(planned['examples'].get(name) or {}).get('status')
    if pst=='planner_failed':state['examples'][name]=dict(status='planner_failed');done.add(name)
    elif time.time()-t0>WAIT_MAX_S:state['examples'][name]=dict(status='planner_timeout',error=f'no {planfile} after {WAIT_MAX_S:.0f} s (DRAFT_WAIT_MAX_S); batch_status says {pst!r}');done.add(name);print('PLANNER_TIMEOUT',name,state['examples'][name]['error'],flush=True)
    continue
   try:draft_example(out,name,folder,planfile,state)
   except Exception as e:state['examples'][name]=dict(state['examples'].get(name,{}),status='failed',error=str(e)[-3000:],traceback=traceback.format_exc()[-6000:]);print('EXAMPLE_FAILURE',name,str(e)[-300:],flush=True)
   done.add(name);dump_status(out/'execution_status.json',state)
  if names and len(done)==len(names):break
  if not names and time.time()-t0>WAIT_MAX_S:state['error']=f'no examples found in {out} (batch_status.json / */config.json) after {WAIT_MAX_S:.0f} s';print('PLANNER_TIMEOUT',state['error'],flush=True);break
  time.sleep(5)
 state['status']='completed' if state['examples'] and all(r['status']=='completed' for r in state['examples'].values()) else 'completed_with_failures';dump_status(out/'execution_status.json',state);print('GUIDED_BATCH_FINISHED',state['status'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True)
 # --hypothesis H --redraft [--attempts N] [--example EX] [--hint TEXT] re-authors one hypothesis (director redraft_hypothesis)
 p.add_argument('--hypothesis');p.add_argument('--redraft',action='store_true');p.add_argument('--attempts',type=int,default=2);p.add_argument('--example');p.add_argument('--hint')
 p.add_argument('--repair-draft',action='store_true',help='Resume local draft stage/content repair without whole-motion authoring')
 p.add_argument('--replan',action='store_true',help='One replacement plan for an explicitly rejected original hypothesis; reuse saved responses')
 p.add_argument('--first-fit',action='store_true',help='rerun the first VPoser fit + keyframe renders of --hypothesis (status draft_passed after a fit error)');a=p.parse_args()
 if a.redraft or a.first_fit or a.repair_draft or a.replan:
  assert hsi_paths.on_compute() and a.hypothesis;out=a.output_dir.resolve()
  ex=a.example or [p.parent.parent.name for p in out.glob(f'*/hypotheses/{a.hypothesis}')][0]
  if a.replan:print(json.dumps(replan_existing(out,ex,a.hypothesis)),flush=True)
  else:
   result=repair_existing(out,ex,a.hypothesis) if a.repair_draft else first_fit_only(out,ex,a.hypothesis) if a.first_fit else redraft(out,ex,a.hypothesis,a.attempts,a.hint)
   if result and result.get('status')=='plan_rejected' and plan_replan.required(out/ex/'hypotheses'/a.hypothesis):
    print(json.dumps(replan_existing(out,ex,a.hypothesis)),flush=True)
 else:main(a.output_dir.resolve())
