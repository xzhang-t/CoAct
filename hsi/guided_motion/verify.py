"""Original-scope draft checks: bake/IK/contact drift/video and rendered action."""
import hsi_paths
import argparse,json,sys,subprocess,shutil,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from hsi.canonical_motion.model_stages import invoke,dump
from hsi.guided_motion.review_scope import select_review,contact_metrics,POLICY
from hsi.guided_motion.target_surface import keyframe_target_gaps,TOLERANCE_M
from hsi.guided_motion import fixed_pose_policy as fixed_policy
from hsi.guided_motion import surface_repair_policy as surface_policy
from hsi.guided_motion.plan_check import check_plan, validate_author_infeasibility
FF=Path(hsi_paths.FFMPEG_DIR)

def review_folder(base):
 """Reuse same-input replies for schema repair; only an absent reply needs a new review."""
 paths=[base]+sorted(base.parent.glob(base.name+'_retry*'),key=lambda p:int(p.name.rsplit('_retry',1)[-1]))
 for p in reversed(paths):
  if (p/'output.json').exists():return p
 for p in reversed(paths):
  if any(p.glob('response_*.txt')):return p
 if not base.exists():return base
 i=1
 while base.with_name(base.name+f'_retry{i}').exists():i+=1
 return base.with_name(base.name+f'_retry{i}')

def main(b,attempt,recheck=False):
 cfg=json.loads((b/'run_config.json').read_text());scene=b/'draft'/cfg['example'];motion=json.loads((scene/'motion_report.json').read_text());spec=json.loads((scene/'motion_spec.json').read_text());poses=json.loads((scene/'frame_specs.json').read_text());baked=json.loads((scene/'validation.json').read_text());data=np.load(scene/'planned_motion.npz');N=len(poses)
 saved=json.loads((b/'draft_review_selection.json').read_text()) if (b/'draft_review_selection.json').exists() else {}
 if saved.get('surface_repair_policy')==surface_policy.VERSION and saved.get('surface_repair_attempt')==attempt:
  assert saved['draft_sha256']==hashlib.sha256((scene/'planned_motion.npz').read_bytes()).hexdigest(),'Surface-checked draft changed before verification'
  selected,selection=saved['events'],saved
 else:selected,selection=select_review(spec['events'],cfg.get('keyframe_count',5),joints=data['world_joints'],frame_contacts=[{c['id'] for c in p.get('contacts',[])} for p in poses],frame_specs=poses,plan=json.loads((b/'planner/interaction_plan.json').read_text()) if (b/'planner/interaction_plan.json').exists() else None)
 ids=[e['frame'] for e in selected]
 local_attempt=json.loads((b/'draft_content_repair.json').read_text()) if (b/'draft_content_repair.json').exists() else None
 selection.update(events=selected,draft_sha256=hashlib.sha256((scene/'planned_motion.npz').read_bytes()).hexdigest())
 dump(b/'draft_review_selection.json',selection)
 for f in ids:
  with Image.open(scene/'frames'/f'frame_{f:04d}.png') as im:assert im.size==(1024,768);im.verify()
 if not recheck or not (scene/'output.mp4').exists():subprocess.run([str(FF/'ffmpeg'),'-y','-threads','1','-framerate','30','-i',str(scene/'frames/frame_%04d.png'),'-frames:v',str(N),'-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(scene/'output.mp4')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 video=json.loads(subprocess.check_output([str(FF/'ffprobe'),'-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_frames,duration','-of','json',str(scene/'output.mp4')],text=True))['streams'][0]
 assert int(video['nb_frames'])==N and video['r_frame_rate']=='30/1'
 videos=b/'draft_videos';videos.mkdir(exist_ok=True);shutil.copy2(scene/'output.mp4',videos/f'attempt_{attempt:02d}.mp4')
 numerical=contact_metrics(motion['anatomical_contact_errors'],ids)
 numerical.update(bake={k:baked[k] for k in ['frames','fps','max_mesh_reconstruction_error_m','all_parameters_finite']},video=video,object_controls=spec['metadata'].get('moving_objects',[]),inferred_proxy_parts=baked.get('inferred_proxy_parts',[]))
 # Keyframe targets must sit on the scan or a completed slab, not in the air.
 numerical['target_surface']=keyframe_target_gaps(scene,spec,poses,ids)
 surface_report=json.loads((b/'surface_repair_status.json').read_text()) if (b/'surface_repair_status.json').exists() else {}
 if surface_report.get('attempt')!=attempt:surface_report={}
 exceptions=[]
 if surface_report.get('surface_distance_exceptions'):
  from hsi.guided_motion.surface_repair import scene_fingerprint
  if surface_report.get('policy')==surface_policy.VERSION and surface_report.get('draft_sha256')==selection['draft_sha256'] and surface_report.get('scene_fingerprint')==scene_fingerprint(scene):
   exceptions=surface_report['surface_distance_exceptions']
  else:surface_report=dict(surface_report,status='unresolved',exception_error='Evidence exception belongs to different draft/contact controls/geometry; no exemption applied.')
 numerical['target_surface_policy']=surface_gate=surface_policy.distance_gate(numerical['target_surface'],poses,exceptions)
 # Two tiers: drafts need not be exact. HARD limits reject; values between SOFT and HARD only add warnings (passed_with_warnings); B/C
 # refines them later.
 SOFT_CONTACT_M,HARD_CONTACT_M,HARD_TARGET_M=fixed_policy.SOFT_M,fixed_policy.HARD_M,surface_policy.HARD_M
 # Fixed contacts have the SAME quality limit. A failure routes to pose repair,
 # independently of whether the whole procedural motion needs re-authoring.
 plan=json.loads((b/'planner/interaction_plan.json').read_text());lock={c['id']:c.get('lock','adjustable') for c in plan.get('contacts',[])}
 sel=[c for c in motion['anatomical_contact_errors'] if c['frame'] in set(ids)]
 contact=max([c['error_m'] for c in sel if lock.get(c['contact_id'])!='fixed'] or [0.]);fixed_err=max([c['error_m'] for c in sel if lock.get(c['contact_id'])=='fixed'] or [0.])
 numerical['max_adjustable_contact_error_m']=contact;numerical['max_fixed_contact_error_m']=fixed_err
 fixed_records=fixed_policy.fixed_records(plan,motion['anatomical_contact_errors'],ids)
 adjustable_records=[dict(c,plan_lock='adjustable') for c in sel if lock.get(c['contact_id'])=='adjustable']
 numerical['fixed_contact_errors']=fixed_records
 from hsi.guided_motion import fixed_contacts as fc
 numerical['fixed_contacts_missing']=fixed_missing=fc.coverage(plan,poses)
 numerical['plan_contacts_missing']=plan_missing=fc.coverage(plan,poses,all_contacts=True)
 numerical['plan_phase_coverage']=phase_coverage=fc.phase_coverage(plan,poses)
 gap=numerical['target_surface']['max_target_surface_gap_m']
 # limb drift gate. A limb with >= 2 endpoint contacts whose realized endpoint ends > 10 cm from the authored target has conflicting
 # contacts
 from hsi.guided_motion.limb_contacts import limb_drift,DRIFT_HARD_M
 smplx=np.load(Path(hsi_paths.smplx('male')),allow_pickle=True)
 numerical['limb_drift']=drift=limb_drift(poses,data['vertices_world'],json.loads((b/'anatomical_patch_definitions.json').read_text()),{k:smplx[k] for k in ['v_template','J_regressor']},ids)
 # every contact on a MOVING asset, every frame: target == rendered surface point (2 cm), body feature follows it (10 cm); unbound contacts
 # on moving parts fail too
 from hsi.guided_motion.author_lint import moving_asset_contacts
 from hsi.guided_motion.limb_contacts import feature_point
 assets_path=scene/'contact_surface_assets.json';moving_check=None
 if assets_path.exists():numerical['moving_asset_contacts']=moving_check=moving_asset_contacts(poses,data['vertices_world'],json.loads((b/'anatomical_patch_definitions.json').read_text()),json.loads(assets_path.read_text()),feature_point,ids=ids)
 finite=bool(baked['all_parameters_finite']);checks=dict(finite=finite,bake_mesh=baked['max_mesh_reconstruction_error_m']<1e-4,video_frames=int(video['nb_frames'])==N,representative_anatomical_contact=contact<HARD_CONTACT_M,fixed_contacts_declared=not fixed_missing,keyframe_targets_on_surface=surface_gate['raw_passed'],multi_contact_limb_drift=drift['max_multi_contact_limb_drift_m']<=DRIFT_HARD_M)
 checks['representative_fixed_contact']=all(np.isfinite(c['error_m']) and c['error_m']<HARD_CONTACT_M for c in fixed_records)
 checks['representative_anatomical_contact']=all(np.isfinite(c['error_m']) and c['error_m']<HARD_CONTACT_M for c in sel if lock.get(c['contact_id'])!='fixed')
 checks.update(plan_contacts_declared=not plan_missing,plan_phases_covered=phase_coverage['passed'])
 if moving_check is not None:checks['moving_asset_contacts_follow']=moving_check['passed']
 sib_warning=None;sib=None
 from hsi.guided_motion import scene_in_body_check as collision_policy
 if cfg.get('scene_in_body_check',True):
  try:
   numerical['scene_in_body']=sib=collision_policy.keyframe_scene_in_body(scene,data,poses,ids)
   checks['keyframe_scene_clear_of_body']=sib['passed']
   if collision_policy.SOFT_M<=sib['max_depth_m']<collision_policy.HARD_M:sib_warning=f"scene inside body {sib['max_depth_m']*100:.1f} cm (depth warning; only severe collision triggers pose repair)"
  except Exception as e:
   numerical['scene_in_body']=sib=dict(policy=collision_policy.VERSION,status='unresolved',error=str(e),frames=[],severe_frames=[])
   checks['keyframe_scene_clear_of_body']=False
 warnings=[f"single-contact limb endpoint {drift['max_single_contact_endpoint_drift_m']*100:.1f} cm from the authored target"] if drift['max_single_contact_endpoint_drift_m']>DRIFT_HARD_M else []
 if fixed_err>=SOFT_CONTACT_M:warnings.append(f'fixed plan contact {fixed_err*100:.1f} cm from its target (quality measured; hard failures require pose repair, never contact removal)')
 warnings+=[w for w,bad in [(f'body-to-target {contact*100:.1f} cm > {SOFT_CONTACT_M*100:.0f} cm soft limit',contact>=SOFT_CONTACT_M),(f'target-to-surface {gap*100:.1f} cm > {TOLERANCE_M*100:.0f} cm soft limit',gap>=TOLERANCE_M)] if bad]+([sib_warning] if sib_warning else [])
 warnings += [f"frame {e['frame']} contact {e['contact_id']}: off-surface target allowed because scene evidence cannot support reliable completion; surface remains UNVERIFIED ({e['gap_m']*100:.1f} cm from available geometry)" for e in surface_gate['exceptions']]
 # Preserve the raw failed surface check. Only its explicitly authorized contacts
 # are exempt from rejection; pose/contact/collision gates remain identical.
 effective_checks=dict(checks,keyframe_targets_on_surface=surface_gate['passed'])
 adaptation=json.loads((b/'planner/adaptation_report.json').read_text())
 author_infeasibility=adaptation.get('plan_infeasibility')
 validate_author_infeasibility(author_infeasibility, set(lock))
 surface_pending=not surface_gate['passed'] or surface_report.get('status')=='unresolved'
 plan_check_report=check_plan(author_infeasibility,fixed_records+adjustable_records,ids,effective_checks,
                             hard_contact_m=HARD_CONTACT_M,surface_pending=surface_pending)
 plan_check_report.update(attempt=attempt,draft_sha256=selection['draft_sha256'])
 rejection=plan_check_report['plan_rejection']
 # Pose/contact QUALITY is evaluated only on the exact fitting-frame selection.
 sheets=[]
 for start in range(0,len(ids),6):
  group=ids[start:start+6];sheet=Image.new('RGB',(1536,420*((len(group)+2)//3)),'white');draw=ImageDraw.Draw(sheet)
  for i,f in enumerate(group):
   image=Image.open(scene/'frames'/f'frame_{f:04d}.png').convert('RGB');image.thumbnail((512,384));x=i%3*512;y=i//3*420;sheet.paste(image,(x,y+30));draw.text((x+8,y+8),f"Frame {f} | {poses[f-1]['action']}",fill='black')
  dest=b/f'draft_representative_sheet_{start//6:02d}.jpg';sheet.save(dest,quality=92);sheets.append(dest)
 prompt='''Review ONLY the supplied representative SMPL-X poses against their phase/contact/posture guidance and original scene image. These exact selected frames will be sent to the FIRST VPoser fit if they pass. The complete video is a motion draft: do NOT demand per-frame contact accuracy, inspect unshown transitions, or reject the selection for intermediate-frame errors. Evaluate each shown pose's root/trunk/limb coordination, intended active contacts and visible penetration. A contact needed only at phase end is not required at phase start. Missing unseen geometry and phases omitted from this small selection remain uncertainty, not automatic failure. Do not claim continuous-motion verification. Return English JSON {"passed":bool,"summary":"...","findings":[{"frames":[SELECTED frame integers],"issue":"...","severity":"failure|uncertainty|observation","suggested_authoring_correction":"..."}],"strategy_preserved":bool,"applicable_checks":[...],"limitations":[...]}. Failure findings must cite actual selected frames and visible/numerical evidence. strategy_preserved refers to the demonstrated representative postures, not unobserved whole-clip continuity. No new physics gate. This is representative draft-pose review, NOT VPoser refinement.\n'''+json.dumps(dict(plan=json.loads((b/'planner/interaction_plan.json').read_text()),adaptation=json.loads((b/'planner/adaptation_report.json').read_text()),numerical=numerical,checks=checks,selected_frames=ids,selection=selection,events=selected))
 def validate(d):
  assert type(d['passed']) is bool and type(d['strategy_preserved']) is bool and d['summary'] and isinstance(d['findings'],list)
  for finding in d['findings']:
   assert set(finding['frames'])<=set(ids),'Review may only assess selected representative frames'
   if finding['severity']=='failure':assert finding['frames'],'Pose-quality failures must cite selected frames'
  fixed_policy.validate_review(d,ids,fixed_records,adjustable_records)
 # Always active, independent of the optional scene-penetration check.
 prompt+=fixed_policy.REVIEW_INSTRUCTION
 prompt+=collision_policy.REVIEW_INSTRUCTION
 prompt+=surface_policy.REVIEW_INSTRUCTION+'\nEFFECTIVE CHECKS WITH ONLY THE RECORDED SURFACE EXCEPTIONS:\n'+json.dumps(effective_checks)
 if surface_pending:
  # Do not ask a visual reviewer to turn a missing/wrong surface into an action-strategy failure.
  review=dict(passed=False,strategy_preserved=True,findings=[],summary='Target-to-surface check unresolved; retain the draft for local completion/grounding. Visual pose review deferred until its surface dependency is resolved.',review_deferred=True)
 elif rejection:
  review=dict(passed=False,strategy_preserved=True,findings=[],summary=rejection['basis'],
              review_deferred=True,reason='Author and existing numerical checks reject this hypothesis; no additional model review.')
 else:
  suffix='_surface_exception' if surface_gate['exceptions'] else '_surface_repaired' if surface_report.get('changed') else ''
  if local_attempt and local_attempt.get('attempt')==attempt:suffix+='_after_local_patch'
  key=hashlib.sha256(prompt.encode()).hexdigest()[:12]
  dest=review_folder(b/'draft_verification'/f'attempt_{attempt:02d}_representative{suffix}_{key}')
  try:review=invoke(dest,prompt,[ROOT/cfg['original_image'],*sheets],validate,resume=True)
  except Exception as e:
   dump(b/'review_execution_error.json',dict(status='unresolved',attempt=attempt,error=str(e),numerical=numerical,checks=checks,
        evaluated_frames=ids,review_directory=str(dest),author_attempts_added=0))
   # A failed model/transport call is a verifier execution failure, not evidence
   # of scene collision. The shared stage runner retries this review locally.
   raise RuntimeError('Representative review execution failed; retain draft and retry verifier: '+str(e)) from e
  error_path=b/'review_execution_error.json'
  if error_path.exists():
   previous=json.loads(error_path.read_text())
   if previous.get('attempt')==attempt:dump(error_path,dict(previous,status='resolved',resumed_review_directory=str(dest)))
 review=fixed_policy.normalize_review(review)
 result=dict(passed=all(checks.values()) and review['passed'] and review['strategy_preserved'],warnings=warnings,numerical_checks=checks,numerical=numerical,visual=review,contact_conflicts=drift['conflicts'],moving_asset_contact_failures=(moving_check or {}).get('reasons',[]),tolerances=dict(multi_contact_limb_drift_m=DRIFT_HARD_M,bake_mesh_m=.0001,anatomical_contact_soft_m=SOFT_CONTACT_M,anatomical_contact_hard_m=HARD_CONTACT_M,target_surface_soft_m=TOLERANCE_M,target_surface_hard_m=HARD_TARGET_M),scope=POLICY,evaluated_frames=ids,selection_path='draft_review_selection.json',intermediate_frame_quality_blocks_fitting=False,attempt=attempt)
 if local_attempt and (local_attempt.get('attempt')!=attempt or local_attempt.get('draft_sha256') not in (selection['draft_sha256'],surface_report.get('input_draft_sha256'))):local_attempt=None
 result.update(fixed_policy.route(effective_checks,review,fixed_records,drift,poses,ids,selection['draft_sha256'],adjustable=adjustable_records,plan=plan,collision=sib,moving=moving_check,local_attempt=local_attempt,plan_check_report=plan_check_report))
 result['scene_in_body_check_enabled']=cfg.get('scene_in_body_check',True)
 result.update(effective_numerical_checks=effective_checks,surface_quality_status=surface_gate['status'],surface_distance_exceptions=surface_gate['exceptions'])
 if surface_report:result['surface_repairs']=surface_report
 if surface_pending:result.update(surface_policy.blocked(surface_report or dict(status='unresolved',after=numerical['target_surface']),ids))
 old=b/'validation.json'
 if old.exists():
  archive=b/'draft_verification'/f'validation_before_representative_attempt_{attempt:02d}.json'
  archive.parent.mkdir(parents=True,exist_ok=True)
  if not archive.exists():shutil.copy2(old,archive)
 dump(b/'validation.json',result);(b/'validation.md').write_text('# Procedural draft verification\n\n'+review['summary']+'\n\nPassed: '+str(result['passed'])+'\n\n'+json.dumps(result,indent=2)+'\n');print('DRAFT_VERIFIED',result['passed'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--attempt',type=int,default=1);p.add_argument('--recheck-existing',action='store_true');a=p.parse_args();assert hsi_paths.on_compute();main(a.folder.resolve(),a.attempt,a.recheck_existing)
