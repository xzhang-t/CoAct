#!/usr/bin/env python3
"""Saved draft/VPoser poses -> the shared rich-contact Adam A / SGD B policy."""
import hsi_paths
import argparse,hashlib,json,os,shutil,sys,time
import concurrent.futures
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
import stageab_settings as policy
LIMBS=policy.LIMBS

def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def needs_collision_repair(hyp, frame):
    if hyp is None or not (hyp/'validation.json').exists():return False
    from hsi.guided_motion.fixed_pose_policy import local_repair, repair_queue
    v=json.loads((hyp/'validation.json').read_text())
    return local_repair(v) and frame in (repair_queue(v).get('scene_collision') or {}).get('frames',[])

def record_collision_replay(work, common, inp, cfg):
    """Collision-only frames need their own replay inputs even if execution fails."""
    dump(work/'stage_A_command.json',policy.command_a(common,inp,work/'stage_A.npz',cfg))
    dump(work/'stage_B_command.json',policy.command_b(common,work/'stage_A.npz',work/'stage_B.npz',cfg,[]))
    policy.write_post_b_request(work,cfg)

def main(a):
    hsi_paths.require_compute()
    import torch,smplx,trimesh
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    src=a.pose_dir.resolve();contacts=a.contacts_dir.resolve();out=a.output_dir.resolve()
    # : an earlier run is moved aside (<out>_old_<time>), never overwritten, never fatal
    if out.exists() and any(out.iterdir()):out.rename(out.parent/f"{out.name}_old_{time.strftime('%m%d_%H%M%S')}");print('MOVED_ASIDE earlier run',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    source_cfg=json.loads((contacts/'config.json').read_text());full=json.loads((contacts/'full_contacts.json').read_text())
    frames=a.frames or full['representative_frames']
    assert set(frames)<=set(full['representative_frames'])
    model_path=a.model.resolve(); scene=a.scene_mesh.resolve() if a.scene_mesh else (ROOT/source_cfg['scene']).resolve()
    # Optimization geometry must be the unsimplified official mesh (crop); see full_scene_crop.py.
    from full_scene_crop import is_simplified
    if is_simplified(scene) and not a.allow_simplified_scene:
        raise ValueError(f'{scene} is a simplified display mesh; pass an unsimplified crop (full_scene_crop.py) via --scene-mesh or the contact config, or --allow-simplified-scene to replay old runs')
    model=smplx.SMPLX(str(model_path),gender=a.gender,ext='npz',use_pca=False,flat_hand_mean=True,num_betas=10,num_expression_coeffs=10,use_face_contour=False).eval()
    names=['body_pose','global_orient','transl','betas','expression','jaw_pose','leye_pose','reye_pose','left_hand_pose','right_hand_pose']
    source_files=[contacts/'full_contacts.json',model_path,scene,*[src/f'frame_{f:04d}.npz' for f in frames]]
    hashes={str(p):sha(p) for p in source_files}
    cfg=policy.inherit_scene_settings(policy.settings(a),source_cfg);snapshot=out/'source_snapshot';policy.snapshot_sources(ROOT,snapshot,__file__)
    env=policy.solver_environment(ROOT,snapshot)
    dump(out/'stageab_settings.json',cfg)
    provenance=dict(method='Saved draft VPoser poses -> shared rich-contact Adam A then SGD B',
        fresh_target_generation=False,vposer_refit=False,frames=frames,frame_index_base=1,inputs_sha256=hashes,
        model=str(model_path),scene=str(scene),settings=cfg,stage_A=cfg['A'],stage_B=cfg['B'],
        method_change='Draft now uses the same policy as aligned GVHMR, including always running B for operational contacts',
        limitations=['Unknown orientation remains unknown; finger articulation stays fixed.',
                    'One automatic post-B VPoser correction; no continuous-motion fit or force balance.'])
    dump(out/'provenance.json',provenance);shutil.copy2(contacts/'camera.json',out/'camera.json')
    rows=[]
    from hsi import compute_pool
    pool_case=SimpleNamespace(stage=out.parent)
    pool_config=compute_pool.case_config(pool_case) or {}
    workers=getattr(a,'frame_parallel',None) or int(pool_config.get('frame_parallel',os.environ.get('ABC_FRAME_PARALLEL','1')))
    if workers<1:raise ValueError('frame parallelism must be positive')
    workers=min(workers,len(frames))
    dump(out/'execution_settings.json',dict(frame_parallel=workers,compute_pool=pool_config.get('path'),
         stage_dependencies='A then B then C per frame',optimizer_settings_changed=False))
    # contacts get plan_lock (seated allowance only with a FIXED seat contact) and the plan's forbidden pairs active at the draft frame
    # (frame_specs phase) go into the doc. Since forbidden pairs are provenance only (ordinary collision); the strict 1.5 cm clearance in
    # B/C needs PLAN_FORBIDDEN_CONTACTS=1 (plan_locks.py). PLAN_CONTACT_LOCKS=0 / no labels: docs unchanged.
    sys.path.insert(0,str(ROOT/'hsi'));import plan_locks as pl
    hyp=(ROOT/source_cfg['branch']).resolve() if source_cfg.get('branch') else None;L=pl.load(hyp) if hyp else None;lk=None
    if L is not None:
        dd=(ROOT/source_cfg['draft']).resolve() if source_cfg.get('draft') else None
        lk=dict(iv={f['id']:pl.draft_intervals(f['phases'],dd) if dd and (dd/'frame_specs.json').exists() else [] for f in L['forbidden']},
                loc={f['id']:pl.localizers(f,None,None,hyp)[0] for f in L['forbidden']},sv=None)
        if any(pl.in_iv(fid-1,v) for fid in frames for v in lk['iv'].values()):lk['sv']=trimesh.load(scene,process=False).vertices
    def one_frame(fid):
        start=time.monotonic();t0=time.time();work=out/f'kf_{fid:04d}';work.mkdir(exist_ok=True)
        d=np.load(src/f'frame_{fid:04d}.npz');params={k:d[k].astype(np.float32) for k in names}
        with torch.no_grad():reconstructed=model(**{k:torch.from_numpy(v) for k,v in params.items()})
        v=reconstructed.vertices[0].numpy();error=float(np.linalg.norm(v-d['vertices'][0],axis=1).max())
        if error>1e-5:raise ValueError(f'Input reconstruction mismatch {fid}: {error}. Match --model/--gender to the saved source pose.')
        inp=work/'vposer_input.npz'
        np.savez_compressed(inp,**params,verts_world=v[None],faces=model.faces.astype(np.int32),T_cam2world=np.eye(4,dtype=np.float32),scene_mesh_path=str(scene),draft_frame=fid)
        # Preserve an explicitly resolved input bundle across downstream replays.
        if 'scene_bundle_path' in d and not a.scene_mesh:
            payload=dict(np.load(inp,allow_pickle=True))
            payload.update(scene_bundle_path=d['scene_bundle_path'],scene_mesh_path=d['scene_mesh_path'])
            np.savez_compressed(inp,**payload)
        policy.prepare_scene(inp,work,cfg,fid,'draft')
        cp=work/'contacts.json'
        doc=policy.prepare_contacts(dict(schema_version='full_contact_v1',draft_frame=fid,
            contacts=[c for c in full['records'] if c['draft_frame']==fid],source=str(contacts/'full_contacts.json')),cfg)
        collision_only=not doc['contacts'] and needs_collision_repair(hyp,fid)
        active=bool(doc['contacts']) or collision_only
        if collision_only:doc['draft_collision_repair_required']=True
        if lk is not None:
            doc=pl.annotate_contacts_doc(doc,L,fid-1,lk['iv'],lk['sv'],None,lk['loc'])
        dump(cp,doc)
        policy.save_frame_policy(work,doc,cfg)
        # Numerical-only Director choice before A/B/C. At most one composite;
        # both valid inputs are compared AFTER A/B/C, before gate/repair.
        fit_regression=None
        if getattr(a,'fit_regression_check',True) and hyp is not None:
            from hsi.vposer_fit_diagnostics import inspect,summary
            original=hyp/'initial_pose'/f'frame_{fid:04d}.npz'
            try:
                measurements=json.loads((hyp/'draft'/source_cfg['example']/'scene_measurements.json').read_text()) if source_cfg.get('example') else {}
                fit_regression=inspect(original,inp,model,scene,cfg.get('scene_sdf'),cp,work/'fit_regression.json',floor_z=measurements.get('floor_z'))
                fit_regression=summary(fit_regression)
            except Exception as e:
                fit_regression=dict(status='needs_numeric_retry',error=f'{type(e).__name__}: {e}',
                    consider_fixed_joints=False,whole_draft_retry_allowed=False)
                dump(work/'fit_regression.json',fit_regression)
        if fit_regression is not None and active:
            from hsi.keyframe_repair.fit_candidates import prepare
            source=next((s for s in json.loads((out.parent/'inputs.json').read_text())['sources'] if int(s['frame'])==fid),{})
            if source.get('pose_source')!='draft_fallback':
                case_doc=json.loads((hyp/'case.json').read_text())
                phase=next((f for f in case_doc['frames'] if f['frame']==fid),{})
                request=dict(source=str(original),pure=str(inp),report_path=str(work/'fit_regression.json'),
                    context=dict(frame=fid,phase=phase,plan=case_doc.get('semantic_plan')),model_path=str(model_path),
                    gender=a.gender,out=str(work/'fit_candidates'),raw_fit=source['source'],hypothesis=str(hyp))  # hypothesis: arm polish of the fixed fit
                dump(work/'fit_candidates/request.json',request)
                try: prepare(**request)
                except Exception as e:
                    dump(work/'fit_candidates/status.json',dict(complete=False,status='needs_fit_candidate_retry',error=str(e),whole_draft_retry_allowed=False))
        common=policy.common_command(sys.executable,snapshot/'optimize_frame_pose.py',model_path,a.gender,cp,cfg)
        # <hypothesis>/abc_reuse_map.json {frame: {pose, source_frame, ...}} -> that final pose (A/B/C + repair of the earlier pass) is this
        # keyframe's result; no A/B/C run. The A/B commands are still written so gate/repair can replay them on this keyframe.
        reuse=(json.loads((hyp/'abc_reuse_map.json').read_text()).get(str(fid)) if hyp is not None and (hyp/'abc_reuse_map.json').exists() else None)
        if reuse:
            r=dict(np.load(reuse['pose'],allow_pickle=True)); i0=dict(np.load(inp,allow_pickle=True))
            for k in ('scene_mesh_path','scene_bundle_path'):
                if k in i0: r[k]=i0[k]
            if cfg.get('scene_sdf'): r['scene_sdf_path']=np.asarray(str(cfg['scene_sdf']))
            r['draft_frame']=np.asarray(fid); np.savez_compressed(work/'optimized.npz',**r)
            mp=Path(reuse['pose']).with_suffix('.metrics.json')
            dump(work/'optimized.metrics.json',json.loads(mp.read_text()) if mp.exists() else dict(note='reused pose; metrics recomputed by the gate'))
            A=work/'stage_A.npz';B=work/'stage_B.npz'
            if active:
                dump(work/'stage_A_command.json',policy.command_a(common,inp,A,cfg));dump(work/'stage_B_command.json',policy.command_b(common,A,B,cfg,[]))
                if cfg['post_B_refinement']:policy.write_post_b_request(work,cfg)
            trimesh.Trimesh(r['verts_world'][0],r['faces'],process=False).export(work/'optimized.ply')
            rec=dict(draft_frame=fid,stage_A_executed=False,stage_B_executed=False,stage_C_executed=False,final_stage='reused',
                     status='reused_previous_optimization',reuse=reuse,failure=None,warnings=[],candidates={'reused':str(reuse['pose'])},
                     fit_regression=fit_regression,affected_limbs=[],seconds=time.monotonic()-start)
            if (work/'fit_candidates').exists():(work/'fit_candidates').rename(work/'fit_candidates_not_used_reused_pose')   # the first-fit choice does not apply to a reused final pose
            dump(work/'run.json',rec);print('REUSED',fid,'from',reuse.get('source_frame'),reuse['pose'],flush=True)
            return rec
        def run(command,stage):
            dump(work/f'{stage}_command.json',command)
            if os.environ.get('ABC_TEST_FAIL')==f'{fid}:{stage}':raise RuntimeError(f'ABC_TEST_FAIL injected at {fid} {stage}')   # regression tests only
            compute_pool.run(pool_case,command,work/f'{stage}.log',env)
        A=work/'stage_A.npz';B=work/'stage_B.npz';commandA=commandB=None;affected=[];ma={};failure=None;warns=[]
        if collision_only:record_collision_replay(work,common,inp,cfg)
        # a failing stage no longer stops the run. The keyframe falls back to its last good stage (C -> B -> A -> input pose), plausibility
        # checks are warnings in run.json, and every finished stage stays on disk as a candidate (run.json 'candidates'). Bounds (root shift
        # etc.) are enforced inside optimize_frame_pose; only non-finite output or a corrupted input stays fatal.
        try:
            if active:
                commandA=policy.command_a(common,inp,A,cfg);run(commandA,'stage_A')
                ma=json.loads(A.with_suffix('.metrics.json').read_text())
                affected=policy.affected_limbs(ma)
                # every arm without an arm/hand contact is soft-preserved in B (joint_reg 600 to the B input) and kept out of C's VPoser
                # projection -- the SAME rule as the video driver (arm_polish.free_arm_protection); recorded in arm_protect.json (repair
                # replays strip them)
                from hsi.arm_polish import free_arm_protection
                extra,keep=free_arm_protection(doc['contacts'],A)
                commandB=policy.command_b(common,A,B,cfg,affected)+extra;run(commandB,'stage_B')
                if keep:dump(work/'arm_protect.json',keep)
                if doc['contacts']:policy.finish_after_b(ROOT,work,cfg,run,keep)
                else:policy.write_post_b_request(work,cfg)  # replay/naturalization setup; empty contacts still skip C
            else:
                commandA=policy.command_preserve(common,inp,A,cfg);run(commandA,'stage_A')
                ma=json.loads(A.with_suffix('.metrics.json').read_text())
                dump(work/'stage_B_command.json',None)
        except Exception as e:
            failure=dict(error=f'{type(e).__name__}: {e}'[-600:]);print('STAGE_FAILED',fid,failure['error'],flush=True)
            if active:   # collision-only frames also need replayable A/B commands
                if not (work/'stage_A_command.json').exists():dump(work/'stage_A_command.json',policy.command_a(common,inp,A,cfg))
                if not (work/'stage_B_command.json').exists():dump(work/'stage_B_command.json',policy.command_b(common,A,B,cfg,affected))
                if cfg['post_B_refinement'] and not (work/'post_b_request.json').exists():policy.write_post_b_request(work,cfg)
        cands=policy.stage_candidates(work,inp,since=t0-300)
        if not active:cands=[c for c in cands if c[0] in ('A','input')]
        if not (doc['contacts'] and commandB and cfg['post_B_refinement']):cands=[c for c in cands if c[0]!='C']
        label,chosen=cands[0]
        if failure:failure['fallback_stage']=label
        def soft(ok,msg):
            if not ok:warns.append(msg);print('WARN',fid,msg,flush=True)
        final=np.load(chosen);mpath=chosen.with_suffix('.metrics.json')
        ms=json.loads(mpath.read_text()) if label!='input' else dict(after=ma.get('before'),note='input pose (fallback), no optimization')
        if label!='input':
            ad=np.load(A);soft(np.array_equal(ad['body_pose'],params['body_pose']),'A changed body_pose')
            if label in ('B','C'):
                shift=float(np.abs(final['transl']-ad['transl']).max())
                soft(np.array_equal(final['global_orient'],ad['global_orient']),'B/C changed global_orient')
                soft(shift<=.12+1e-3,f'B/C moved the root {shift*100:.1f} cm (> 12 cm)')
            elif not active:soft(np.allclose(final['verts_world'][0],v,atol=1e-5,rtol=0),'preserve stage moved the body')
        for k in ['betas','expression','jaw_pose','leye_pose','reye_pose','left_hand_pose','right_hand_pose']:
            soft(np.array_equal(final[k],params[k]),f'{k} changed')
        if label=='C':warns+=json.loads((work/'post_b_vposer/run.json').read_text()).get('warnings',[])
        shutil.copy2(chosen,work/'optimized.npz');dump(work/'optimized.metrics.json',ms)
        for lab,path in [('vposer',inp),('stage_A',A),('optimized',chosen)]:
            if path.is_file():d=np.load(path);trimesh.Trimesh(d['verts_world'][0],d['faces'],process=False).export(work/f'{lab}.ply')
        mb=json.loads(B.with_suffix('.metrics.json').read_text()) if commandB and B.with_suffix('.metrics.json').is_file() and B.stat().st_mtime>=t0-300 else None
        rec=dict(draft_frame=fid,stage_A_executed=active,stage_B_executed=bool(commandB),
            stage_C_executed=label=='C',final_stage=label,
            status=(f'fallback_{label}' if failure else 'optimized_collision_only' if collision_only else 'optimized_with_rich_contacts' if commandB else 'preserved_no_operational_contacts'),
            failure=failure,warnings=warns,candidates={l:str(p) for l,p in cands},fit_regression=fit_regression,
            trigger_reasons={'policy':'A/B collision-only repair of a queued representative pose' if collision_only else 'B always executes when operational rich contacts exist'},affected_limbs=affected,
            penetration_before=ma.get('before'),penetration_A=ma.get('after'),
            penetration_B=mb['after'] if mb else None,
            penetration_final=ms.get('after'),
            post_B=json.loads((work/'post_b_vposer/run.json').read_text()) if label=='C' else None,
            contacts_before=ma.get('rich_contacts',{}).get('before',[]),contacts_A=ma.get('rich_contacts',{}).get('after',[]),
            contacts_final=ms.get('rich_contacts',{}).get('after',[]),self_collision=ms.get('self_collision'),
            knee_guard=ms.get('knee_guard'),vposer=ms.get('vposer'),
            mean_vertex_move_cm=float(np.linalg.norm(final['verts_world'][0]-v,axis=1).mean()*100),
            reconstruction_error_m=error,command_A=commandA,command_B=commandB,seconds=time.monotonic()-start)
        dump(work/'run.json',rec)
        if (work/'fit_candidates/request.json').exists():
            from hsi.keyframe_repair.fit_candidates import finish_first_frame
            comparison=finish_first_frame(out.parent,fid)
            rec=json.loads((work/'run.json').read_text());rec['first_fit_candidates']=comparison
            dump(work/'run.json',rec)
        print('DONE',fid,'final',label,'B',bool(commandB),'affected',affected,'FALLBACK' if failure else '','warnings',len(warns),flush=True)
        return rec
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(one_frame,fid):fid for fid in frames};finished={}
        for future in concurrent.futures.as_completed(futures):
            finished[futures[future]]=future.result()
            rows=[finished[fid] for fid in frames if fid in finished]
            dump(out/'summary.json',dict(complete=len(rows)==len(frames),keyframes=rows,provenance=provenance))
    assert all(sha(p)==h for p,h in hashes.items())
    results=[np.load(out/f'kf_{f:04d}/optimized.npz') for f in frames]
    np.savez_compressed(out/'optimized_keyframes.npz',**{k:np.concatenate([d[k] for d in results]) for k in names+['verts_world']},
        faces=model.faces,draft_frames=frames,scene_mesh_path=results[0]['scene_mesh_path'],
        scene_mesh_paths=np.asarray([str(d['scene_mesh_path'].item()) for d in results]),
        scene_bundle_paths=np.asarray([str(d['scene_bundle_path'].item()) if 'scene_bundle_path' in d else '' for d in results]),
        T_cam2world=np.eye(4))
    dump(out/'validation.json',dict(input_reconstruction=True,source_hashes_unchanged=True,frames=frames,profile=cfg['profile'],
        fallbacks={r['draft_frame']:r['failure'] for r in rows if r['failure']},warnings={r['draft_frame']:r['warnings'] for r in rows if r['warnings']}))

def build_parser():
    p=argparse.ArgumentParser();p.add_argument('--pose-dir',type=Path,required=True);p.add_argument('--contacts-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--frames',type=int,nargs='+')
    p.add_argument('--frame-parallel',type=int,help='Independent frame workers; registered pool or ABC_FRAME_PARALLEL, otherwise 1')
    p.add_argument('--model',type=Path,default=Path(hsi_paths.smplx('neutral')))
    p.add_argument('--gender',choices=['male','female','neutral'],default='neutral');p.add_argument('--scene-mesh',type=Path)
    policy.add_arguments(p)
    # Draft targets are authored intent: keep them exact points. Tangent regions are for uncertain video contacts only; pass a radius to opt
    # in.
    p.set_defaults(ambiguous_contact_radius=0.0)
    p.add_argument('--allow-simplified-scene',action='store_true',help='Replay only: accept a simplified scene_crop mesh')
    p.add_argument('--no-fit-regression-check',dest='fit_regression_check',action='store_false',help='Explicit ablation: skip numerical original-to-fit hints')
    return p

if __name__=='__main__':
    main(build_parser().parse_args())
