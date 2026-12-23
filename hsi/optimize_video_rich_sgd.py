#!/usr/bin/env python3
"""Saved aligned GVHMR -> rich-contact rigid A -> SGD local B; fixed inputs."""
import hsi_paths
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'align3d'))
from optimize_rich_contact_keyframes import dump, sha
import stageab_settings as policy
from hsi.video_chain import draft_pose_candidate as dpc

def finalize_bundle(out):
    summary=json.loads((out/'summary.json').read_text());assert summary['complete']
    frames=[r['video_frame'] for r in summary['keyframes']]
    results=[np.load(out/f'vf_{vf:04d}/optimized.npz') for vf in frames]
    names=['body_pose','global_orient','transl','betas','left_hand_pose','right_hand_pose','verts_world',
        'expression','jaw_pose','leye_pose','reye_pose']
    arrays={k:np.concatenate([d[k] for d in results],axis=0) for k in names if all(k in d for d in results)}
    np.savez_compressed(out/'optimized_keyframes.npz',**arrays,faces=results[0]['faces'],video_frames=frames,
        final_stages=np.asarray([r.get('final_stage','unknown') for r in summary['keyframes']]),
        stage_c_executed=np.asarray([bool(r.get('stage_c_executed',r.get('final_stage')=='C')) for r in summary['keyframes']]),
        scene_mesh_path=results[0]['scene_mesh_path'],
        scene_mesh_paths=np.asarray([str(d['scene_mesh_path'].item()) for d in results]),
        scene_bundle_paths=np.asarray([str(d['scene_bundle_path'].item()) if 'scene_bundle_path' in d else '' for d in results]),
        T_cam2world=np.eye(4,dtype=np.float32))

def main(a):
    hsi_paths.require_compute()
    import trimesh
    from hsi.video_chain.pose_selection import write_selection
    src=a.input_dir.resolve(); contacts=a.contacts_dir.resolve(); out=a.output_dir.resolve()
    full=json.loads((contacts/'full_contacts.json').read_text()); frames=full['representative_frames']
    if a.frames:
        assert set(a.frames)<=set(frames), 'Requested frames must exist in contact inventory'
        frames=[f for f in frames if f in a.frames]
    # an earlier run is moved aside (<out>_old_<time>), never overwritten, never fatal
    if out.exists() and any(out.iterdir()):out.rename(out.parent/f"{out.name}_old_{time.strftime('%m%d_%H%M%S')}");print('MOVED_ASIDE earlier run',flush=True)
    out.mkdir(parents=True,exist_ok=True);snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    cfg=policy.inherit_scene_settings(policy.settings(a),full)
    policy.snapshot_sources(ROOT,snapshot,__file__)
    dump(out/'stageab_settings.json',cfg)
    shutil.copy2(contacts/'camera.json',out/'camera.json')
    hashes={str(p):sha(p) for p in [contacts/'full_contacts.json',*[src/f'vf_{v:04d}/aligned_input.npz' for v in frames]]}
    provenance=dict(method='Saved aligned GVHMR inputs and current-video rich contact attributes; rigid Adam A then SGD B',
        input_dir=str(src),contact_dir=str(contacts),input_sha256=hashes,video_frames=frames,
        settings=cfg, stage_A=cfg['A'], stage_B=cfg['B'],
        method_change='Shared draft/video rich Stage A/B plus one automatic post-B VPoser correction',
        limitations=['Unknown orientation remains unknown; finger articulation stays fixed.',
                    'No continuous-motion fit or force balance.'])
    if cfg['pose_profile']=='astra_initialization':
        provenance.update(method='Astra-authored native SMPL-X initialization -> dedicated A/B/C profile',
                          actual_input_kind='Astra-authored initialization, not a newly aligned GVHMR pose')
    dump(out/'provenance.json',provenance);results=[]
    model=a.model.resolve()
    # contacts get plan_lock (seated allowance only with a FIXED seat contact), the forbidden pairs active at the keyframe go into the doc
    # (strict 1.5 cm clearance in B/C). PLAN_CONTACT_LOCKS=0 / no labels: docs unchanged. Timing / localizers: contact_decisions
    # forbidden_episodes (video_chain/apply_plan_locks.py), else the plan phases through the review's phase alignment.
    import plan_locks as pl
    chain=contacts.parent;L=pl.chain_locks(chain) if (chain/'audit_config.json').exists() else None;lk=None
    if L is not None:
        dec=json.loads((chain/'video_audit/contact_decisions.json').read_text());fe={f['id']:f for f in dec.get('forbidden_episodes',[])}
        hyp=json.loads((chain/'audit_config.json').read_text()).get('hypothesis_dir')
        lk=dict(eps=dec.get('contact_episodes'),iv={f['id']:fe[f['id']]['intervals'] if f['id'] in fe else pl.video_intervals(f['phases'],dec.get('phase_alignment',[])) for f in L['forbidden']},
                loc={f['id']:np.asarray(fe[f['id']]['localizer_points'],float).reshape(-1,3) if f['id'] in fe else pl.localizers(f,dec,chain,hyp)[0] for f in L['forbidden']})
    # the keyframes are independent (own work dir, own solver subprocesses) -> a thread pool, ABC_PARALLEL keyframes at once (default 4);
    # summary.json is written under a lock, sorted by video frame. ABC_PARALLEL=1 = old serial run.
    import threading
    from concurrent.futures import ThreadPoolExecutor
    _lock=threading.Lock()
    def _record(row):
        with _lock:
            results.append(row);results.sort(key=lambda r:r['video_frame'])
            dump(out/'summary.json',dict(complete=len(results)==len(frames),keyframes=results))
    def _launch(cmd,log,env):
        with open(log,'w') as stream:return subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env).returncode
    def one(vf):
        started=time.monotonic();t0=time.time();work=out/f'vf_{vf:04d}';work.mkdir(exist_ok=True)
        shutil.copy2(src/f'vf_{vf:04d}/aligned_input.npz',work/'aligned_input.npz')
        policy.prepare_scene(work/'aligned_input.npz',work,cfg,vf,'video')
        cp=work/'contacts.json'; doc=json.loads((contacts/f'vf_{vf:04d}/contacts.json').read_text())
        doc=policy.prepare_contacts(doc,cfg)
        if lk is not None:
            act=any(pl.in_iv(vf,v) for v in lk['iv'].values())
            sv=trimesh.load(work/'scene_assets'/'collision_scene.ply',process=False).vertices if act and (work/'scene_assets'/'collision_scene.ply').exists() else None
            doc=pl.annotate_contacts_doc(doc,L,vf,lk['iv'],sv,lk['eps'],lk['loc'])
        if a.max_target_dist:  # targets far from the aligned GVHMR body part -> nearest scene surface to that part
            V=np.load(work/'aligned_input.npz',allow_pickle=True)['verts_world'][0];scene=trimesh.load(work/'scene_assets'/'collision_scene.ply',process=False)
            snapped=[]
            for c in doc['contacts']:
                ctr=V[c['vertices']].mean(0);t=np.array(c['target_world']);d=float(np.linalg.norm(t-ctr))
                if d<=a.max_target_dist:continue
                q=trimesh.proximity.closest_point(scene,ctr[None])[0][0]
                c['target_world']=c['target_position_world']=q.tolist();c['target_snap']=dict(original=t.tolist(),distance_m=d,new_distance_m=float(np.linalg.norm(q-ctr)),rule=f'> {a.max_target_dist} m from the aligned body part: nearest scene surface point')
                snapped.append((c['id'],round(d*100),round(float(np.linalg.norm(q-ctr))*100)))
            if snapped:print('SNAPPED',vf,snapped,flush=True)
        dump(cp,doc)
        policy.save_frame_policy(work,doc,cfg)
        common=policy.common_command(sys.executable,snapshot/'optimize_frame_pose.py',model,a.gender,cp,cfg)
        env=policy.solver_environment(ROOT,snapshot)
        def run(cmd,stage):
            dump(work/(stage+'_command.json'),cmd);print('START',vf,stage,flush=True)
            for att in range(4):   # a CUDA OOM (parallel keyframes / shared holder) waits and retries, up to 3 times
                rc=_launch(cmd,work/(stage+'.log'),env)
                if not rc or 'OutOfMemoryError' not in (work/(stage+'.log')).read_text()[-4000:] or att==3:break
                print('OOM_RETRY',vf,stage,att+1,flush=True);time.sleep(45*(att+1))
            if rc:raise RuntimeError(f'{vf} {stage} failed; see saved log')
        A=work/'stage_A.npz';B=work/'stage_B.npz'
        if not doc['contacts']:
            # No compatible old/new anchors: do not fabricate contacts or run a
            # free rigid penetration fit that can float the body away from support.
            ce=policy.command_preserve(common,work/'aligned_input.npz',A,cfg)
            run(ce,'stage_A');m=json.loads(A.with_suffix('.metrics.json').read_text());d=np.load(A);initial=np.load(work/'aligned_input.npz')
            assert np.allclose(d['verts_world'],initial['verts_world'],atol=1e-5,rtol=0)
            shutil.copy2(A,work/'optimized.npz');shutil.copy2(A.with_suffix('.metrics.json'),work/'optimized.metrics.json')
            for name in ['aligned','stage_A','optimized']:trimesh.Trimesh(d['verts_world'][0],d['faces'],process=False).export(work/(name+'.ply'))
            dump(work/'stage_B_command.json',None)
            row=dict(video_frame=vf,stage_b_executed=False,stage_a_executed=False,stage_c_executed=False,final_stage='input',stage_a_command=ce,stage_b_command=None,
                status='preserved_no_operational_contacts',reason='No supported target and no compatible old fallback; zero-iteration collision measurement only',
                pen_before_cm=m['before']['max_cm'],pen_after_A_cm=m['after']['max_cm'],pen_final_cm=m['after']['max_cm'],contacts=[],
                rich_contacts=dict(before=[],after=[]),self_collision=m['self_collision'],knee_guard=None,vposer=None,
                mean_vertex_move_cm=0.,seconds=time.monotonic()-started)
            row.update(execution_status='preserved_input',selected_pose='optimized.npz',abc_completed=False)
            write_selection(work,'input',row)
            dump(work/'run.json',row);_record(row)
            print('PRESERVED_NO_CONTACTS',vf,flush=True);return row
        # as in the draft driver, a failing stage falls back to the last good stage (C -> B -> A -> GVHMR input), checks only warn,
        # candidates kept.
        ca=cb=None;ma=mb=None;affected=set();failure=None;warns=[];initial=np.load(work/'aligned_input.npz')
        def soft(ok,msg):
            if not ok:warns.append(msg);print('WARN',vf,msg,flush=True)
        try:
            ca=policy.command_a(common,work/'aligned_input.npz',A,cfg)
            run(ca,'stage_A');ma=json.loads(A.with_suffix('.metrics.json').read_text())
            affected=policy.affected_limbs(ma)
            cb=policy.command_b(common,A,B,cfg,affected)
            if '--pose_budget' in cb:cb+=['--pose_budget_reference_npz',str(work/'aligned_input.npz')]  # B and C (inherits B flags) both measured from the GVHMR input
            # same free-arm B/C protection as the draft driver (arm_polish.free_arm_protection)
            from hsi.arm_polish import free_arm_protection
            extra,keep=free_arm_protection(doc['contacts'],A);cb+=extra
            if keep:dump(work/'arm_protect.json',keep)
            run(cb,'stage_B');mb=json.loads(B.with_suffix('.metrics.json').read_text())
            policy.finish_after_b(ROOT,work,cfg,run,keep)
        except Exception as e:
            failure=dict(error=f'{type(e).__name__}: {e}'[-600:]);print('STAGE_FAILED',vf,failure['error'],flush=True)
            if cb is None:dump(work/'stage_B_command.json',policy.command_b(common,A,B,cfg,affected))
            if cfg['post_B_refinement'] and not (work/'post_b_request.json').exists():policy.write_post_b_request(work,cfg)
        cands=policy.stage_candidates(work,work/'aligned_input.npz',since=t0-300)
        if not cfg['post_B_refinement']:cands=[c for c in cands if c[0]!='C']
        label,chosen=cands[0]
        if failure:failure['fallback_stage']=label
        final=np.load(chosen)
        final_metrics=json.loads(chosen.with_suffix('.metrics.json').read_text()) if label!='input' else dict(after=(ma or {}).get('before'),rich_contacts=(ma or {}).get('rich_contacts',dict(before=[],after=[])),self_collision=(ma or {}).get('self_collision'),note='GVHMR input (fallback), no optimization')
        # the matched draft keyframe's optimized pose on the video body -> the same B + C -> the better by the keyframe gate is published.
        draft_cand=None
        if dpc.wanted(final_metrics,label) and (chain/'audit_config.json').exists():
            try:
                kf,ccfg=dpc.matched_keyframe(chain,vf);draft_cand=dict(mode=dpc.mode(),draft_keyframe=kf,selected=False)
                if kf is not None:
                    ok,det=dpc.contacts_match(doc['contacts'],json.loads((Path(ccfg['contacts_dir'])/f'frame_{kf:04d}.json').read_text()));draft_cand['contact_match']=det;draft_cand['match']=ok
                    dpath=dpc.draft_pose_path(ccfg['hypothesis_dir'],kf) if ok else None
                    if dpath is not None:
                        dw=out/'draftpose'/f'vf_{vf:04d}';dw.mkdir(parents=True,exist_ok=True)  # NOT abc/vf_*: downstream globs abc/vf_*/ as keyframes (refine crashed on vf_0078_draftpose);shutil.copy2(cp,dw/'contacts.json')
                        draft_cand.update(dpc.build_input(work/'aligned_input.npz',dpath,model,a.gender,dw/'draft_input.npz'),dir=str(dw))
                        def run_d(cmd,stage):
                            dump(dw/(stage+'_command.json'),cmd);print('START',vf,'draftpose',stage,flush=True)
                            rc=_launch(cmd,dw/(stage+'.log'),env)
                            if rc:raise RuntimeError(f'{vf} draftpose {stage} failed; see saved log')
                        # no B/C rerun -- the draft's optimized pose is REUSED as is; only measured with the B flags at 0 iterations (same
                        # contacts, gate, limb crossing, allowances). vf152: contacts <=1 cm, gate pass before any B.
                        mb_cmd=policy.command_b(common,dw/'draft_input.npz',dw/'reused.npz',cfg,affected);mb_cmd[mb_cmd.index('--n_iters')+1]='0'
                        run_d(mb_cmd,'measure')
                        dlabel='C';dnpz=dw/'reused.npz';dmet=json.loads(dnpz.with_suffix('.metrics.json').read_text())
                        draft_cand.update(stage=dlabel,gate=dpc.gate_key(dmet),gvhmr_gate=dpc.gate_key(final_metrics) if label!='input' else None)
                        if label=='input' or dpc.pick(final_metrics,dmet)=='draft':
                            label,chosen,final_metrics=dlabel,dnpz,dmet;final=np.load(chosen);draft_cand['selected']=True
                        print('DRAFT_POSE_CANDIDATE',dpc.mode(),vf,'kf',kf,'selected' if draft_cand['selected'] else 'kept GVHMR',draft_cand['gate'],draft_cand['gvhmr_gate'],flush=True)
            except Exception as e:
                draft_cand=dict(draft_cand or {},error=f'{type(e).__name__}: {e}'[-400:]);print('DRAFT_POSE_CANDIDATE_FAILED',vf,draft_cand['error'],flush=True)
        if label!='input' and not (draft_cand or {}).get('selected'):
            ad=np.load(A);soft(np.array_equal(initial['body_pose'],ad['body_pose']),'A changed body_pose')
            if label in ('B','C'):
                bd=final;soft(all(np.array_equal(ad[k],bd[k]) for k in ['betas','left_hand_pose','right_hand_pose']),'B/C changed shape or hands')
                if label=='B':soft(np.array_equal(ad['global_orient'],bd['global_orient']),'B changed global_orient')
                shift=float(np.abs(bd['transl']-ad['transl']).max())
                if shift>0:soft('root translation free within' in (work/'stage_B.log').read_text(),'B moved transl without a logged root shift')
                soft(shift<=.12+1e-3,f'B/C root shift {shift*100:.1f} cm (> 12 cm)')
        if label=='C' and not (draft_cand or {}).get('selected'):warns+=json.loads((work/'post_b_vposer/run.json').read_text()).get('warnings',[])
        shutil.copy2(chosen,work/'optimized.npz');dump(work/'optimized.metrics.json',final_metrics)
        # optimized.npz is the selected artifact. Never impersonate Stage C with a fallback alias.
        ad=np.load(A) if A.is_file() and A.stat().st_mtime>=t0-300 else initial
        for name,d in [('aligned',initial),('stage_A',ad),('optimized',final)]:trimesh.Trimesh(d['verts_world'][0],d['faces'],process=False).export(work/(name+'.ply'))
        ma=ma or dict(before=final_metrics['after'],after=final_metrics['after'],rich_contacts=final_metrics.get('rich_contacts',dict(before=[],after=[])))
        contact_metrics=[dict(id=c['id'],feature=c['feature'],before_cm=c['position_error_m']*100,after_A_cm=mid['position_error_m']*100,final_cm=fin['position_error_m']*100)
            for c,mid,fin in zip(ma['rich_contacts']['before'],ma['rich_contacts']['after'],final_metrics['rich_contacts']['after'])]
        row=dict(video_frame=vf,stage_b_executed=mb is not None,stage_c_executed=label=='C',
            final_stage=label,status=f'fallback_{label}' if label!='C' else 'optimized',failure=failure,warnings=warns,candidates={l:str(p) for l,p in cands},
            post_B=json.loads((work/'post_b_vposer/run.json').read_text()) if label=='C' and not (draft_cand or {}).get('selected') else None,pose_source='draft_keyframe_reused' if (draft_cand or {}).get('selected') else 'gvhmr',draft_pose_candidate=draft_cand,stage_a_command=ca,stage_b_command=cb,affected_limbs=sorted(affected),
            pen_before_cm=(ma['before'] or {}).get('max_cm'),pen_after_A_cm=(ma['after'] or {}).get('max_cm'),pen_after_B_cm=mb['after']['max_cm'] if mb else None,pen_final_cm=(final_metrics['after'] or {}).get('max_cm'),contacts=contact_metrics,
            rich_contacts=final_metrics.get('rich_contacts'),self_collision=final_metrics.get('self_collision'),knee_guard=final_metrics.get('knee_guard'),vposer=final_metrics.get('vposer'),
            mean_vertex_move_cm=float(np.linalg.norm(final['verts_world'][0]-initial['verts_world'][0],axis=1).mean()*100),seconds=time.monotonic()-started)
        row.update(execution_status='optimized' if label=='C' else 'fallback',selected_pose='optimized.npz',abc_completed=label=='C')
        write_selection(work,label,row)
        dump(work/'run.json',row);_record(row)
        print('DONE',vf,'final',label,'penetration',row['pen_before_cm'],row['pen_final_cm'],'self',((final_metrics.get('self_collision') or {}).get('after') or {}).get('max_depth_cm'),'FALLBACK' if failure else '',flush=True)
        return row
    nw=max(1,min(len(frames),int(os.environ.get('ABC_PARALLEL','4'))))
    try:   # no more parallel keyframes than the free GPU memory holds (ABC_MIB per keyframe, default 6000; OOM -> retry above)
        free=min(int(x) for x in subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=30).stdout.split())
        nw=max(1,min(nw,free//int(os.environ.get('ABC_MIB','6000'))))
    except Exception as e:print('ABC_PARALLEL free-memory probe failed',e,flush=True)
    print('ABC_PARALLEL',nw,'keyframes',frames,flush=True)
    with ThreadPoolExecutor(max_workers=nw) as pool:list(pool.map(one,frames))
    assert all(sha(p)==h for p,h in hashes.items())
    finalize_bundle(out)
    dump(out/'validation.json',dict(input_hashes_unchanged=True,A_body_pose_unchanged=True,B_root_shape_hands_fixed=True,frames=frames,optimizer_B='sgd',
        optimized_frames=[r['video_frame'] for r in results if r['stage_b_executed']],preserved_frames=[r['video_frame'] for r in results if not r['stage_b_executed']]))

def build_parser():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--contacts-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--frames',type=int,nargs='+')
    p.add_argument('--model',type=Path,default=Path(hsi_paths.smplx('neutral')))
    p.add_argument('--gender',choices=['male','female','neutral'],default='neutral')
    p.add_argument('--max-target-dist',type=float,default=None,help='m; contact targets farther than this from the aligned input body part are moved to the nearest scene surface point')
    policy.add_arguments(p)
    return p

if __name__=='__main__':
    main(build_parser().parse_args())
