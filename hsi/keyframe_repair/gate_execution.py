"""Checkpoint each frame and release native geometry/CUDA memory between gates."""
import hashlib
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=1,default=str)+'\n'); tmp.replace(path)


def fingerprint(stage, frame):
    stage=Path(stage).resolve()
    kd=stage/f'optimization/kf_{frame:04d}'
    files=[kd/n for n in ('optimized.npz','contacts.json','stage_A_command.json','post_b_request.json')]
    files += [Path(stage)/'inputs.json', Path(stage)/'optimization/provenance.json']
    root=Path(__file__).resolve().parents[2]
    files += [Path(__file__).with_name(n) for n in ('gate_all.py','common.py','fixed_contacts.py','policy.json','scoring.py')]
    files += [root/'hsi/pose_scoring.py']
    files += [root/'hsi/guided_motion/scene_in_body_check.py',root/'hsi/abc_config.json',root/'align3d/pose_metric.py',root/'align3d/gpu_geom.py']
    files += [root/'hsi/guided_motion/collision_rays.py']
    h=hashlib.sha256()
    from hsi import abc_config as _abc
    for p in files:
        # JSON configs by semantic content (documentation fields do not count)
        content=_abc.semantic_sha256(p).encode() if p.is_file() and p.name in ('abc_config.json','policy.json') else (p.read_bytes() if p.is_file() else b'missing')
        h.update(str(p).encode()); h.update(content)
    h.update(json.dumps({k:os.environ.get(k) for k in ('ABC_CONFIG','ABC_UNIFIED_METRIC','ABC_NATURALNESS_VLM','SUPPORT_REGION_ALLOW_CM','PLAN_CONTACT_LOCKS','SCENE_COLLISION_DEVICE')},sort_keys=True).encode())
    return h.hexdigest()


def run_all(stage, out, runner=subprocess.run):
    stage,out=Path(stage),Path(out)
    meta_path=out.with_name(out.stem+'_execution.json')
    old=json.loads(out.read_text()) if out.exists() else {}
    meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
    results={}
    from hsi import compute_pool
    pool_case=SimpleNamespace(stage=stage)
    conf=compute_pool.case_config(pool_case) or {}
    workers=max(1,int(conf.get('gate_parallel',os.environ.get('GATE_PARALLEL','1'))))
    def one_frame(kd):
        frame=int(kd.name[3:]); key=str(frame); sha=fingerprint(stage,frame)
        prior=meta.get(key,{})
        if prior.get('fingerprint')==sha and key in old and not old[key].get('error') and not old[key].get('natural_error'):
            print(f'kf{frame} reused checkpoint',flush=True)
            return key,old[key],prior
        work=out.parent/(out.stem+'_workers')/f'kf_{frame:04d}'; work.mkdir(parents=True,exist_ok=True)
        attempts=[]; row=None
        # A killed worker is a technical failure, never a whole-draft rejection.
        for attempt in range(1,3):
            dest=work/f'attempt_{attempt:02d}.json'
            if dest.exists(): dest.unlink()
            env=dict(os.environ,GATE_ONLY_FRAME=key,GATE_NATURALNESS_ROOT=str(out.parent/(out.stem+'_naturalness')))
            cmd=[sys.executable,'-m','hsi.keyframe_repair.gate_all',str(stage),str(dest)]
            try:
                if conf:
                    # The gate owns one pool slot. Its sequential evidence
                    # renderer uses that same allocation, avoiding nested waits.
                    env['GATE_RENDER_IN_WORKER']='1'
                    proc=compute_pool.run(pool_case,cmd,work/f'attempt_{attempt:02d}.log',env,runner=runner)
                else:
                    with (work/f'attempt_{attempt:02d}.log').open('a') as log:
                        proc=runner(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                code=proc.returncode
            except subprocess.CalledProcessError as e:code=e.returncode
            except Exception as e:code=-1;dump(work/f'attempt_{attempt:02d}_execution_error.json',dict(error=repr(e)))
            attempts.append(dict(attempt=attempt,returncode=code,result=str(dest)))
            row=json.loads(dest.read_text()).get(key) if code==0 and dest.exists() else None
            if row is None:
                row=dict(passed=False,error=f'Gate worker exited {code}; see {work}',action='local_gate_retry',whole_redraft_allowed=False)
            if not row.get('error') and not row.get('natural_error'): break
        return key,row,dict(fingerprint=sha,attempts=attempts)
    def checkpoint(result):
        key,row,record=result
        results[key]=row
        meta[key]=record
        dump(out,{**old,**results}); dump(meta_path,meta)
        print(f'kf{key}',dict(passed=row.get('passed'),failures=row.get('failures'),error=row.get('error')),flush=True)
    frames=sorted((stage/'optimization').glob('kf_[0-9][0-9][0-9][0-9]'))
    if workers==1:
        for kd in frames:checkpoint(one_frame(kd))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            pending=[pool.submit(one_frame,kd) for kd in frames]
            for future in concurrent.futures.as_completed(pending):checkpoint(future.result())
    results={k:results[k] for k in sorted(results,key=int)}
    dump(out,results); dump(meta_path,meta)
    return results
