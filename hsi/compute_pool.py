"""Run independent GPU stages in parallel inside Slurm jobs you already hold (HSI_EXEC_MODE=slurm).

HSI_SLURM_JOBIDS lists the jobs (default: HSI_SLURM_JOBID); nothing is submitted here. Slots per job = (free GPU MiB - reserve) // task MiB,
capped by its CPUs; the free memory is checked again right before every launch, so a GPU that another process fills gets no new work.
Shared file locks bound the concurrency across all processes; every execution records its job, command and return code.
With HSI_EXEC_MODE=local there is no pool: stages run on this machine, one at a time unless ABC_FRAME_PARALLEL / GATE_PARALLEL / REPAIR_PARALLEL
say otherwise.
Env: WORKFLOW_COMPUTE_POOL=off (no pool), WORKFLOW_TASK_MEM_MIB (4500), WORKFLOW_GPU_RESERVE_MIB (1024), WORKFLOW_SLOTS_PER_CPU (2),
WORKFLOW_MAX_SLOTS_PER_GPU (8).
"""
import hsi_paths
import fcntl
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def pipeline(groups,names,key_for,run_a,run_bc,workers):
    """Share each A and submit dependent B/C work as soon as that A completes."""
    names=list(names)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as a_pool, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as bc_pool:
        pending={a_pool.submit(run_a,(i,key)):key for i,key in enumerate(groups)}
        a_out={};bc_futures={}
        for future in concurrent.futures.as_completed(pending):
            key=pending[future];a_out[key]=future.result()[1]
            for name in names:
                if key_for(name)==key:bc_futures[name]=bc_pool.submit(run_bc,name,a_out[key])
        done=dict(bc_futures[name].result() for name in names)
    return a_out,done


AUTO_DIR=Path(hsi_paths.RUN_DIR)/'.compute_pool'
TASK_MIB=lambda:int(os.environ.get('WORKFLOW_TASK_MEM_MIB','4500'))
RESERVE_MIB=lambda:int(os.environ.get('WORKFLOW_GPU_RESERVE_MIB','1024'))


def _clean_env():
    return {k:v for k,v in os.environ.items() if not k.startswith('SLURM_') and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}


def gpu_memory(job_id,timeout=60):
    """[(free MiB, total MiB)] of the GPUs of a running holder (nvidia-smi inside it, overlapping step)."""
    r=subprocess.run(['srun','--jobid='+str(job_id),'--ntasks=1','--overlap','nvidia-smi','--query-gpu=memory.free,memory.total',
                      '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=timeout,env=_clean_env())
    if r.returncode:raise RuntimeError(f'nvidia-smi on holder {job_id} failed: {r.stderr[-300:]}')
    return [tuple(int(x) for x in line.split(',')) for line in r.stdout.strip().splitlines() if line.strip()]


def discover_holders():
    """The RUNNING GPU jobs named by HSI_SLURM_JOBIDS / HSI_SLURM_JOBID: [{job_id, node, cpus, gpus}]."""
    wanted=(os.environ.get('HSI_SLURM_JOBIDS') or os.environ.get('HSI_SLURM_JOBID') or '').replace(',',' ').split();rows=[]
    if not wanted:return rows
    out=subprocess.run(['squeue','--me','-h','-t','RUNNING','-o','%i|%N|%C'],capture_output=True,text=True,timeout=30,check=True).stdout
    for line in out.splitlines():
        jid,node,cpus=line.split('|')
        if jid not in wanted:continue
        info=subprocess.run(['scontrol','show','job',jid,'-o'],capture_output=True,text=True,timeout=30).stdout
        m=re.search(r'AllocTRES=\S*?gres/gpu(?::[\w-]+)?=(\d+)',info)
        if m and int(m.group(1))>0:rows.append(dict(job_id=int(jid),node=node,cpus=int(cpus),gpus=int(m.group(1))))
    return rows


def auto_config(ttl=120):
    """The automatic pool (cached ttl s in job_log/auto_pool/compute_pool.json, rebuilt under a lock)."""
    AUTO_DIR.mkdir(parents=True,exist_ok=True);path=AUTO_DIR/'compute_pool.json'
    with (AUTO_DIR/'.build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            data=json.loads(path.read_text())
            if time.time()-data.get('built',0)<ttl:return dict(data,path=str(path))
        holders=[]
        for h in discover_holders():
            try:mem=gpu_memory(h['job_id'])
            except Exception as e:h.update(error=str(e)[-200:],slots=0);holders.append(h);continue
            free=sum(f for f,_ in mem);total=sum(t for _,t in mem)
            by_mem=sum(max(0,(f-RESERVE_MIB())//TASK_MIB()) for f,_ in mem)
            cap=min(h['cpus']*int(os.environ.get('WORKFLOW_SLOTS_PER_CPU','2')),int(os.environ.get('WORKFLOW_MAX_SLOTS_PER_GPU','8'))*max(1,len(mem)))
            holders.append(dict(h,gpu_free_mib=free,gpu_total_mib=total,slots=int(min(by_mem,cap))))
        total_slots=sum(h['slots'] for h in holders)
        data=dict(enabled=True,auto=True,keys=['*'],built=time.time(),built_at=time.strftime('%Y-%m-%d %H:%M:%S'),task_mem_mib=TASK_MIB(),
                  reserve_mib=RESERVE_MIB(),holders=[h for h in holders if h['slots']>0],skipped=[h for h in holders if h['slots']<=0],
                  frame_parallel=max(1,total_slots),repair_parallel=max(1,total_slots),param_parallel=max(2,total_slots),gate_parallel=max(1,total_slots))
        tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
        return dict(data,path=str(path))


def config_for(key):
    """The current pool (re-read by run while it waits), or None: run on this machine."""
    if os.environ.get('HSI_EXEC_MODE','local')!='slurm' or os.environ.get('WORKFLOW_COMPUTE_POOL','')=='off':return None
    try:data=auto_config()
    except Exception as e:
        print(f'COMPUTE_POOL discovery failed ({str(e)[-200:]}); running in the current job',flush=True);return None
    return data if data['holders'] else None


def case_config(case):return config_for(case.stage.parent.name)


def parallelism(case,kind,default):
    conf=case_config(case)
    if conf:return max(1,int(conf.get(kind+'_parallel',default)))
    return max(1,int(os.environ.get(kind.upper()+'_PARALLEL',default)))


def command_for(cmd,env,holder,cwd=None):
    child=dict(env)
    for key in list(child):
        if key.startswith('SLURM_') or key in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL'):child.pop(key)
    # Overlapping one-CPU steps all receive the holder's first CPU.
    # Expose the registered CPU set to each single-threaded process so
    # the OS can distribute independent workers across allocated cores.
    child.update(HSI_SLURM_JOBID=str(holder['job_id']),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',WORKFLOW_CPU_THREADS='1')
    return ['srun','--jobid='+str(holder['job_id']),'--ntasks=1','--cpus-per-task='+str(holder.get('cpus',1)),'--overlap','--cpu-bind=none','--export=ALL',*map(str,cmd)],child


_MEM={}
def _memory_ok(holder,ttl=15,need=None):
    """free MiB of the holder's best GPU >= one task (need, default TASK_MIB) + reserve; cached ttl s per process."""
    jid=holder['job_id'];now=time.monotonic()
    if jid not in _MEM or now-_MEM[jid][0]>ttl:
        try:_MEM[jid]=(now,max(f for f,_ in gpu_memory(jid)))
        except Exception:_MEM[jid]=(now,0)
    return _MEM[jid][1]>=(need or TASK_MIB())+RESERVE_MIB()


def run(case,cmd,log,env,runner=subprocess.run,cwd=None,min_mib=None):
    conf=case_config(case)
    if not conf:
        with open(log,'w') as stream:return runner(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True,env=env,**({'cwd':cwd} if cwd else {}))
    started=time.monotonic();last_check=-1.;live=set();slots=[];waited_empty=0.
    while True:
        if time.monotonic()-last_check>30:
            # re-read the current GPU allocation while waiting: new holders join, expired ones leave
            try:conf=auto_config(ttl=30)
            except Exception as e:print(f'COMPUTE_POOL refresh failed ({str(e)[-200:]}); keeping the previous jobs',flush=True)
            holders=conf['holders'];live={str(h['job_id']) for h in holders}
            lockdir=Path(conf['path']).parent/'compute_pool_locks';lockdir.mkdir(exist_ok=True)
            slots=[(h,i) for h in holders for i in range(int(h['slots']))];last_check=time.monotonic()
            if not slots:
                waited_empty+=30
                if waited_empty>float(os.environ.get('WORKFLOW_POOL_WAIT_S','1800')):raise RuntimeError('No running GPU holder with free memory for 30 min; resume this local stage when one is available')
                print('COMPUTE_POOL no free slot in the current allocation; waiting',flush=True);time.sleep(30);last_check=-1.;continue
            waited_empty=0.
        # spread first: slot 0 of every GPU, then every slot 1, ... (jobs in a random rotation)
        hs=sorted({str(h['job_id']) for h,_ in slots});off=(os.getpid()+time.monotonic_ns())%len(hs);rank={j:(k-off)%len(hs) for k,j in enumerate(hs)}
        order=sorted(slots,key=lambda x:(x[1],rank[str(x[0]['job_id'])]))
        for holder,slot in order:
            jid=str(holder['job_id'])
            if jid not in live:continue
            with (lockdir/f'{jid}_{slot}.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if not _memory_ok(holder,need=min_mib):continue
                launch,child=command_for(cmd,env,holder,cwd=cwd or ROOT)
                record=dict(command=list(map(str,cmd)),launch=launch,holder=holder,slot=slot,wait_seconds=round(time.monotonic()-started,3),started=time.time())
                meta=Path(str(log)+'.pool_execution.json');meta.write_text(json.dumps(record,indent=2))
                t=time.monotonic()
                try:
                    with open(log,'w') as stream:
                        stream.write(f"COMPUTE_POOL holder={jid} slot={slot} node={holder.get('node')}\n");stream.flush()
                        result=runner(launch,stdout=stream,stderr=subprocess.STDOUT,check=False,env=child,cwd=cwd or ROOT)
                    record.update(returncode=result.returncode,seconds=round(time.monotonic()-t,3));meta.write_text(json.dumps(record,indent=2))
                    result.check_returncode();return result
                except BaseException as e:
                    record.update(error=repr(e),seconds=round(time.monotonic()-t,3));meta.write_text(json.dumps(record,indent=2));raise
        time.sleep(.5)
