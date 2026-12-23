"""Send cases to the MiniMax-H3 Ref2VA server(s): optimized keyframe renders as references + the authored prompt.
    python -m hsi.video_gen.generate --folder <hypothesis> [<hypothesis> ...] [--seed 0]
      -> <hypothesis>/video_gen/ref2va.mp4, ref2va_silent.mp4, ref2va_contact.jpg, generation.json
An HTTP client only. Every healthy server of H3_SERVER_URLS takes the next unfinished case; one request per server across processes (file lock).
"""
import hsi_paths
import argparse,fcntl,hashlib,json,os,subprocess,sys,threading,time
from urllib.parse import urlparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
FF=Path(hsi_paths.FFMPEG)
SETTINGS=dict(fps=24,aspect_ratio='4:3',short_edge=768,num_inference_steps=50,flow_shift=12,audio_flow_shift=3.0)

def sh(*a,**k):return subprocess.run(a,capture_output=True,text=True,**k)
def servers():
    """Ref2VA server origins from H3_SERVER_URLS (space or comma separated)."""
    out=[]
    for value in os.environ.get('H3_SERVER_URLS','').replace(',',' ').split():
        value=value.rstrip('/');parsed=urlparse(value)
        if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.path or parsed.username or parsed.password:
            raise ValueError('H3_SERVER_URLS must hold HTTP(S) server origins without credentials or a path')
        out.append(value)
    return list(dict.fromkeys(out))
def healthy(server):return sh('curl','-s','-m','10','-o','/dev/null','-w','%{http_code}',server+'/health').stdout=='200'
def log(m):print(time.strftime('[%m-%d %H:%M:%S]'),m,flush=True)

def wait_healthy(server,minutes=int(os.environ.get("H3_WAIT_MINUTES","10"))):
    for _ in range(minutes*4):
        if healthy(server):return True
        time.sleep(15)
    return False

def generate(folder,server,seed,tries):
    out=Path(folder).resolve()/'video_gen';meta=json.loads((out/'prompt.json').read_text());refs=meta['references']
    if (out/'seed.json').exists():seed=int(json.loads((out/'seed.json').read_text())['seed'])   # per-case seed (director video retry: new seed + new view)
    video=out/'ref2va.mp4';silent=out/'ref2va_silent.mp4'
    if silent.exists() and silent.stat().st_size:log(f'skip {out} (done)');return
    for attempt in range(1,tries+1):
        if not wait_healthy(server):raise RuntimeError(f'Ref2VA server {server} is not healthy (scripts/serve_h3.sh)')
        cmd=['curl','-sS','-X','POST',server+'/v1/videos/sync','-F','prompt='+(out/'prompt.txt').read_text(),
             '-F',f"fps={SETTINGS['fps']}",'-F',f"aspect_ratio={SETTINGS['aspect_ratio']}",'-F',f"short_edge={SETTINGS['short_edge']}",
             '-F',f"num_inference_steps={SETTINGS['num_inference_steps']}",'-F',f"flow_shift={SETTINGS['flow_shift']}",'-F',f'seed={seed}',
             '-F','extra_params='+json.dumps(dict(task='ref2va',duration=meta['duration_s'],audio_flow_shift=SETTINGS['audio_flow_shift']))]
        for r in refs:cmd+=['-F',f'input_references=@{r};type=image/png']
        cmd+=['-o',str(video),'-w','HTTP %{http_code} %{size_download} bytes','--max-time','14400']
        log(f'{out.parent} on {server}: attempt {attempt}, {len(refs)} references');t=time.monotonic();r=sh(*cmd);sec=time.monotonic()-t
        log(f'{r.stdout.strip()} {r.stderr.strip()} in {sec:.0f}s')
        head=video.read_bytes()[:200] if video.exists() else b''
        if head and not head.lstrip().startswith(b'{') and b'error' not in head.lower() and \
           subprocess.run([str(FF),'-v','error','-i',str(video),'-an','-c:v','copy','-y',str(silent)]).returncode==0:
            subprocess.run([str(FF),'-y','-v','error','-i',str(silent),'-vf',"select='not(mod(n\\,15))',scale=480:-1,tile=3x3",'-frames:v','1',str(out/'ref2va_contact.jpg')])
            (out/'generation.json').write_text(json.dumps(dict(model='MiniMax-H3 Ref2VA',server=server,seed=seed,duration_s=meta['duration_s'],
                settings=SETTINGS,references=refs,prompt='prompt.txt',seconds=round(sec),attempt=attempt,
                outputs=dict(video=video.name,silent=silent.name,contact_sheet='ref2va_contact.jpg')),indent=1)+'\n')
            log(f'OK {silent}');return
        log(f'FAILED on {server}: {head[:300]!r}');video.unlink(missing_ok=True);silent.unlink(missing_ok=True)
    raise RuntimeError(f'video generation failed after {tries} attempts: {out}')

def done(folder):
    v=Path(folder).resolve()/'video_gen'/'ref2va_silent.mp4';return v.exists() and v.stat().st_size>0

def main(folders,seed,tries):
    todo=[f for f in folders if not done(f)];lock=threading.Lock();workers={};failed=[];locks=Path(hsi_paths.RUN_DIR)/'.h3_locks';locks.mkdir(parents=True,exist_ok=True)
    log(f'{len(todo)} cases to generate, {len(folders)-len(todo)} already done')
    if not servers():raise SystemExit('H3_SERVER_URLS is empty: start scripts/serve_h3.sh and set its URL')
    def worker(server):
        while True:
            with lock:
                if not todo:return
            fh=open(locks/(hashlib.sha256(server.encode()).hexdigest()[:16]+'.lock'),'w')
            try:fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:fh.close();time.sleep(20);continue   # server busy with another process's request
            try:
                with lock:
                    if not todo:return
                    f=todo.pop(0)
                try:generate(f,server,seed,tries)
                except Exception as e:
                    log(f'CASE FAILED {f} on {server}: {e}');failed.append(str(f))
                    if not healthy(server):return
            finally:fcntl.flock(fh,fcntl.LOCK_UN);fh.close()
    waited=0
    while True:
        with lock:pending=bool(todo)
        for server in servers():   # a server joins as soon as it is healthy
            t=workers.get(server)
            if pending and (t is None or not t.is_alive()) and healthy(server):
                log(f'{server} joins');workers[server]=threading.Thread(target=worker,args=(server,),daemon=True);workers[server].start()
        alive=[t for t in workers.values() if t.is_alive()]
        with lock:empty=not todo
        if empty and not alive:break
        waited=0 if alive else waited+1
        if waited>2*int(os.environ.get('H3_WAIT_MINUTES','10')):raise SystemExit(f'no healthy Ref2VA server in {servers()}')
        time.sleep(30)
    log(f'VIDEO_QUEUE_DONE ok={sum(done(f) for f in folders)}/{len(folders)} failed={failed}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,nargs='+',required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--tries',type=int,default=3);a=p.parse_args();main(a.folder,a.seed,a.tries)
