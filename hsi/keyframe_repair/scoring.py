"""Shared batch VLM scoring + cached four-dimensional scores, for every case."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from hsi import pose_scoring
from .common import ROOT, PY, read, dump

RUBRIC = '''Score visible human pose quality and consistency with the supplied phase plan on one 0-100 scale.
90-100: coherent anatomy and the intended posture, no meaningful visible defect.
75-89: plausible intended posture with minor defects. 60-74: usable posture with clear local defects.
30-59: major anatomical or planned-posture defects. 0-29: grossly invalid or wrong action.
Inspect coordinated trunk/limbs, knees/elbows, both palms/wrists, head/neck alignment and twist, and support intent.
An obvious unnatural head/neck twist is an anatomical defect even when contacts and support look good.
Score only what the images and phase support. Do not infer quality from candidate names,
distance from draft, or numeric gate thresholds. Occlusion alone is not a defect.
Do not invent support surfaces or penalize an explicitly recorded missing-surface exception.
Return English JSON {"scores":[{"id":candidate_id,"score":number,"reason":str,"issues":[str]}]}.
Use the same rubric independently for every candidate, not relative 0-100 ranking.
Keep each reason below 70 words. No additional authoring or optimizer suggestions.'''


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def pose_digest(path):
    h=hashlib.sha256()
    with np.load(path,allow_pickle=True) as z:
        for k in ('body_pose','global_orient','transl','betas','left_hand_pose','right_hand_pose','jaw_pose','expression','leye_pose','reye_pose'):
            h.update(k.encode())
            if k in z:h.update(np.asarray(z[k],dtype=np.float32).reshape(-1).tobytes())
    return h.hexdigest()


def evaluate(case, candidates, model, out, *, vlm=True):
    """candidates: [{id,path,metrics,contacts?}]. Reuse numerical diagnoses verbatim.

    One batch model call for uncached candidates. A score/render error stays
    incomplete and never authorizes a keyframe or whole-motion redraft.
    """
    from .run import render, save_render_npz
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ids=[c['id'] for c in candidates]
    if len(ids)!=len(set(ids)):raise ValueError('Candidate IDs must be unique')
    if any(not isinstance(i,str) or not i or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for x in i) for i in ids):
        raise ValueError('Candidate IDs must be simple alphanumeric identifiers')
    cfg=pose_scoring.settings()
    phase={k:v for k,v in case.phase().items() if k!='initial_parameters'}
    cache=case.stage/'pose_score_cache'/f'frame_{case.frame:04d}';cache.mkdir(parents=True,exist_ok=True)
    context=dict(rubric=RUBRIC,phase=phase,scene=digest(case.scene_mesh),sdf=digest(case.scene_sdf),
                 camera=digest(case.camera_path),model=digest(case.model_path),gender=case.gender,
                 original_image=digest(case.original_image))
    keys={c['id']:hashlib.sha256(json.dumps(dict(context,pose=pose_digest(c['path']),
          contacts=read(c.get('contacts') or case.contacts_path)),sort_keys=True).encode()).hexdigest() for c in candidates}
    reviews={};error=None;calls=0
    with (cache/'score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for i in ids:
            p=cache/(keys[i]+'.json')
            if p.exists():reviews[i]=read(p)
        missing=[c for c in candidates if c['id'] not in reviews]
        # a partial answer is kept (its rows are cached) and only the still-missing candidates are asked again, up to SCORE_ROUNDS rounds
        # within this one scoring pass.
        rounds=0
        while missing and vlm and rounds<int(os.environ.get('SCORE_ROUNDS','3')):
            rounds+=1
            try:
                evidence=out/'evidence';evidence.mkdir(exist_ok=True)
                paths={c['id']:save_render_npz(model,c['path'],evidence/(c['id']+'.npz')) for c in missing}
                sheets=render(case,evidence,paths)
                ids_m=[c['id'] for c in missing]
                prompt=RUBRIC+'\nPHASE:\n'+json.dumps(phase)+'\nIMAGE ORDER: '+getattr(case,'image_label','original scene')+', '+json.dumps(ids_m)
                prompt+=f'\nRETURN EXACTLY {len(ids_m)} row(s) in "scores", one per candidate id {json.dumps(ids_m)}; do not skip any.'
                prompt+='\nCONTACT EXCEPTIONS:\n'+json.dumps({c['id']:[x for x in c['metrics'].get('unified',c['metrics'])['contacts'] if x.get('surface_distance_exception')] for c in missing})
                batch=hashlib.sha256(json.dumps(sorted(keys[c['id']] for c in missing)).encode()).hexdigest()[:16]
                folder=cache/('batch_'+batch)
                # Preserve interrupted requests; resume a completed response,
                # otherwise retry the model step alone in a new attempt folder.
                attempt=0
                while folder.exists() and not (folder/'output.json').exists() and (
                        not list(folder.glob('response_*.txt')) or list(folder.glob('failure_*.json'))):
                    attempt+=1;folder=cache/(f'batch_{batch}_retry{attempt}')
                request=dict(folder=str(folder),prompt=prompt,ids=ids_m,
                             images=[str(case.original_image),*[str(sheets[c['id']]) for c in missing]])
                dump(out/'vlm_request.json',request)
                with (out/'vlm.log').open('a') as log:
                    subprocess.run([PY['agent'],'-m','hsi.keyframe_repair.scoring','--review',str(out/'vlm_request.json')],
                                   cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,check=True)
                result=read(folder/'output.json');calls+=1
                for row in result['scores']:
                    i=row.pop('id');record=dict(row,source=str(folder),input_sha256=keys[i],agent=os.environ.get('WORKFLOW_AGENT','astra'))
                    dump(cache/(keys[i]+'.json'),record);reviews[i]=record
                error=None
            except Exception as e:error=f'{type(e).__name__}: {e}'
            missing=[c for c in candidates if c['id'] not in reviews]
        if missing and not error:error=f'VLM left candidates unscored after {rounds} round(s): {[c["id"] for c in missing]}'
    scores={c['id']:pose_scoring.score(c['metrics'],reviews.get(c['id']),cfg) for c in candidates}
    result=dict(scores=scores,ranking=sorted(ids,key=lambda i:pose_scoring.rank_key(scores[i])),complete=all(s['complete'] for s in scores.values()),
                model_batches=calls,cache=str(cache),error=error)
    if result['complete']:
        best,selection=pose_scoring.select_best([dict(id=i,pose_score=scores[i]) for i in ids])
        result['selection']=dict(selection,id=best['id'])
    dump(out/'scores.json',result);return result


def review(request):
    from hsi.canonical_motion.model_stages import invoke
    def validate(d):
        # a SUBSET of the requested ids is accepted (the caller caches it and asks only for the rest); messages say what is wrong
        rows=d['scores'];want=set(request['ids']);got=[r.get('id') for r in rows]
        assert rows,f'no score rows; expected one per id {sorted(want)}'
        assert set(got)<=want and len(got)==len(set(got)),f'scores must use each requested id once, from {sorted(want)}; got {got}'
        for r in rows:
            assert 0<=pose_scoring.number(r['score'],'VLM score')<=100,f"{r.get('id')}: score must be 0-100"
            assert isinstance(r['reason'],str) and r['reason'],f"{r.get('id')}: reason must be a non-empty string"
            assert isinstance(r['issues'],list) and all(isinstance(x,str) for x in r['issues']),f"{r.get('id')}: issues must be a list of strings"
    invoke(Path(request['folder']),request['prompt'],[Path(p) for p in request['images']],validate,
           resume=True,max_new_tokens=4000,max_attempts=1)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--review',type=Path)
    p.add_argument('--video-chain',type=Path)
    p.add_argument('--stage-dir',type=Path)
    p.add_argument('--frame',type=int)
    p.add_argument('--candidate',action='append',default=[],help='Candidate ID=pose.npz; repeat to compare saved public-tool outputs')
    p.add_argument('--out',type=Path)
    p.add_argument('--no-vlm',action='store_true',help='Numerical diagnostics only; missing visual scores remain incomplete and never become passes')
    args=p.parse_args()
    if args.review:
        review(read(args.review))
    else:
        if not (args.video_chain or args.stage_dir) or args.frame is None or not args.candidate or not args.out:
            p.error('Supply --review, or a case directory, --frame, --candidate and --out')
        from .common import Case,VideoCase,Diagnoser
        case=VideoCase(args.video_chain,args.frame) if args.video_chain else Case(args.stage_dir,args.frame)
        diag=Diagnoser(case);contacts=read(case.contacts_path)['contacts'];rows=[]
        args.out.mkdir(parents=True,exist_ok=True)
        for item in args.candidate:
            ident,path=item.split('=',1)
            metrics,_=diag(dict(np.load(path,allow_pickle=True)),contacts,ident,args.out)
            rows.append(dict(id=ident,path=path,metrics=metrics))
        result=evaluate(case,rows,diag.model,args.out,vlm=not args.no_vlm)
        print(json.dumps(dict(complete=result['complete'],ranking=result['ranking'],error=result['error'])),flush=True)
