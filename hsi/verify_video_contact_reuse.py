#!/usr/bin/env python3
"""Configurable Path A evidence preparation and visual verification.

Old contacts are hypotheses, never ground truth. Scene-specific grounding of
changed contacts is an explicit downstream step, not an automatic nearest snap.
Run compute and model calls on a Slurm compute node.
"""
import json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def dump(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare(c):
    import cv2,numpy as np
    from PIL import Image,ImageDraw,ImageFont
    start=time.monotonic();out=Path(c['output_dir']);frames=out/'frames';frames.mkdir(exist_ok=True)
    camera=json.loads(Path(c['camera']).read_text());old=json.loads(Path(c['source_contact_file']).read_text());matching=json.loads(Path(c['matching_file']).read_text())
    if old.get('contact_coverage_complete') is False:
        raise ValueError('Draft contact coverage is unresolved; inspect the export coverage report before video verification')
    cap=cv2.VideoCapture(c['video']);fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(3));h=int(cap.get(4))
    assert [w,h]==camera['resolution'] and n==matching['n_video_frames']
    for vf in range(n):
        ok,im=cap.read();assert ok
        dest=frames/f'vf_{vf:04d}.png'
        if not dest.exists():Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).save(dest)
    cap.release();font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    oldby={f['frame']:f for f in old['frames']};sample=set(range(0,n,max(1,round(fps/3))))|{n-1}
    for m in matching['keyframes']:
        # low-confidence match: sample a wider window so the review can pick the moment from the video itself
        sample.update(max(0,min(n-1,m['video_frame']+round(s*fps))) for s in ([-1.5,-1,-.667,-.333,0,.333,.667,1,1.5] if m.get('low_confidence') else [-.5,-.333,-.167,0,.167,.333,.5]))
    sample=sorted(sample);crop=c['crop'];cw,ch=crop[2]-crop[0],crop[3]-crop[1];sheets=[]
    for page,i in enumerate(range(0,len(sample),8)):
        sheet=Image.new('RGB',(cw*4,(ch+28)*2),'#101820');d=ImageDraw.Draw(sheet)
        for j,vf in enumerate(sample[i:i+8]):
            x,y=j%4*cw,j//4*(ch+28);d.text((x+5,y+5),f'VF {vf} | {vf/fps:.3f}s',fill='white',font=font);sheet.paste(Image.open(frames/f'vf_{vf:04d}.png').crop(crop),(x,y+28))
        dest=out/f'video_context_{page:02d}.png';sheet.save(dest);sheets.append(str(dest))
    K=np.array(camera['K']);W=np.array(camera['world_to_camera_opencv']);comparisons=[];records=[];registrations={}
    def project(p):
        q=(np.c_[np.array(p),np.ones(len(p))]@W.T)[:,:3]@K.T
        return q[:,:2]/q[:,2,None]
    for m in matching['keyframes']:
        kf,vf=m['keyframe'],m['video_frame'];f=oldby[kf];ref=Path(c['old_branch'])/f'renders/{c["variant"]}/frame_{kf:04d}__reference.png'
        raw=cv2.imread(str(frames/f'vf_{vf:04d}.png'));a=cv2.imread(str(ref));mask=np.full((h,w),255,np.uint8);mask[crop[1]:crop[3],crop[0]:crop[2]]=0
        def register(mask):
            sift=cv2.SIFT_create(nfeatures=3000);ka,da=sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),mask);kb,db=sift.detectAndCompute(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY),mask)
            if da is None or db is None:return None,None,None,None
            matches=[pair[0] for pair in cv2.BFMatcher().knnMatch(da,db,k=2) if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
            if len(matches)<8:return None,None,None,None
            pa=np.float32([ka[m.queryIdx].pt for m in matches]);pb=np.float32([kb[m.trainIdx].pt for m in matches]);H,keep=cv2.findHomography(pa,pb,cv2.RANSAC,3.)
            return H,keep,pa,pb
        H,keep,pa,pb=register(mask);method='sift_outside_human_roi'
        # the union human ROI can cover most of the object, leaving too little background. Retry excluding only this keyframe's dilated body
        # mask; the Ref2VA video is rendered from the reference camera (reframe check: no zoom / no camera motion), so identity is the last
        # resort.
        if H is None or keep.sum()<20:
            bm=Path(str(ref).replace('__reference.png','__reference_mask.png'))
            if bm.exists():
                body=cv2.dilate((cv2.imread(str(bm),0)>127).astype(np.uint8),np.ones((61,61),np.uint8));H,keep,pa,pb=register(np.where(body>0,0,255).astype(np.uint8));method='sift_outside_body_mask'
        if H is None or keep.sum()<20:
            H=np.eye(3);keep=np.zeros((0,1),np.uint8);method='identity_reference_camera';print(f'[prepare] background registration weak at VF {vf}: identity (same reference camera)')
            registration=dict(H_render_to_video=H.tolist(),inliers=0,median_error_px=None,source_reference=str(ref),human_roi_excluded=crop,method=method)
        else:
            err=np.linalg.norm(cv2.perspectiveTransform(pa[:,None],H)[:,0]-pb,axis=1)
            registration=dict(H_render_to_video=H.tolist(),inliers=int(keep.sum()),median_error_px=float(np.median(err[keep.ravel().astype(bool)])),source_reference=str(ref),human_roi_excluded=crop,method=method)
        registrations[str(vf)]=registration
        im=Image.open(frames/f'vf_{vf:04d}.png').convert('RGB');dr=ImageDraw.Draw(im);contacts=[]
        for i,a in enumerate(f['contacts'],1):
            uv=project([a['target_world']]);uv=cv2.perspectiveTransform(uv.astype(np.float32)[:,None],H)[0,0];x,y=uv
            if 0<=x<w and 0<=y<h:dr.line((x-6,y-6,x+6,y+6),fill='#ffa52d',width=3);dr.line((x-6,y+6,x+6,y-6),fill='#ffa52d',width=3);dr.text((x+7,y-12),str(i),fill='#ffa52d',font=font,stroke_width=2,stroke_fill='black')
            contacts.append(dict(id=a['contact_id'],feature=a['feature'],target_world=a['target_world'],geometry_status=a['geometry_status'],evidence=a['evidence'],number=i,pixel_xy=uv.tolist(),in_view=bool(0<=x<w and 0<=y<h)))
        im.save(out/f'old_overlay_kf_{kf:04d}_vf_{vf:04d}.png')
        panel=Image.new('RGB',(cw*3,ch+55),'#101820');pd=ImageDraw.Draw(panel)
        for i,(img,label) in enumerate([(Image.open(ref),f'Old source pose KF {kf}'),(Image.open(frames/f'vf_{vf:04d}.png'),f'Current video VF {vf}'),(im,'OLD targets = orange X')]):
            panel.paste(img.crop(crop),(i*cw,55));pd.text((i*cw+5,5),label,fill='white',font=font)
        pd.text((5,29),f['phase'],fill='white',font=font);dest=out/f'comparison_kf_{kf:04d}.png';panel.save(dest);comparisons.append(str(dest))
        records.append(dict(old_keyframe=kf,proposed_video_frame=vf,match_confidence='low' if m.get('low_confidence') else 'normal',phase=f['phase'],action=f['action'],old_contacts=contacts,source_reference=str(ref)))
    dense_path=Path(old['exported_frame_specs']) if old.get('exported_frame_specs') else Path(old['source_draft'])/'frame_specs.json';dense=json.loads(dense_path.read_text());segments=[]
    for f in dense:
        state=[dict(feature=a['body_point'],support=a.get('support'),target_world=a['target_world']) for a in f['constraints'] if a.get('contact')]
        if not segments or segments[-1]['phase']!=f['phase_id']:
            segments.append(dict(phase=f['phase_id'],old_frame_interval=[f['frame'],f['frame']],action=f['action']))
        else:segments[-1]['old_frame_interval'][1]=f['frame']
    dump(out/'old_contacts_snapshot.json',old);dump(out/'old_dense_specs.json',dense);dump(out/'camera.json',camera);dump(out/'camera_registration.json',registrations)
    original=cv2.VideoCapture(c['source_video']);sfps=original.get(cv2.CAP_PROP_FPS);sn=int(original.get(cv2.CAP_PROP_FRAME_COUNT));original.release()
    dump(out/'inputs.json',dict(**{k:v for k,v in c.items() if k!='camera'},camera=camera,frame_count=n,fps=fps,resolution=[w,h],frame_index_origin=0,source_fps=sfps,source_frame_count=sn,
        source_frame_mapping=[dict(video_frame=i,source_frame=min(sn-1,round(i/fps*sfps)),method='Nearest timestamp, not decoded pixel identity') for i in range(n)],
        hashes={k:sha(c[k]) for k in ['video','source_video','source_contact_file','matching_file','camera','scene_mesh']},
        sampled_frames=sample,sheets=sheets,comparison_sheets=comparisons,old_phases=segments,records=records,
        old_targets_are_hypotheses=True,prior_coordinate_reuse_authorized=True,preparation_seconds=time.monotonic()-start))
    print('PREPARED',n,'frames',len(sample),'evidence images',flush=True)





