"""Inspect background camera motion and export a prefix, preserving the source.

Uses generated frame zero as the tracking reference (not a rendered image).
The onset diagnostic is separate from the strict static-camera acceptance gate.
Run on a compute holder. No model calls and no per-frame image warps.
"""
from pathlib import Path
import numpy as np


def detect(video, mask_dir=None, tolerance_px=1., consecutive=5):
    import cv2
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    ok,first=cap.read()
    if not ok:raise ValueError('Cannot decode source video')
    gray=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY);height,width=gray.shape
    mask=np.ones_like(gray)*255
    if mask_dir:
        paths=list(Path(mask_dir).glob('frame_*__reference_mask.png'))
        if not paths:raise ValueError('No body masks found')
        body=np.zeros_like(gray)
        for p in paths:
            m=cv2.imread(str(p),0)
            body=np.maximum(body,cv2.resize(m,(width,height)))
        body=cv2.dilate((body>127).astype('uint8'),np.ones((31,31),np.uint8))
        mask[body>0]=0
    points=cv2.goodFeaturesToTrack(gray,maxCorners=500,qualityLevel=.01,minDistance=12,mask=mask)
    if points is None or len(points)<30:raise ValueError('Too few background features')
    grid=np.array([(x,y) for x in (0,(width-1)/2,width-1) for y in (0,(height-1)/2,height-1)])
    rows=[dict(frame=0,time_s=0.,valid=True,points=len(points),max_motion_px=0.,center_shift_px=[0.,0.])]
    frame=1
    while True:
        ok,rgb=cap.read()
        if not ok:break
        g=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
        p,st,err=cv2.calcOpticalFlowPyrLK(gray,g,points,None,winSize=(31,31),maxLevel=4)
        back,bs,_=cv2.calcOpticalFlowPyrLK(g,gray,p,None,winSize=(31,31),maxLevel=4)
        good=st.ravel().astype(bool)&bs.ravel().astype(bool)&(np.linalg.norm(back-points,axis=2).ravel()<1.)
        a=points.reshape(-1,2)[good];b=p.reshape(-1,2)[good]
        row=dict(frame=frame,time_s=frame/fps,valid=False,points=int(good.sum()))
        if len(a)>=30:
            A,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.)
            if A is not None and inliers is not None and inliers.sum()>=30:
                displacement=grid@A[:,:2].T+A[:,2]-grid
                residual=np.linalg.norm(a@A[:,:2].T+A[:,2]-b,axis=1)[inliers.ravel().astype(bool)]
                row.update(valid=True,inliers=int(inliers.sum()),max_motion_px=float(np.linalg.norm(displacement,axis=1).max()),
                           center_shift_px=displacement[4].tolist(),transform=A.tolist(),median_residual_px=float(np.median(residual)))
        rows.append(row);frame+=1
    cap.release()
    onset=None
    for i in range(1,len(rows)-consecutive+1):
        window=rows[i:i+consecutive]
        if all(r['valid'] and r['max_motion_px']>tolerance_px for r in window):onset=i;break
    return dict(source=str(Path(video).resolve()),fps=fps,frames=len(rows),resolution=[width,height],
        method='Frame-zero background optical flow, forward/backward checked, robust similarity transform',
        mask_dir=str(mask_dir) if mask_dir else None,tolerance_px=tolerance_px,consecutive_frames=consecutive,
        first_sustained_motion_frame=onset,onset_seconds=onset/fps if onset is not None else None,frames_report=rows,
        acceptance='Diagnostic only; a cropped prefix is not automatically certified by the strict camera gate')







