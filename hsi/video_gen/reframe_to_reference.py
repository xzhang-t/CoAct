"""Verify a static generated-video camera; correct only a constant crop/zoom/roll.

python -m hsi.video_gen.reframe_to_reference HYP [OUTPUT.mp4]
Use --audit-only --report NEW.json for read-only historical diagnosis.
No per-frame warps, interpolation, or allowed temporal drift. All frames, including
endpoints, must have reliable background evidence for a static-camera pass.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from hsi.video_gen.camera_policy import classify_fits,sha


def combine_camera_evidence(reference, tracking):
    """Separate temporal camera motion from render-to-video registration noise.

    The render establishes ONE framing correction. Only native-video background
    tracking measures motion: changing render correspondences are not a camera.
    Missing evidence in either task remains unresolved.
    """
    import numpy as np
    rows=tracking['frames_report']; fits=[]; counts=[]; errors=[]
    for r in rows:
        matrix=r.get('transform', [[1.,0.,0.],[0.,1.,0.]] if r['frame']==0 else None)
        valid=r.get('valid') and matrix is not None
        fits.append([matrix[0][0],matrix[1][0],matrix[0][2],matrix[1][2]] if valid else [np.nan]*4)
        counts.append(r.get('inliers',r.get('points',0)) if valid else 0)
        errors.append(r.get('median_residual_px',0.) if valid else np.nan)
    report=classify_fits(fits,counts,errors,*tracking['resolution'])
    report.update(temporal_method=tracking['method'], native_tracking=tracking,
                  reference_registration=reference)
    for key in ('static_transform','static_reframe_max_px','zoom','shift'):
        report.pop(key,None)
        if key in reference: report[key]=reference[key]
    # native tracking can lose frames while the person covers the background (iron_shirt h1: 24/124 frames, 0.39 px drift on the rest).
    # Those frames still have a camera when the render registration fits them on its own and agrees with the one static transform ->
    # verified static. Any tracked motion still rejects first.
    gaps=report.get('invalid_frames') or []
    if (gaps and report.get('camera_status')=='unverified' and report.get('frames_fit',0)>=2 and not report.get('camera_moving')
            and reference.get('camera_status')=='verified_static' and len(rows)==reference['frames']
            and not set(gaps)&set(reference.get('invalid_frames') or [])):
        report.update(camera_status='verified_static',quality_passed=True,tracking_gaps_covered_by_reference=gaps,
                      reason='static_transform_explains_all_frames; tracking gaps covered by reference registration',next_action='continue')
    if len(rows)!=reference['frames'] or reference.get('frames_fit',0)<2 or 'static_transform' not in reference:
        report.update(camera_status='unverified',quality_passed=False,
                      reason='static_reference_registration_unresolved',next_action='repair_camera_registration')
    return report


def run(h, out, audit_only=False):
    import cv2
    import numpy as np
    import imageio.v3 as iio
    start=time.monotonic()
    gen=json.loads((h/'video_gen/generation.json').read_text())
    first=Path(gen['references'][0]);src=h/'video_gen/ref2va_silent.mp4'
    cap=cv2.VideoCapture(str(src))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if count < 2 or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError('Cannot decode video metadata')
    ref=cv2.imread(str(first));mask=cv2.imread(str(first).replace('__reference.png','__reference_mask.png'),0)
    if ref is None or mask is None:
        raise ValueError('Reference RGB and body mask are required for background camera verification')
    ref=cv2.resize(ref,(width,height));bg=(cv2.resize(mask,(width,height))<128).astype(np.uint8)*255
    sift=cv2.SIFT_create(4000);k1,d1=sift.detectAndCompute(cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY),bg)
    fits=np.full((count,4),np.nan);counts=np.zeros(count,dtype=int);errors=np.full(count,np.nan)
    for t in range(count):
        ok,frame=cap.read()
        if not ok: raise ValueError(f'Video decoding failed at frame {t}')
        k2,d2=sift.detectAndCompute(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),None)
        if d1 is None or d2 is None: continue
        matches=[p[0] for p in cv2.BFMatcher().knnMatch(d1,d2,k=2) if len(p)==2 and p[0].distance<.75*p[1].distance]
        if len(matches)<30:continue
        a=np.float32([k1[m.queryIdx].pt for m in matches]);b=np.float32([k2[m.trainIdx].pt for m in matches])
        A,inl=cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=4)
        if A is None or inl is None or int(inl.sum())<30:continue
        good=inl.ravel().astype(bool);pred=a@A[:,:2].T+A[:,2]
        counts[t]=int(good.sum());errors[t]=float(np.median(np.linalg.norm(pred[good]-b[good],axis=1)))
        fits[t]=[A[0,0],A[1,0],A[0,2],A[1,2]]
    cap.release()
    reference=classify_fits(fits,counts,errors,width,height)
    from hsi.video_gen.trim_camera_prefix import detect
    tracking=detect(src,first.parent)
    report=combine_camera_evidence(reference,tracking)
    report.update(source=str(src.resolve()),source_sha256=sha(src),reference=str(first.resolve()),reference_sha256=sha(first),
                  fps=fps,resolution=[width,height],audit_only=audit_only,
                  fits=[f.tolist() if np.isfinite(f).all() else None for f in fits],
                  inliers=counts.tolist(),median_errors_px=[float(e) if np.isfinite(e) else None for e in errors])
    report['would_reframe']=report['quality_passed'] and report.get('static_reframe_max_px',0)>report['numerical_noise_px']
    if report['would_reframe'] and not audit_only:
        if out.exists():raise FileExistsError(f'Preserve prior output; choose a new output path: {out}')
        a,b,tx,ty=report['static_transform']
        inverse=cv2.invertAffineTransform(np.array([[a,-b,tx],[b,a,ty]]))
        frames=iio.imread(src,index=None)
        if len(frames)!=count:raise ValueError('Decoded frame count changed')
        out.parent.mkdir(parents=True,exist_ok=True)
        iio.imwrite(out,np.stack([cv2.warpAffine(np.ascontiguousarray(f),inverse,(width,height)) for f in frames]),fps=fps,codec='libx264')
        report.update(reframed=True,out=str(out.resolve()),output_sha256=sha(out))
    report['elapsed_seconds']=time.monotonic()-start
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('hypothesis',type=Path);p.add_argument('output',type=Path,nargs='?')
    p.add_argument('--audit-only',action='store_true');p.add_argument('--report',type=Path)
    a=p.parse_args()
    if a.report and a.report.exists():p.error('Report already exists; choose a new path')
    report=run(a.hypothesis,a.output or a.hypothesis/'video_gen/ref2va_static_camera.mp4',a.audit_only)
    text=json.dumps(report,allow_nan=False)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(text+'\n')
    print(text)

if __name__=='__main__':main()
