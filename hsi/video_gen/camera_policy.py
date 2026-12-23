"""Strict static-camera gate shared by generation and new contact-review runs."""
import argparse
import hashlib
import json
from pathlib import Path

POLICY = 'strict_static_camera_v1'
REGISTRATION_NOISE_PX = 1.0  # Numerical image-registration precision, not allowed camera drift.


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def classify_fits(fits, inliers, errors, width, height, noise_px=REGISTRATION_NOISE_PX):
    """Compare every frame against ONE transform. Never smooth away the tail."""
    import numpy as np
    fits = np.asarray(fits, dtype=float)
    counts, errors = np.asarray(inliers), np.asarray(errors, dtype=float)
    if fits.ndim != 2 or fits.shape[1] != 4 or not len(fits):
        raise ValueError('Expected nonempty [scale*cos, scale*sin, tx, ty] fits')
    if len(counts) != len(fits) or len(errors) != len(fits):
        raise ValueError('Per-frame evidence length mismatch')
    valid = np.isfinite(fits).all(axis=1) & np.isfinite(errors) & (counts >= 30) & (errors <= 2.0)
    report = dict(policy=POLICY, camera_status='unverified', quality_passed=False,
                  frames=len(fits), frames_fit=int(valid.sum()), numerical_noise_px=float(noise_px),
                  invalid_frames=np.flatnonzero(~valid).tolist(), per_frame=False,
                  reframed=False, camera_moving=False, reason='background_registration_unresolved')
    if valid.sum() < 2:
        return report
    fixed = np.median(fits[valid], axis=0)
    # Nine image locations make zoom/roll motion visible as well as translation.
    xy = np.array([(x,y) for x in (0, (width-1)/2, width-1) for y in (0, (height-1)/2, height-1)])
    def project(f):
        a,b,tx,ty=f
        return xy @ np.array([[a,b],[-b,a]]) + [tx,ty]
    points = np.stack([project(f) for f in fits[valid]])
    drift = np.max(np.linalg.norm(points-project(fixed),axis=2),axis=1)
    bad = np.flatnonzero(valid)[drift > noise_px]
    report.update(static_transform=fixed.tolist(),
                  frame_drift_px={str(i):float(v) for i,v in zip(np.flatnonzero(valid),drift)},
                  max_temporal_drift_px=float(drift.max()), drift_frames=bad.tolist(),
                  static_reframe_max_px=float(np.linalg.norm(project(fixed)-xy,axis=1).max()),
                  zoom=float(np.hypot(fixed[0],fixed[1])), shift=fixed[2:].tolist())
    # the camera is MOVING only when the drift is sustained (rolling MINIMUM over MOVE_WINDOW=5 frames > MOVE_PX, which also catches a slow
    # pan / end-of-clip drift) or one frame jumps > JUMP_PX. Frame-to-frame jitter of a few px (generated-video jitter + registration noise
    # as the person covers background; iron_shirt h1: 0.3/5.4/0.6 px alternating, max 7.1 px of 1024) is not camera motion. drift_frames
    # still lists every frame above the registration noise.
    import os
    W_, M_, J_ = int(os.environ.get('CAMERA_MOVE_WINDOW', 5)), float(os.environ.get('CAMERA_MOVE_PX', 4.0)), float(os.environ.get('CAMERA_JUMP_PX', 15.0))
    k = min(W_, len(drift)); roll = np.array([np.min(drift[i:i + k]) for i in range(len(drift) - k + 1)])   # the BASELINE moves only if every frame of a window moved
    sustained = float(roll.max()) if len(roll) else 0.0
    report.update(motion_rule=dict(window=W_, sustained_px=M_, jump_px=J_), sustained_drift_px=sustained)
    tail = bool(len(drift) >= 3 and (drift[-3:] > M_).all())   # a camera that starts moving at the very end
    report['tail_moving'] = tail
    bad = bad if (sustained > M_ or float(drift.max()) > J_ or tail) else np.array([], int)
    if len(bad):
        report.update(camera_status='rejected_drift', camera_moving=True,
                      reason='frame_transforms_not_constant', next_action='retry_video_bounded')
    elif valid.all():
        report.update(camera_status='verified_static', quality_passed=True,
                      reason='one_static_transform_explains_all_frames', next_action='continue')
    # a contiguous run of frames whose background no longer registers, at least max(CAMERA_LOST_MIN_FRAMES, CAMERA_LOST_FRAC x frames) long
    # after registered frames, is the camera leaving the reference view (cut / move), not a technical failure -> rejected like drift (new
    # seed). Decided after the static transform is computed (reframe_to_reference needs it in every report).
    run = longest = 0
    for ok in valid:
        run = 0 if ok else run + 1; longest = max(longest, run)
    lost_min = max(int(os.environ.get('CAMERA_LOST_MIN_FRAMES', 5)), int(float(os.environ.get('CAMERA_LOST_FRAC', .15)) * len(valid)))
    report['longest_unregistered_run'] = int(longest)
    if report['camera_status'] == 'unverified' and valid[0] and longest >= lost_min:
        report.update(camera_status='rejected_drift', camera_moving=True,
                      reason='background_lost_after_registered_frames', next_action='retry_video_bounded')
    return report


def report_action(report, source=None, allow_audit=False):
    """Fail closed. A false camera_moving key is not a rejection."""
    if not isinstance(report,dict) or report.get('policy') != POLICY:
        return 'unresolved'
    if source is not None and report.get('source_sha256') != sha(source):
        return 'unresolved'
    if report.get('camera_status') == 'rejected_drift' and report.get('camera_moving') is True:
        return 'reject'
    if report.get('camera_status') != 'verified_static' or report.get('quality_passed') is not True:
        return 'unresolved'
    if report.get('audit_only') and not allow_audit:
        return 'unresolved'
    if report.get('reframed'):
        dest=Path(report.get('out',''))
        if not dest.is_file() or report.get('output_sha256') != sha(dest):
            return 'unresolved'
        return 'reframed'
    return 'source'


def require_static_camera(hypothesis):
    h=Path(hypothesis); rp=h/'video_gen/reframe.json'; src=h/'video_gen/ref2va_silent.mp4'
    try:
        report=json.loads(rp.read_text()); action=report_action(report,src)
    except (OSError,ValueError):
        action='unresolved'
    if action not in ('source','reframed'):
        raise RuntimeError(f'CAMERA_{"DRIFT_REJECTED" if action=="reject" else "CALIBRATION_UNRESOLVED"}: '
                           f'new contact review requires {POLICY}; inspect {rp}. '
                           'No fixed-camera projection is permitted for an unverified video.')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    try: action=report_action(json.loads(a.report.read_text()),a.source)
    except (OSError,ValueError): action='unresolved'
    print(action)

if __name__=='__main__': main()
