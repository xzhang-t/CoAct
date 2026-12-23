#!/usr/bin/env python3
"""GVHMR workflow — Step 4: diagnose a failed silhouette gate and, if the cause
is a *misleading region* in the frame (a poster / photo of a person, or a second
wrong person the detector locked onto), mask that region out of the video so
Steps 2–3 can be retried.

Diagnosis uses the reference human mask (the image-model human region, from
`diff(scene_plate, hsi_output)`; SAM-3D-Body only as a fallback) as the truth for
where the *real* person is:

    mask_g = GVHMR mesh silhouette @ frame   (where GVHMR actually fit a body)
    mask_s = reference human mask            (the correct person)

    IoS(mask_g, mask_s) low  AND  centroids far apart
        -> GVHMR fit a body somewhere the real person is NOT
        -> "distractor" failure (poster / wrong person)  → maskable

The distractor region is ``mask_g & ~dilate(mask_s)`` — where GVHMR put its body,
excluding the true-person area (so the runner is never masked). Its bounding box
(static poster assumption) is blacked out across all frames with ffmpeg.

If the meshes *do* overlap (gate failed for pose/scale reasons, not a
distractor), masking cannot help: the script reports that and exits non-zero
without producing a video, so the workflow stops instead of looping.

Run in the `gvhmr` env. Exit codes: 0 = masked video written (retry),
4 = not a distractor failure (stop), 1 = error.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
# NOTE: importing this chdir's into GVHMR_ROOT; use _abs for user paths.
from gvhmr_eval_mask import render_gvhmr_mask, build_ref_mask, overlap_stats, _abs  # noqa: E402


def _centroid(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def analyze(gvhmr_dir, ref_mask, frame, ios_thr=50.0, far_frac=0.10):
    """Render both silhouettes, decide whether the failure is a distractor, and
    return (is_distractor, info, mask_g, mask_s, (W,H))."""
    mask_g, (W, H) = render_gvhmr_mask(gvhmr_dir, frame)
    mask_s = cv2.resize(ref_mask.astype(np.uint8), (W, H),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    stats = overlap_stats(mask_g, mask_s)
    cg, cs = _centroid(mask_g), _centroid(mask_s)
    diag = float(np.hypot(W, H))
    dist = float(np.hypot(cg[0] - cs[0], cg[1] - cs[1])) if (cg and cs) else diag
    is_distractor = (stats['ios'] < ios_thr) and (dist > far_frac * diag)
    info = dict(ios=stats['ios'], iou=stats['iou'],
                centroid_gvhmr=cg, centroid_ref=cs,
                centroid_dist_px=round(dist, 1), diag_px=round(diag, 1),
                is_distractor=bool(is_distractor))
    return is_distractor, info, mask_g, mask_s, (W, H)


def distractor_box(mask_g, mask_s, W, H, dilate_px=11, box_pad=10, person_margin=10):
    """Bounding box of the region GVHMR fit that is NOT the real person, clipped
    so it never crosses the real person's bounding box (the runner is protected)."""
    k = np.ones((dilate_px, dilate_px), np.uint8)
    mask_s_d = cv2.dilate(mask_s.astype(np.uint8), k, iterations=2).astype(bool)
    distractor = np.logical_and(mask_g, ~mask_s_d)
    # keep the largest connected blob (drop stray edge pixels)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(distractor.astype(np.uint8), 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (st[big, cv2.CC_STAT_LEFT], st[big, cv2.CC_STAT_TOP],
                  st[big, cv2.CC_STAT_WIDTH], st[big, cv2.CC_STAT_HEIGHT])
    x0 = max(0, x - box_pad); y0 = max(0, y - box_pad)
    x1 = min(W, x + w + box_pad); y1 = min(H, y + h + box_pad)

    # clip against the real-person bbox on the dominant separation axis so the
    # mask stays entirely on the distractor side (never covers the runner).
    py, px = np.where(mask_s)
    if len(px):
        px0, py0, px1, py1 = px.min(), py.min(), px.max(), py.max()
        cg, cs = _centroid(mask_g), _centroid(mask_s)
        dx, dy = cg[0] - cs[0], cg[1] - cs[1]
        if abs(dx) >= abs(dy):                         # horizontal separation
            if dx > 0:                                 # distractor to the right
                x0 = max(x0, px1 + person_margin)
            else:                                      # to the left
                x1 = min(x1, px0 - person_margin)
        else:                                          # vertical separation
            if dy > 0:                                 # distractor below
                y0 = max(y0, py1 + person_margin)
            else:                                      # above
                y1 = min(y1, py0 - person_margin)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]  # x,y,w,h


def mask_video(src_video, out_video, box):
    x, y, w, h = box
    cmd = ['ffmpeg', '-y', '-v', 'error', '-i', str(src_video),
           '-vf', f'drawbox=x={x}:y={y}:w={w}:h={h}:color=black:t=fill',
           '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', str(out_video)]
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gvhmr_dir', required=True, help='Failed GVHMR out_dir.')
    # reference human mask — preferred: --plate + --hsi (background differencing)
    p.add_argument('--plate', default=None, help='Background scene plate (human-free).')
    p.add_argument('--hsi', default=None, help='HSI output frame for this keyframe.')
    p.add_argument('--ref_mask', default=None, help='Precomputed human mask png (alternative).')
    p.add_argument('--sam3d_render', default=None, help='SAM-3D-Body render jpg (fallback).')
    p.add_argument('--video', required=True, help='Source video that GVHMR was run on.')
    p.add_argument('--out_video', required=True, help='Where to write the masked video.')
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--ios_thr', type=float, default=50.0,
                   help='IoS below this (with far centroids) = distractor failure.')
    p.add_argument('--debug_png', default=None)
    p.add_argument('--json', default=None)
    a = p.parse_args()

    gvhmr_dir = _abs(a.gvhmr_dir)
    src = _abs(a.video); out_video = _abs(a.out_video)
    ref_mask, ref_src = build_ref_mask(
        sam3d_render=_abs(a.sam3d_render) if a.sam3d_render else None,
        plate=_abs(a.plate) if a.plate else None,
        hsi=_abs(a.hsi) if a.hsi else None,
        ref_mask=_abs(a.ref_mask) if a.ref_mask else None)
    print(f'[step 4] reference: {ref_src}')

    is_distractor, info, mask_g, mask_s, (W, H) = analyze(
        gvhmr_dir, ref_mask, a.frame, ios_thr=a.ios_thr)
    print('[step 4] failure analysis:')
    print(f"   IoS={info['ios']:.1f}%  centroid dist={info['centroid_dist_px']:.0f}px "
          f"({100*info['centroid_dist_px']/info['diag_px']:.0f}% of diag)")

    if not is_distractor:
        print('[step 4] NOT a background/wrong-person distractor '
              '(GVHMR body overlaps the real person). Masking cannot fix this; '
              'stopping. Likely a pose/scale issue → needs a different remedy.')
        if a.json:
            _abs(a.json).write_text(json.dumps({**info, 'action': 'stop'}, indent=2, default=float))
        sys.exit(4)

    box = distractor_box(mask_g, mask_s, W, H)
    if box is None:
        print('[step 4] distractor diagnosed but no maskable region isolated; stopping.')
        sys.exit(4)
    print(f"   reason: misleading region (poster / wrong person) at bbox "
          f"x,y,w,h = {box}  → masking it out.")

    mask_video(src, out_video, box)
    print(f"[step 4] wrote masked video → {out_video}")

    if a.debug_png:
        cap = cv2.VideoCapture(str(out_video)); ok, fr = cap.read(); cap.release()
        if ok:
            cv2.imwrite(str(_abs(a.debug_png)), fr)
    if a.json:
        _abs(a.json).write_text(json.dumps(
            {**info, 'action': 'mask_and_retry', 'mask_box_xywh': box,
             'masked_video': str(out_video)}, indent=2, default=float))
    sys.exit(0)


if __name__ == '__main__':
    main()
