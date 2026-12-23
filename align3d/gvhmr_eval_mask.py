#!/usr/bin/env python3
"""GVHMR workflow — Step 3: silhouette-agreement gate between the GVHMR result
and the reference human mask.

The reference is the human region produced by the image model — obtained by
background differencing the generated (HSI) frame against the human-free scene
plate (`human_mask_from_diff.py`). This is the preferred source: the inpainted
human is exactly what differs from the plate, so posters / photos-of-people in
the background cancel out. A SAM-3D-Body render or a precomputed mask png can be
used as a fallback (see `build_ref_mask`).

We render the GVHMR SMPL body at the matching frame to a 2D silhouette and
measure how well it overlaps the reference mask in image space:

    render GVHMR SMPL mesh @ frame  -> mask_g   (on black, non-black = body)
    reference human mask            -> mask_s   (image-model diff, or fallback)
    resize mask_s -> mask_g canvas, compute overlap

Metrics reported (percent):
    iou   = |g ∩ s| / |g ∪ s|
    ios   = |g ∩ s| / min(|g|, |s|)    (default gate — tolerant of scale)
    recall_g = |g ∩ s| / |g|,  recall_s = |g ∩ s| / |s|

Gate: if the chosen metric > --threshold (default 80) -> PASS, else FAIL
(the workflow then proceeds to Step 4).

Run in the `gvhmr` env (needs pytorch3d + the SMPL-X body model).
"""
import hsi_paths
import os
import sys
from pathlib import Path

import numpy as np

ORIG_CWD = Path(os.getcwd()).resolve()  # before we chdir into GVHMR
GVHMR_ROOT = Path(hsi_paths.GVHMR)
sys.path.insert(0, str(GVHMR_ROOT))
os.chdir(GVHMR_ROOT)  # relative body-model / asset paths


def _abs(p):
    """Resolve a user path against the original cwd (we've since chdir'd)."""
    p = Path(p)
    return p if p.is_absolute() else (ORIG_CWD / p).resolve()

import torch  # noqa: E402
import cv2  # noqa: E402
from hmr4d.utils.smplx_utils import make_smplx  # noqa: E402
from hmr4d.utils.vis.renderer import Renderer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_mask_from_diff import human_mask_from_diff  # noqa: E402


def render_gvhmr_mask(gvhmr_dir: Path, frame: int):
    """Binary silhouette of the GVHMR SMPL body at `frame` (H, W) bool + (W,H)."""
    pred = torch.load(Path(gvhmr_dir) / 'hmr4d_results.pt', map_location='cuda')
    smplx = make_smplx('supermotion').cuda()
    smplx2smpl = torch.load('hmr4d/utils/body_model/smplx2smpl_sparse.pt').cuda()
    faces_smpl = make_smplx('smpl').faces

    params = pred['smpl_params_incam']
    n = params['body_pose'].shape[0]
    if frame < 0:
        frame += n
    assert 0 <= frame < n, f'frame {frame} out of range [0,{n})'
    one = {k: v[frame:frame + 1].cuda() for k, v in params.items()}
    smplx_out = smplx(**one)
    verts = torch.matmul(smplx2smpl, smplx_out.vertices[0])  # (6890, 3)

    K = pred['K_fullimg'][0].cuda()
    W = int(round(float(K[0, 2]) * 2))
    H = int(round(float(K[1, 2]) * 2))
    renderer = Renderer(W, H, device='cuda', faces=faces_smpl, K=K)
    black = np.zeros((H, W, 3), np.uint8)
    img = renderer.render_mesh(verts.cuda(), black, [1.0, 1.0, 1.0])
    mask = img.sum(axis=2) > 10
    return mask, (W, H)


def sam3d_mask(render_jpg: Path, white_thr: int = 720):
    """Binary silhouette from a SAM-3D-Body 'rendered' jpg (mesh on white)."""
    im = cv2.imread(str(render_jpg))[:, :, ::-1].astype(np.int32)  # RGB
    return im.sum(axis=2) < white_thr  # non-white = body


def build_ref_mask(sam3d_render=None, plate=None, hsi=None, ref_mask=None, diff_thr=20.0):
    """Reference human silhouette (HxW bool) from whichever source is given.

    Preferred: background differencing (plate + hsi) — the inpainted-human region,
    free of posters/distractors. Falls back to a SAM-3D-Body render or a
    precomputed mask png.
    """
    if plate is not None and hsi is not None:
        return human_mask_from_diff(plate, hsi, thr=diff_thr), 'diff(plate, hsi)'
    if ref_mask is not None:
        return cv2.imread(str(ref_mask), cv2.IMREAD_GRAYSCALE) > 127, f'mask {Path(ref_mask).name}'
    if sam3d_render is not None:
        return sam3d_mask(sam3d_render), f'sam3d {Path(sam3d_render).name}'
    raise SystemExit('no reference given: pass --plate/--hsi, --ref_mask, or --sam3d_render')


def overlap_stats(mask_g: np.ndarray, mask_s: np.ndarray):
    inter = np.logical_and(mask_g, mask_s).sum()
    union = np.logical_or(mask_g, mask_s).sum()
    ag, as_ = mask_g.sum(), mask_s.sum()
    f = lambda a, b: 100.0 * a / b if b else 0.0
    return dict(iou=f(inter, union), ios=f(inter, min(ag, as_)),
                recall_g=f(inter, ag), recall_s=f(inter, as_),
                area_g=int(ag), area_s=int(as_), inter=int(inter), union=int(union))






