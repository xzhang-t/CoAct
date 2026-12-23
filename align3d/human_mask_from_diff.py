#!/usr/bin/env python3
"""Human mask for an inpainted frame via background differencing.

The generated frames are a human inpainted into a known scene *plate*, so the
human region is simply where the HSI output differs from the plate:

    mask = large connected change between  plate  and  hsi_output

Anything present in BOTH images (walls, treadmill, and crucially a wall poster
of a person) cancels — so the mask is the real inpainted human only, with none
of the distractors that fool a detector. This replaces the SAM-3D-Body render
as the ground-truth human silhouette for the Step-3 gate and Step-4 analysis.

Importable: ``human_mask_from_diff(plate, hsi, ...) -> (mask_bool HxW)`` at the
HSI image resolution.
"""

import numpy as np
import cv2


def human_mask_from_diff(plate_path, hsi_path, thr=20.0,
                         open_k=3, close_k=11, keep='largest',
                         min_area_frac=0.005):
    """Binary human mask (HxW bool) at the HSI image's resolution."""
    plate = cv2.imread(str(plate_path))
    hsi = cv2.imread(str(hsi_path))
    if plate is None or hsi is None:
        raise FileNotFoundError(f'could not read plate={plate_path} or hsi={hsi_path}')
    H, W = hsi.shape[:2]
    if plate.shape[:2] != (H, W):
        plate = cv2.resize(plate, (W, H))  # same framing, different resolution

    # perceptual (Lab) L2 difference is robust to small tone shifts from img2img
    lab_p = cv2.cvtColor(plate, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_h = cv2.cvtColor(hsi, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist = np.sqrt(((lab_p - lab_h) ** 2).sum(2))

    m = (dist > thr).astype(np.uint8)
    if open_k:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    if close_k:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))

    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros((H, W), bool)
    areas = st[1:, cv2.CC_STAT_AREA]
    if keep == 'largest':
        idx = [1 + int(np.argmax(areas))]
    else:  # 'all' components above min_area_frac
        idx = [1 + i for i, ar in enumerate(areas) if ar >= min_area_frac * H * W]
        if not idx:
            idx = [1 + int(np.argmax(areas))]
    return np.isin(lbl, idx)




