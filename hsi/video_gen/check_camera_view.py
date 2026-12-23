"""Camera-view guard for GVHMR keyframe align.
washing_hand_view_kf2: the keyframes were re-rendered from the reference camera while the Ref2VA video was generated from
the 16 mm view camera; the reframe check compares the video against generation.json's reference images (the right view),
so nothing flagged it. This compares the hypothesis's own keyframe render camera with the camera of those references.
    python3 check_camera_view.py <hypothesis dir> -> prints CAMERA_VIEW_OK / CAMERA_VIEW_MISMATCH ...; exit 1 on mismatch"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(sys.argv[1]); own = H / 'keyframe_renders/optimized/camera.json'; g = H / 'video_gen/generation.json'
refs = json.loads(g.read_text()).get('references') or [] if g.exists() else []
src = Path(refs[0]).parent / 'camera.json' if refs else None
if src is None or not src.exists() or not own.exists():
    print('CAMERA_VIEW_UNCHECKED', H, 'no generation references' if src is None else f'missing {src if not src.exists() else own}'); sys.exit(0)
a, b = json.loads(own.read_text()), json.loads(src.read_text())
dT = float(np.abs(np.subtract(a['world_to_camera_opencv'], b['world_to_camera_opencv'])).max()); dK = float(np.abs(np.subtract(a['K'], b['K'])).max())
if dT > 1e-4 or dK > 1e-3:
    print(f'CAMERA_VIEW_MISMATCH {H} keyframe renders {own} != video references {src} (max |dT| {dT:.4f}, |dK| {dK:.2f})'); sys.exit(1)
print('CAMERA_VIEW_OK', H)
