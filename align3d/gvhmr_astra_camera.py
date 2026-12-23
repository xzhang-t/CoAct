#!/usr/bin/env python3
"""GVHMR astra workflow — Step 1: read the fixed render camera and the
keyframe / human-mask pairs from an astra keyframe directory.

The keyframe dir supplies ONLY the camera and the human masks; the true input
is the H3-generated video. Used from the dir:

    <keyframe_dir>/camera.json K, lens, Blender pose, OpenCV pose, conventions
    <keyframe_dir>/frame_NNNN__<view>_mask.png human silhouette (0/255) on the camera canvas

The render images (frame_NNNN__<view>.png) and the astra bodies are never read.

camera.json is exact — it is the camera the renderer used — so unlike the
scannetpp workflow (gvhmr_gt_camera.py) nothing is looked up or inferred:

  intrinsics `K` (fl_x, fl_y, cx, cy) on `resolution` (w, h)
  pose `world_to_camera_opencv`⁻¹, cross-checked against
               `matrix_world` · diag(1,-1,-1,1) (Blender/OpenGL camera → OpenCV)
  world frame "Original scene coordinates, metres" = the scan mesh frame
               (verified for roman_chair: the Blender reference camera equals the
               scannetpp DSLR pose mapped through human2scene's correction to 2e-7)

GVHMR f_mm is the diagonal 35 mm-equivalent focal (gvhmr_gt_camera.py):

    f_mm = ½(fl_x + fl_y) · sqrt(24² + 36²) / sqrt(w² + h²)

It is resolution independent, so a video rendered/generated at another size but
the SAME aspect ratio reproduces the same FOV. A different aspect ratio means
the camera does not describe the video — the workflow refuses that.

Keyframe → video frame mapping (`map_keyframes_to_video`):
  flf (default) keyframe i of K sits at round(i·(F-1)/(K-1)) of the F-frame
          video — the FLF-video convention shared with extract_gvhmr_keyframes.py
          and gvhmr_step6_render.py (uniform 30 fps interpolation keeps fractions).
  native the number in `frame_NNNN` IS a frame of the rendered draft motion
          (1-based, `--draft_frames` long, default = the largest NNNN); it is
          rescaled to the F frames GVHMR actually has.
  explicit `--eval_frames` lists the video frame per keyframe.

Usage
-----
    python align3d/gvhmr_astra_camera.py --keyframe_dir <dir> [--video <mp4>] [--json out.json]

Importable: resolve_astra_inputs, load_camera, list_keyframes,
map_keyframes_to_video, find_scene_mesh, video_info.
"""
import hsi_paths
import argparse
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIAG_FULLFRAME_MM = (24.0 ** 2 + 36.0 ** 2) ** 0.5  # 43.2666…, GVHMR create_camera_sensor
FRAME_RE = re.compile(r'^frame_(\d+)__(.+?)(_mask)?\.png$')
CV_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # Blender/OpenGL camera axes <-> OpenCV camera axes


# ── camera ──────────────────────────────────────────────────────────────────
def f_mm_from_intrinsics(fl_x: float, fl_y: float, w: int, h: int) -> float:
    return 0.5 * (float(fl_x) + float(fl_y)) * DIAG_FULLFRAME_MM / math.hypot(w, h)


def load_camera(camera_json) -> dict:
    """Parse an astra camera.json into GVHMR-workflow camera fields.

    Returns fl_x, fl_y, cx, cy, w, h, f_mm, hfov/vfov, T_cam2world (OpenCV
    camera → scene-mesh world, 4x4 list), provenance and any consistency notes.
    Raises on an internally inconsistent file (pose or focal mismatch).
    """
    path = Path(camera_json)
    d = json.loads(path.read_text())
    K = np.asarray(d['K'], float)
    w, h = (int(x) for x in d['resolution'])
    fl_x, fl_y, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    notes = []

    T_cv = T_bl = None
    if 'world_to_camera_opencv' in d:
        T_cv = np.linalg.inv(np.asarray(d['world_to_camera_opencv'], float))
    if 'matrix_world' in d:
        T_bl = np.asarray(d['matrix_world'], float) @ CV_FLIP
    if T_cv is None and T_bl is None:
        raise ValueError(f'{path}: neither world_to_camera_opencv nor matrix_world present')
    if T_cv is not None and T_bl is not None:
        diff = float(np.abs(T_cv - T_bl).max())
        if diff > 1e-4:
            raise ValueError(f'{path}: world_to_camera_opencv and matrix_world disagree '
                             f'(max abs diff {diff:.3g}); conventions unclear — stop.')
    T = T_cv if T_cv is not None else T_bl

    if d.get('lens_mm') and d.get('sensor_width_mm'):
        fit = str(d.get('sensor_fit', 'HORIZONTAL')).upper()
        if fit == 'VERTICAL' and d.get('sensor_height_mm'):
            fx_lens = float(d['lens_mm']) / float(d['sensor_height_mm']) * h
        elif fit == 'AUTO':
            fx_lens = float(d['lens_mm']) / float(d['sensor_width_mm']) * max(w, h)
        else:
            fx_lens = float(d['lens_mm']) / float(d['sensor_width_mm']) * w
        rel = abs(fx_lens - fl_x) / fl_x
        if rel > 1e-3:
            raise ValueError(f'{path}: K[0,0]={fl_x:.3f} but lens/sensor give {fx_lens:.3f} '
                             f'({100 * rel:.2f} % off) — which one did the renderer use?')
    if abs(fl_x - fl_y) / fl_x > 1e-3:
        notes.append(f'anisotropic focal fl_x={fl_x:.3f} fl_y={fl_y:.3f}; GVHMR uses a single '
                     f'focal (their mean)')
    off = max(abs(cx - w / 2), abs(cy - h / 2))
    if off > 1.0:
        notes.append(f'principal point is {off:.1f} px off-centre; GVHMR assumes a centred '
                     f'principal point (K_fullimg) — expect a small systematic shift')
    f_mm = f_mm_from_intrinsics(fl_x, fl_y, w, h)
    return dict(
        fl_x=fl_x, fl_y=fl_y, cx=cx, cy=cy, w=w, h=h,
        f_mm=f_mm, f_mm_int=int(round(f_mm)),
        hfov_deg=round(2 * math.degrees(math.atan(w / (2 * fl_x))), 2),
        vfov_deg=round(2 * math.degrees(math.atan(h / (2 * fl_y))), 2),
        T_cam2world=T.tolist(),
        camera_centre_world=T[:3, 3].tolist(),
        origin='astra camera.json (fixed render camera, exact)',
        source=str(path.resolve()),
        lens_mm=d.get('lens_mm'), sensor_width_mm=d.get('sensor_width_mm'),
        sensor_fit=d.get('sensor_fit'), camera_type=d.get('type'),
        conventions=d.get('conventions'), scope=d.get('scope'),
        notes=notes,
    )


# ── keyframes ───────────────────────────────────────────────────────────────
def list_keyframes(keyframe_dir, view: Optional[str] = None):
    """(view, [ {frame, mask}, … ]) from the `frame_NNNN__<view>_mask.png` files, sorted
    by NNNN. Only the masks are read: the keyframe dir supplies the camera and the
    human masks, never the render images (the H3 video is the input)."""
    kd = Path(keyframe_dir)
    masks = {}
    for p in sorted(kd.iterdir()):
        m = FRAME_RE.match(p.name)
        if m and m.group(3):
            masks.setdefault(m.group(2), {})[int(m.group(1))] = p
    if not masks:
        raise SystemExit(f'no frame_NNNN__<view>_mask.png in {kd}')
    if view is None:
        if len(masks) != 1:
            raise SystemExit(f'masks for several views {sorted(masks)} in {kd}; pass --view')
        view = next(iter(masks))
    if view not in masks:
        raise SystemExit(f'no masks for view {view!r} in {kd} (have {sorted(masks)})')
    return view, [dict(frame=n, mask=str(masks[view][n].resolve())) for n in sorted(masks[view])]


def map_keyframes_to_video(frames, n_video: int, mode: str = 'flf',
                           draft_frames: Optional[int] = None, explicit=None):
    """Video frame index per keyframe (see module docstring)."""
    frames = list(frames)
    K = len(frames)
    if explicit is not None:
        if len(explicit) != K:
            raise SystemExit(f'--eval_frames has {len(explicit)} entries for {K} keyframes')
        idx = [int(i) if int(i) >= 0 else n_video + int(i) for i in explicit]
    elif mode == 'flf':
        idx = [0] * K if K == 1 else [int(round(i * (n_video - 1) / (K - 1))) for i in range(K)]
    elif mode == 'native':
        first = 1 if min(frames) >= 1 else 0
        N = int(draft_frames or max(frames))
        span = max(N - first, 1)
        idx = [int(round((n - first) * (n_video - 1) / span)) for n in frames]
    else:
        raise SystemExit(f'unknown frame_map {mode!r}')
    return [min(max(i, 0), n_video - 1) for i in idx]


# ── scene mesh discovery ────────────────────────────────────────────────────
def _mesh_from_scene_info(si: Path):
    d = json.loads(si.read_text())
    m = d.get('paths', {}).get('mesh')
    path = m.get('path') if isinstance(m, dict) else m
    return (str(path) if path else None), str(si)


def find_scene_mesh(keyframe_dir):
    """(mesh_path, source) by walking up from the keyframe dir: a scene_info.json,
    or a run_config.json whose `example` names examples/<example>/scene_info.json."""
    kd = Path(keyframe_dir).resolve()
    for p in [kd] + list(kd.parents):
        si = p / 'scene_info.json'
        if si.is_file():
            return _mesh_from_scene_info(si)
        rc = p / 'run_config.json'
        if rc.is_file():
            ex = json.loads(rc.read_text()).get('example')
            if ex and (Path(hsi_paths.EXAMPLES) / ex / 'scene_info.json').is_file():
                return _mesh_from_scene_info(Path(hsi_paths.EXAMPLES) / ex / 'scene_info.json')
    return None, None


# ── video ───────────────────────────────────────────────────────────────────
def video_info(video):
    """{w, h, fps, n_frames} via ffprobe, or None when ffprobe is unavailable
    (it is absent on the login node; every compute node has it)."""
    try:
        out = subprocess.check_output(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=width,height,r_frame_rate,nb_frames',
             '-of', 'json', str(video)], stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError):
        return None
    s = json.loads(out)['streams'][0]
    num, _, den = str(s['r_frame_rate']).partition('/')
    nb = str(s.get('nb_frames', ''))
    return dict(w=int(s['width']), h=int(s['height']), fps=float(num) / float(den or 1),
                n_frames=int(nb) if nb.isdigit() else None)


# ── top level ───────────────────────────────────────────────────────────────
def resolve_astra_inputs(keyframe_dir, camera_json=None, view=None) -> dict:
    kd = Path(keyframe_dir).resolve()
    if not kd.is_dir():
        raise SystemExit(f'keyframe dir not found: {kd}')
    cj = Path(camera_json) if camera_json else kd / 'camera.json'
    if not cj.is_file():
        raise SystemExit(f'no camera.json at {cj} (pass --camera_json)')
    cam = load_camera(cj)
    view, kfs = list_keyframes(kd, view)
    mesh, src = find_scene_mesh(kd)
    return dict(keyframe_dir=str(kd), camera=cam, view=view, keyframes=kfs,
                n_keyframes=len(kfs), n_masks=len(kfs),
                scene_mesh=mesh, scene_mesh_source=src)


def _print(inp: dict):
    cam = inp['camera']
    print(f"[camera] source      : {cam['source']}")
    print(f"[camera] intrinsics  : fl_x={cam['fl_x']:.3f} fl_y={cam['fl_y']:.3f} "
          f"cx={cam['cx']:.1f} cy={cam['cy']:.1f}  {cam['w']}x{cam['h']}")
    print(f"[camera] HFOV/VFOV   : {cam['hfov_deg']:.1f} / {cam['vfov_deg']:.1f} deg")
    print(f"[camera] f_mm        : {cam['f_mm']:.4f} mm  ->  --f_mm {cam['f_mm']:.6f}")
    c = cam['camera_centre_world']
    print(f"[camera] centre (world): ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) m  "
          f"[OpenCV cam -> scene-mesh world]")
    for n in cam['notes']:
        print(f'[camera] NOTE        : {n}')
    print(f"[masks] view={inp['view']}  {inp['n_masks']} human masks in {inp['keyframe_dir']}")
    for k in inp['keyframes']:
        print(f"   {Path(k['mask']).name}")
    print(f"[scene] mesh: {inp['scene_mesh'] or 'NOT FOUND (pass --scene_mesh)'}"
          + (f"  (from {inp['scene_mesh_source']})" if inp['scene_mesh_source'] else ''))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keyframe_dir', required=True)
    p.add_argument('--camera_json', default=None, help='Default <keyframe_dir>/camera.json')
    p.add_argument('--view', default=None, help='Render view tag (frame_NNNN__<view>.png).')
    p.add_argument('--video', default=None, help='Optional: also probe this video.')
    p.add_argument('--json', default=None, help='Write the resolved inputs here.')
    a = p.parse_args()
    inp = resolve_astra_inputs(a.keyframe_dir, a.camera_json, a.view)
    _print(inp)
    if a.video:
        vi = video_info(a.video)
        inp['video'] = dict(path=str(Path(a.video).resolve()), **(vi or {}))
        if vi is None:
            print('[video] ffprobe unavailable here (login node?) — probe on a compute node')
        else:
            cam = inp['camera']
            ar_v, ar_c = vi['w'] / vi['h'], cam['w'] / cam['h']
            print(f"[video] {vi['w']}x{vi['h']} @ {vi['fps']:.3f} fps, {vi['n_frames']} frames; "
                  f"aspect {ar_v:.4f} vs camera {ar_c:.4f} "
                  f"({'OK' if abs(ar_v / ar_c - 1) < 5e-3 else 'MISMATCH'})")
    if a.json:
        Path(a.json).write_text(json.dumps(inp, indent=2))
        print(f'[camera] wrote {a.json}')
