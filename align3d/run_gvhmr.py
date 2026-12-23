"""Run GVHMR on a video and write results to a target directory.

Outputs in <out_dir>:
  0_input_video.mp4              # re-encoded input (fps=30)
  hmr4d_results.pt               # SMPL params (incam + global) + intrinsics
  1_incam.mp4                    # mesh overlaid on input video
  2_global.mp4                   # mesh in world frame on a ground plane
  <stem>_3_incam_global_horiz.mp4  # side-by-side merge
  preprocess/...                 # bbx, vitpose, vit features, slam (cached)

Example:
  python align3d/run_gvhmr.py \
      --video input/<...>.mp4 \
      --out_dir align3d/outputs/<run>
"""
import hsi_paths
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Capture the user's cwd before we chdir into GVHMR, so relative --video / --out_dir
# args still resolve against where the command was invoked.
ORIG_CWD = Path(os.getcwd()).resolve()


# ────────────────────────────────────────────────────────────────────────────
# scannetpp DSLR intrinsics → f_mm helper
# ────────────────────────────────────────────────────────────────────────────
SCANNETPP_BASE = hsi_paths.SCANNETPP
# scannetpp v2 captures with a full-frame DSLR (~35.6 mm wide sensor). Override
# via --sensor_w_mm if your data uses a different rig (APS-C ≈ 23.5, m4/3 ≈ 17.3).
SCANNETPP_DSLR_SENSOR_W_MM = 35.6


def estimate_f_mm_from_scannetpp(
    scene_image: Path,
    sensor_w_mm: float = SCANNETPP_DSLR_SENSOR_W_MM,
) -> float:
    """Compute the focal-length-in-mm prior for GVHMR from the scannetpp DSLR
    intrinsics that captured `scene_image`.

    Reads `<scene>/dslr/nerfstudio/transforms_undistorted.json` (the same
    intrinsics file `agent_refine._load_dslr_intrinsics` uses) and converts
    the pixel focal length to millimetres:

        f_mm = fl_x_px * sensor_w_mm / image_w_px

    The result is the focal length of the POST-UNDISTORT pinhole camera, i.e.
    the effective focal matching the captured field of view. For scene
    `02c2ddee2a` (fl_x = 463.85 px, w = 1752, full-frame) this is ≈ 9 mm
    (the original 16 mm fisheye lens shows a wider FOV after undistortion,
    so the effective focal is shorter). Returned unrounded — rounding a ~9.5 mm
    focal to 10 is a ~5% error that propagates straight into the reconstructed
    body depth/scale.

    Two path conventions are accepted:
      1. agent_refine style: `<anywhere>/<scene_id>/<image>.JPG`, where
         `scene_image.parent.name` IS the scannetpp scene id.
      2. raw scannetpp: `<SCANNETPP_BASE>/<scene_id>/dslr/resized_images/
         <image>.JPG` — we walk up from the image to find the scene root.
    """
    scene_image = scene_image.resolve()
    # Try convention #1 first (parent dir = scene id).
    candidate = (
        Path(SCANNETPP_BASE) / scene_image.parent.name
        / 'dslr' / 'nerfstudio' / 'transforms_undistorted.json'
    )
    if not candidate.is_file():
        # Fall back to convention #2: walk up to find a 'dslr' directory.
        p = scene_image.parent
        while p != p.parent and p.name != 'dslr':
            p = p.parent
        if p.name == 'dslr':
            candidate = p / 'nerfstudio' / 'transforms_undistorted.json'
    tf_path = candidate
    if not tf_path.is_file():
        raise FileNotFoundError(
            f'scannetpp intrinsics not found for scene_image={scene_image}. '
            f'Tried {Path(SCANNETPP_BASE) / scene_image.parent.name}/dslr/'
            f'nerfstudio/transforms_undistorted.json (agent_refine-style) '
            f'and walking up for a dslr/ ancestor. Pass --f_mm directly to '
            f'bypass.'
        )
    meta = json.loads(tf_path.read_text())
    fl_x_px = float(meta['fl_x'])
    w_px = float(meta['w'])
    return fl_x_px * sensor_w_mm / w_px

# Make GVHMR importable and run *as if from* its repo root (some assets are loaded with relative paths).
GVHMR_ROOT = Path(hsi_paths.GVHMR)
sys.path.insert(0, str(GVHMR_ROOT))
os.chdir(GVHMR_ROOT)

import torch
import hydra
from hydra import initialize_config_module, compose

from hmr4d.utils.pylogger import Log
from hmr4d.configs import register_store_gvhmr
from hmr4d.utils.video_io_utils import get_video_lwh, get_video_reader, get_writer
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.net_utils import detach_to_cpu
from tqdm import tqdm

# Reuse the demo's already-tested stages.
sys.path.insert(0, str(GVHMR_ROOT / 'tools' / 'demo'))
from demo import run_preprocess, load_data_dict, render_incam, render_global, CRF


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True, type=Path, help='Input video path')
    p.add_argument('--out_dir', required=True, type=Path, help='Target output directory')
    p.add_argument('-s', '--static_cam', action='store_true', help='Skip SLAM (assume camera is static)')
    p.add_argument('--use_dpvo', action='store_true', help='Use DPVO instead of SimpleVO')
    p.add_argument('--f_mm', type=float, default=None,
                   help='Camera focal length in mm (float, used verbatim — '
                        'GVHMR maps it to pixels in floating point, so do not '
                        'pre-round a ground-truth focal). If omitted but '
                        '--scene_image is provided, the value is auto-'
                        'computed from the scannetpp DSLR intrinsics. '
                        'Otherwise GVHMR estimates it.')
    p.add_argument('--scene_image', type=Path, default=None,
                   help='scannetpp DSLR scene image (e.g. '
                        '<SCANNETPP_BASE>/<scene>/.../DSC09038.JPG, or a '
                        'copy under your results dir whose .parent.name is '
                        'the scene id). When set, f_mm defaults to the '
                        'effective focal of that scene\'s post-undistort '
                        'pinhole camera unless --f_mm is also given.')
    p.add_argument('--sensor_w_mm', type=float, default=SCANNETPP_DSLR_SENSOR_W_MM,
                   help='Sensor width in mm for the px→mm focal conversion '
                        f'(default {SCANNETPP_DSLR_SENSOR_W_MM} = full-frame). '
                        'Override for APS-C (~23.5) / micro-4/3 (~17.3) rigs.')
    p.add_argument('--target_fps', type=int, default=30,
                   help="FPS GVHMR expects (training was at 30). The input video is "
                        "interpolated up/down to this rate unless --no_interpolate.")
    p.add_argument('--no_interpolate', action='store_true',
                   help="Skip ffmpeg motion-compensated interpolation when input fps != target_fps. "
                        "The input is just relabeled to target_fps without inserting frames, which "
                        "makes the motion play target_fps/input_fps times faster than intended.")
    p.add_argument('--verbose', action='store_true')
    return p.parse_args()


def _ffprobe_fps(video_path: Path) -> float:
    """Return the video's native FPS via ffprobe (handles fractional rates like 30000/1001)."""
    out = subprocess.check_output(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', str(video_path)],
        stderr=subprocess.STDOUT,
    ).decode().strip()
    num, _, den = out.partition('/')
    return float(num) / float(den or 1)


def _invalidate_stale_caches(cfg):
    """Delete the hmr4d + preprocess caches so re-encoding with a different frame
    count doesn't silently mix old per-frame artifacts with the new video."""
    paths = cfg.paths
    if Path(paths.hmr4d_results).exists():
        Log.info(f'[Cache] invalidating stale {paths.hmr4d_results}')
        Path(paths.hmr4d_results).unlink()
    preproc = Path(cfg.preprocess_dir)
    if preproc.exists() and any(preproc.iterdir()):
        Log.info(f'[Cache] invalidating stale preprocess dir {preproc}')
        shutil.rmtree(preproc)
        preproc.mkdir(parents=True, exist_ok=True)


def build_cfg(args):
    """Compose the GVHMR demo config with output_root/video_name set so that
    output_dir == args.out_dir."""
    out_dir = args.out_dir.resolve()
    output_root = str(out_dir.parent)
    video_name = out_dir.name

    # Auto-fill f_mm from scannetpp intrinsics if the user provided a scene
    # image but no explicit focal length. Explicit --f_mm wins; this only
    # fires for the unset case.
    if args.f_mm is None and args.scene_image is not None:
        args.f_mm = estimate_f_mm_from_scannetpp(
            args.scene_image, sensor_w_mm=args.sensor_w_mm,
        )
        Log.info(
            f'[f_mm] auto-computed from scannetpp intrinsics: '
            f'{args.f_mm:.4f} mm (scene_image={args.scene_image.name}, '
            f'sensor_w_mm={args.sensor_w_mm})'
        )

    with initialize_config_module(version_base='1.3', config_module='hmr4d.configs'):
        overrides = [
            f'video_name={video_name}',
            f'output_root={output_root}',
            f'static_cam={args.static_cam}',
            f'verbose={args.verbose}',
            f'use_dpvo={args.use_dpvo}',
        ]
        if args.f_mm is not None:
            overrides.append(f'f_mm={args.f_mm}')
        register_store_gvhmr()
        cfg = compose(config_name='demo', overrides=overrides)
    return cfg


def prepare_input_video(src_video: Path, cfg, target_fps: int, interpolate: bool):
    """Materialise <out_dir>/0_input_video.mp4 at `target_fps`.

    If the source's native fps differs from `target_fps` and `interpolate` is
    True, use ffmpeg's motion-compensated `minterpolate` to synthesise frames so
    real-time duration is preserved (e.g. a 16 fps Wan2.1 clip becomes a 30 fps
    clip of the same wall-clock length). Otherwise just re-encode with the
    target_fps label (frame count unchanged → motion plays faster/slower).

    If the resulting frame count differs from a previously cached version, the
    stale hmr4d_results.pt and preprocess cache are deleted so they're rebuilt
    against the new frames.
    """
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)
    dst = Path(cfg.video_path)

    src_nframes = get_video_lwh(src_video)[0]
    src_fps = _ffprobe_fps(src_video)
    fps_mismatch = abs(src_fps - target_fps) > 0.5
    needs_interp = interpolate and fps_mismatch
    expected_nframes = (round(src_nframes * target_fps / src_fps)
                        if needs_interp else src_nframes)

    if dst.exists():
        dst_nframes = get_video_lwh(dst)[0]
        if dst_nframes == expected_nframes:
            mode = 'minterpolate' if needs_interp else ('copy' if not fps_mismatch else 'relabel')
            Log.info(f'[Input Video] up-to-date at {dst} '
                     f'({dst_nframes} frames, {mode}, target {target_fps} fps)')
            return
        Log.info(f'[Input Video] cached {dst} has {dst_nframes} frames, '
                 f'expected {expected_nframes} — re-encoding')
        _invalidate_stale_caches(cfg)

    if needs_interp:
        Log.info(f'[Input Video] minterpolate {src_video} '
                 f'({src_nframes} frames @ {src_fps:.2f} fps) -> '
                 f'{dst} (~{expected_nframes} frames @ {target_fps} fps)')
        ffmpeg = shutil.which('ffmpeg') or '/usr/bin/ffmpeg'
        cmd = [
            ffmpeg, '-y', '-i', str(src_video),
            '-vf', f'minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1',
            '-c:v', 'libx264', '-crf', str(CRF), '-pix_fmt', 'yuv420p',
            '-an', str(dst),
        ]
        subprocess.run(cmd, check=True)
        Log.info(f'[Input Video] interpolation done')
    else:
        if fps_mismatch:
            Log.warning(f'[Input Video] {src_video} is {src_fps:.2f} fps but target is '
                        f'{target_fps} fps and --no_interpolate is set; '
                        f'motion will play {target_fps / src_fps:.2f}x faster than intended')
        Log.info(f'[Input Video] copy {src_video} -> {dst} (label as {target_fps} fps)')
        reader = get_video_reader(src_video)
        writer = get_writer(dst, fps=target_fps, crf=CRF)
        for img in tqdm(reader, total=src_nframes, desc='Copy'):
            writer.write_frame(img)
        writer.close()
        reader.close()


def main():
    args = parse_args()
    # Resolve relative paths against the user's original cwd (we've since chdir'd into GVHMR).
    if not args.video.is_absolute():
        args.video = (ORIG_CWD / args.video).resolve()
    if not args.out_dir.is_absolute():
        args.out_dir = (ORIG_CWD / args.out_dir).resolve()
    assert args.video.exists(), f'Video not found: {args.video}'
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_cfg(args)
    Log.info(f'[Output Dir]: {cfg.output_dir}')
    Log.info(f'[GPU]: {torch.cuda.get_device_name()}')

    prepare_input_video(args.video, cfg,
                        target_fps=args.target_fps,
                        interpolate=not args.no_interpolate)

    # Preprocess (bbx / vitpose / vit features / slam) — cached on disk.
    run_preprocess(cfg)
    data = load_data_dict(cfg)

    # HMR4D inference (skip if cached).
    paths = cfg.paths
    if not Path(paths.hmr4d_results).exists():
        Log.info('[HMR4D] Predicting')
        model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        tic = Log.sync_time()
        pred = model.predict(data, static_cam=cfg.static_cam)
        pred = detach_to_cpu(pred)
        Log.info(f'[HMR4D] Elapsed: {Log.sync_time() - tic:.2f}s for {data["length"] / 30:.1f}s of video')
        torch.save(pred, paths.hmr4d_results)
    else:
        Log.info(f'[HMR4D] using cached {paths.hmr4d_results}')
    # Renders.
    render_incam(cfg)
    render_global(cfg)
    # if not Path(paths.incam_global_horiz_video).exists:
    #  Log.info('[Merge Videos]')
    #  merge_videos_horizontal([paths.incam_video, paths.global_video], paths.incam_global_horiz_video)

    Log.info(f'[done] {cfg.output_dir}')


if __name__ == '__main__':
    main()