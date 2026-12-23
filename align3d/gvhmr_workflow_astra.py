#!/usr/bin/env python3
"""GVHMR workflow for H3-generated videos of astra scenes. The TRUE input is the
video; the astra keyframe dir supplies only the fixed render camera (camera.json)
and the human masks (frame_NNNN__<view>_mask.png). Render images and astra bodies
are never read.

Self-correcting loop with the scannetpp lookups
replaced by what the astra render dir already knows exactly:

  Step 1  camera          <keyframe_dir>/camera.json -> intrinsics, f_mm, T_cam2world
                          (gvhmr_astra_camera.py). Refuses a video whose aspect
                          ratio differs from the camera's.
  Step 2  GVHMR           run_gvhmr.py with that f_mm, static camera by default.
  Step 3  silhouette gate every frame_NNNN__<view>_mask.png vs the GVHMR body at its
                          best-matching video frame (gvhmr_astra_gate.py); PASS needs
                          --gate all|majority|any (default all).
  Step 4  diagnose+mask   on FAIL, gvhmr_step4_mask.py on the WORST keyframe: a
                          background distractor is blacked out of the video and
                          Steps 2-3 rerun (up to --max_attempts); anything else stops.
  Step 5  scene placement gvhmr_step5_scene.py --camera_json: the render camera's
                          pose maps the bodies into the scan (mesh frame), no snap.
  Step 6  render          gvhmr_step6_render.py (agent env): render-camera view +
                          orbit +-60 at the keyframes' video frames, canvas = camera.
  Step 7  sheet           one row per mask: video frame | GVHMR in-cam | gate
                          overlay | Step-6 views  -> <out_dir>/astra_sheet.png

Keyframe dir: only camera.json and frame_NNNN__<view>_mask.png are read.

Keyframe -> video frame: --frame_map search (default; every GVHMR frame is scored
against every mask and the best strictly-increasing assignment is taken — Ref2VA
videos use the keyframes as stage guides, not timed frames), flf (keyframe i of K
at round(i(F-1)/(K-1))), native (NNNN is a frame of the rendered draft), or
--eval_frames explicit.

Example (gvhmr env, on a compute node via scripts/exec.sh):
    GV=$HSI_PY_GVHMR
    scripts/exec.sh bash -c "source set_cuda.sh; $GV align3d/gvhmr_workflow_astra.py \\
        --keyframe_dir experiments/<run>/hypotheses/hypothesis_0000/standard_smplx_comparison/renders/initial \\
        --video <clip>.mp4"
Scene mesh: auto from the run's run_config.json -> examples/<example>/scene_info.json,
else --scene_mesh. Output: --out_dir (default <video_parent>/gvhmr); the passing
attempt is printed as `[done] PASS … Final GVHMR result: <dir>`.
"""
import hsi_paths
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gvhmr_astra_camera import resolve_astra_inputs, video_info, _print  # noqa: E402

PYTHON = sys.executable                      # the gvhmr env
AGENT_PYTHON = hsi_paths.python('agent')  # pyrender for Step 6


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keyframe_dir', required=True, type=Path,
                   help='dir with camera.json + frame_NNNN__<view>_mask.png (nothing else is read)')
    p.add_argument('--video', required=True, type=Path, help='The H3-generated video (true input).')
    p.add_argument('--out_dir', default=None, type=Path, help='Default <video_parent>/gvhmr')
    p.add_argument('--camera_json', default=None, help='Default <keyframe_dir>/camera.json')
    p.add_argument('--view', default=None, help='Render view tag; default: the only one with masks.')
    p.add_argument('--scene_mesh', default=None,
                   help='Scan mesh (default: discovered via run_config.json/scene_info.json).')
    p.add_argument('--f_mm', type=float, default=None,
                   help='Override the camera focal (35mm diagonal equivalent, float, verbatim).')
    p.add_argument('--allow_aspect_mismatch', action='store_true',
                   help='Run even if the video aspect ratio differs from the camera (unsafe).')
    # GVHMR passthrough
    p.add_argument('--dynamic_cam', action='store_true', help='Enable SLAM (default: static -s).')
    p.add_argument('--use_dpvo', action='store_true')
    p.add_argument('--no_interpolate', action='store_true')
    p.add_argument('--dry_run', action='store_true', help='Resolve inputs, print, stop before GVHMR.')
    # Step 3 / 4
    p.add_argument('--frame_map', default='search', choices=['search', 'flf', 'native'],
                   help='search (default): best-matching video frame per keyframe, in order '
                        '(Ref2VA videos: keyframes guide stages, not timing).')
    p.add_argument('--min_gap', type=int, default=1)
    p.add_argument('--draft_frames', type=int, default=None)
    p.add_argument('--eval_frames', type=int, nargs='+', default=None,
                   help='Explicit video frame per keyframe (overrides --frame_map).')
    p.add_argument('--eval_threshold', type=float, default=80.0)
    p.add_argument('--eval_metric', default='ios', choices=['iou', 'ios', 'recall_g', 'recall_s'])
    p.add_argument('--gate', default='all', choices=['all', 'majority', 'any'])
    p.add_argument('--max_attempts', type=int, default=2)
    # place_always: any IoS, but only a body on the video person (body_in_place); else GVHMR_WRONG_PERSON, nothing placed
    p.add_argument('--on_fail', default='place', choices=['place', 'place_always', 'stop'],
                   help="When the gate still fails after the last attempt: 'place' (default) "
                        "still runs Steps 5/6/7 on that attempt IF the GVHMR body sits on the "
                        "astra body (pose/scale misfit, not a distractor) and exits 3 at the "
                        "end; 'stop' exits 3 immediately like without placing.")
    # Step 5
    p.add_argument('--snap_floor', choices=['off', 'global', 'per_frame'], default='off',
                   help="Default off: placement by the render camera alone, so the floor gap "
                        "and the astra comparison measure the real recovery error.")
    p.add_argument('--no_scene_placement', action='store_true', help='Stop after the gate.')
    # Step 6 / 7
    p.add_argument('--render_angles', type=float, nargs='+', default=[-60, 0, 60])
    p.add_argument('--render_size', default=None, help='WxH for Step 6 (default: camera resolution).')
    p.add_argument('--render_python', default=AGENT_PYTHON)
    p.add_argument('--no_render', action='store_true')
    p.add_argument('--render_video', action='store_true',
                   help='Also render the full-sequence orbit videos in Step 6 (slow on a dense '
                        'scan: a ~5M-vertex static.ply took >13 min without finishing). '
                        'Default: keyframe stills + sheet only.')
    p.add_argument('--no_sheet', action='store_true')
    a = p.parse_args()

    assert a.video.exists(), f'video not found: {a.video}'
    video0 = a.video.resolve()
    out_dir = (a.out_dir or video0.parent / 'gvhmr').resolve()

    # ── Step 1: camera + keyframes from the astra dir ─────────────────────────
    print('=' * 70)
    print('[step 1] reading the astra render camera and keyframes')
    inp = resolve_astra_inputs(a.keyframe_dir, a.camera_json, a.view)
    cam = inp['camera']
    _print(inp)
    if inp['n_masks'] == 0:
        raise SystemExit('[step 1] no *_mask.png in the keyframe dir — the gate needs them.')
    scene_mesh = a.scene_mesh or inp['scene_mesh']
    if scene_mesh and not Path(scene_mesh).is_file():
        raise SystemExit(f'[step 1] scene mesh not found: {scene_mesh}')
    if not scene_mesh and not a.no_scene_placement:
        raise SystemExit('[step 1] scene mesh unknown — pass --scene_mesh (or --no_scene_placement)')

    vi = video_info(video0)
    if vi is None:
        print('[step 1] WARNING ffprobe unavailable — cannot check the video aspect ratio here.')
    else:
        ar_v, ar_c = vi['w'] / vi['h'], cam['w'] / cam['h']
        rel = abs(ar_v / ar_c - 1)
        print(f"[step 1] video {vi['w']}x{vi['h']} @ {vi['fps']:.3f} fps, {vi['n_frames']} frames; "
              f"aspect {ar_v:.4f} vs camera {ar_c:.4f} -> "
              f"{'OK (f_mm is aspect-invariant)' if rel < 5e-3 else f'MISMATCH {100 * rel:.1f} %'}")
        if rel >= 5e-3 and not a.allow_aspect_mismatch:
            raise SystemExit('[step 1] the camera does not describe this video (aspect mismatch). '
                             'Generate the video at the camera aspect or pass --allow_aspect_mismatch.')
    f_mm = a.f_mm if a.f_mm is not None else cam['f_mm']
    f_mm_source = '--f_mm (given)' if a.f_mm is not None else cam['origin']
    print(f'[step 1] f_mm = {f_mm:.4f} mm ({f_mm_source}; exact, not rounded)')
    render_size = a.render_size or f"{cam['w']}x{cam['h']}"

    def write_camera_record(video: Path, odir: Path):
        """gvhmr_camera.json per attempt: the Step-6 renderer reads `camera`
        (fl_x, fl_y, cx, cy, w, h); everything else is provenance."""
        odir.mkdir(parents=True, exist_ok=True)
        rec = dict(video=str(video), out_dir=str(odir), f_mm_used=f_mm, f_mm_source=f_mm_source,
                   static_cam=not a.dynamic_cam, camera=cam, keyframe_dir=inp['keyframe_dir'],
                   view=inp['view'], keyframes=inp['keyframes'], scene_mesh=scene_mesh,
                   scene_mesh_source=inp['scene_mesh_source'], video_info=vi,
                   frame_map=('explicit' if a.eval_frames else a.frame_map),
                   eval_frames=a.eval_frames, workflow='gvhmr_workflow_astra.py')
        (odir / 'gvhmr_camera.json').write_text(json.dumps(rec, indent=2))
        print(f"[camera] wrote {odir / 'gvhmr_camera.json'}  (f_mm={f_mm:.4f})")

    write_camera_record(video0, out_dir)
    if a.dry_run:
        print('[dry_run] inputs resolved; would run GVHMR -> gate -> (mask retry) -> '
              'placement -> render.')
        return

    # ── step runners ──────────────────────────────────────────────────────────
    def run_step2(video: Path, odir: Path):
        write_camera_record(video, odir)
        cmd = [PYTHON, str(HERE / 'run_gvhmr.py'), '--video', str(video), '--out_dir', str(odir),
               '--f_mm', f'{f_mm:.6f}']
        if not a.dynamic_cam:
            cmd.append('-s')
        if a.use_dpvo:
            cmd.append('--use_dpvo')
        if a.no_interpolate:
            cmd.append('--no_interpolate')
        print('[step 2] ' + ' '.join(cmd))
        subprocess.run(cmd, check=True)
        print(f'[step 2 done] outputs in {odir}')

    def run_step3(odir: Path) -> int:
        cmd = [PYTHON, str(HERE / 'gvhmr_astra_gate.py'), '--gvhmr_dir', str(odir),
               '--keyframe_dir', inp['keyframe_dir'], '--view', inp['view'],
               '--frame_map', a.frame_map, '--min_gap', str(a.min_gap),
               '--threshold', str(a.eval_threshold),
               '--metric', a.eval_metric, '--gate', a.gate]
        if a.draft_frames:
            cmd += ['--draft_frames', str(a.draft_frames)]
        if a.eval_frames:
            cmd += ['--eval_frames', *map(str, a.eval_frames)]
        print('[step 3] ' + ' '.join(cmd))
        return subprocess.run(cmd).returncode  # 0 pass, 3 fail

    def run_step4(odir: Path, video: Path, masked_out: Path) -> int:
        gate = json.loads((odir / 'step3_gate.json').read_text())
        worst = gate['worst']
        print(f"[step 4] worst keyframe {worst['frame']:04d} (video f{worst['video_frame']}, "
              f"{gate['metric']}={worst['value']:.1f}%) drives the distractor analysis")
        cmd = [PYTHON, str(HERE / 'gvhmr_step4_mask.py'), '--gvhmr_dir', str(odir),
               '--video', str(video), '--ref_mask', worst['mask'],
               '--frame', str(worst['video_frame']), '--out_video', str(masked_out),
               '--debug_png', str(odir / 'step4_maskbox.png'),
               '--json', str(odir / 'step4_analysis.json')]
        print('[step 4] ' + ' '.join(cmd))
        return subprocess.run(cmd).returncode  # 0 masked+retry, 4 stop

    def run_step5(odir: Path):
        if a.no_scene_placement:
            return
        cmd = [PYTHON, str(HERE / 'gvhmr_step5_scene.py'), '--gvhmr_dir', str(odir),
               '--camera_json', cam['source'], '--scene_mesh', scene_mesh,
               '--snap_floor', a.snap_floor]
        print('[step 5] ' + ' '.join(cmd))
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f'[step 5] FAILED (exit {rc}) — the GVHMR result is still valid; rerun standalone.')
        return rc

    def run_step6(odir: Path):
        if a.no_render or a.no_scene_placement:
            return
        if not Path(a.render_python).exists():
            print(f'[step 6] skipped — no pyrender interpreter at {a.render_python}.')
            return
        gate = json.loads((odir / 'step3_gate.json').read_text())
        frames = [r['video_frame'] for r in gate['keyframes']]
        cmd = [a.render_python, str(HERE / 'gvhmr_step6_render.py'), '--gvhmr_dir', str(odir),
               '--frames', *map(str, frames), '--render_size', render_size,
               '--angles', *[str(x) for x in a.render_angles]]
        if not a.render_video:
            cmd.append('--no_video')
        print('[step 6] ' + ' '.join(cmd))
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f'[step 6] FAILED (exit {rc}) — placement in {odir}/scene is still valid.')

    def run_step7(odir: Path):
        if a.no_sheet:
            return
        try:
            make_sheet(odir, inp, a.render_angles)
        except Exception as e:  # the sheet is a convenience; never fail the run on it
            print(f'[step 7] sheet skipped: {e!r}')

    # ── Steps 2→3→4 retry loop, then 5/6/7 ─────────────────────────────────
    video, odir = video0, out_dir
    for attempt in range(a.max_attempts):
        print('=' * 70)
        print(f'[attempt {attempt + 1}/{a.max_attempts}] video={video.name}  out_dir={odir.name}')
        run_step2(video, odir)
        rc = run_step3(odir)
        if rc == 0:
            print(f'[done] PASS on attempt {attempt + 1}. Final GVHMR result: {odir}')
            run_step5(odir)
            run_step6(odir)
            run_step7(odir)
            return
        if rc != 3:
            raise SystemExit(f'step 3 gate errored (exit {rc})')
        print('[step 3] FAIL — invoking Step 4 (failure analysis / masking).')
        if attempt == a.max_attempts - 1:
            print(f'[stop] gate still failing after {a.max_attempts} attempts. '
                  f'Overlays: {odir / "step3_overlays"}')
            if a.on_fail == 'place' and body_in_place(odir):
                print('[on_fail=place] the GVHMR body overlaps the mask at every keyframe '
                      '(pose/scale misfit, not a distractor) -> placing and rendering '
                      'this attempt anyway; the run still exits 3.')
                run_step5(odir)
                run_step6(odir)
            elif a.on_fail == 'place_always':
                # Ref2VA: IoS is not an acceptance criterion -> place the attempt with the higher median keyframe IoS, whatever the gate
                # says.
                def med(d):
                    try: return float(np.median([k.get('ios', 0) for k in json.loads((d / 'step3_gate.json').read_text())['keyframes']]))
                    except Exception: return -1.
                # only attempts whose body sits on the video person (body_in_place) are placed; none -> GVHMR_WRONG_PERSON, nothing placed,
                # so run_gvhmr.sh reports GVHMR_FAILED and the director regenerates the video (new seed + next view, VIDEO_CAMERA_RETRY
                # budget).
                tried = [out_dir] + [out_dir.with_name(out_dir.name + f'_masked{i + 1}') for i in range(attempt)]
                ok = [d for d in tried if d.exists() and body_in_place(d)]
                if ok:
                    best = max(ok, key=med)
                    print(f'[on_fail=place_always] placing {best.name} (median IoS {med(best):.1f}); the run still exits 3.')
                    odir = best
                    run_step5(odir)
                    run_step6(odir)
                else:
                    print('[stop] GVHMR_WRONG_PERSON: no attempt tracks the video person (distractor not removed by masking); '
                          'nothing placed -> the video counts as failed.')
            run_step7(odir)
            sys.exit(3)
        # next to the outputs, never beside the (shared) input video
        masked_out = out_dir.parent / f'{video0.stem}_step4masked{attempt + 1}.mp4'
        rc4 = run_step4(odir, video, masked_out)
        if rc4 == 4:
            print('[stop] Step 4: not a maskable distractor (body overlaps the astra mask but '
                  'misfits) — manual remedy needed.')
            # Same --on_fail=place contract as the last-attempt branch: a pose/scale misfit is measured in the scene, not discarded. Ref2VA
            # re-times and re-poses, so a keyframe or two below the IoS gate is common. place_always too only when the body is on the video
            # person (see the last-attempt branch)
            if a.on_fail in ('place', 'place_always') and body_in_place(odir):
                print('[on_fail=place] body overlaps the mask at every keyframe -> placing and '
                      'rendering this attempt anyway; the run still exits 4.')
                run_step5(odir)
                run_step6(odir)
            run_step7(odir)
            sys.exit(4)
        if rc4 != 0:
            raise SystemExit(f'step 4 errored (exit {rc4})')
        video = masked_out
        odir = odir.with_name(odir.name + f'_masked{attempt + 1}')


def body_in_place(odir: Path, far_frac: float = 0.10) -> bool:
    """True when, at every gated keyframe, the GVHMR silhouette centroid lies within
    `far_frac` of the image diagonal of the astra mask centroid — the same
    'not a distractor' criterion gvhmr_step4_mask.py uses (bodies overlap; the
    failure is pose/scale, which masking cannot fix but placement can measure)."""
    gate = json.loads((odir / 'step3_gate.json').read_text())
    cam = json.loads((odir / 'gvhmr_camera.json').read_text())['camera']
    diag = float(np.hypot(cam['w'], cam['h']))
    for r in gate['keyframes']:
        cg, cs = r.get('centroid_gvhmr'), r.get('centroid_ref')
        if cg is None or cs is None:
            return False
        # centroids are on the GVHMR canvas; rescale the diagonal to it
        if np.hypot(cg[0] - cs[0], cg[1] - cs[1]) > far_frac * diag:
            return False
    return True


# ── Step 7: comparison sheet ─────────────────────────────────────────────────
def make_sheet(odir: Path, inp: dict, angles, tile_h: int = 300):
    """Per mask: video frame | GVHMR 1_incam frame | gate overlay | Step-6 views."""
    import cv2
    gate_path = odir / 'step3_gate.json'
    if not gate_path.is_file():
        print('[step 7] no step3_gate.json — no sheet'); return
    gate = json.loads(gate_path.read_text())
    kf6 = {}
    kj = odir / 'render' / 'keyframes.json'
    if kj.is_file():
        for e in json.loads(kj.read_text())['keyframes']:
            kf6[e['frame']] = [odir / 'render' / 'keyframes' / f for f in e['images']]
    cap = cv2.VideoCapture(str(odir / '1_incam.mp4'))
    cap_in = cv2.VideoCapture(str(odir / '0_input_video.mp4'))

    def grab(c, idx):
        if not c.isOpened():
            return None
        c.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = c.read()
        return fr if ok else None

    def tile(img, label):
        if img is None:
            img = np.full((tile_h, int(tile_h * 4 / 3), 3), 40, np.uint8)
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(round(w * tile_h / h)), tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(img, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        return img

    rows = []
    for r in gate['keyframes']:
        tiles = [tile(grab(cap_in, r['video_frame']), f"video f{r['video_frame']} (mask {r['frame']:04d})")]
        tiles.append(tile(grab(cap, r['video_frame']), f"GVHMR in-cam f{r['video_frame']}"))
        tiles.append(tile(cv2.imread(r.get('overlay', '')) if r.get('overlay') else None,
                          f"gate {r['metric']}={r['value']:.0f}% {'PASS' if r['passed'] else 'FAIL'}"))
        for f in kf6.get(r['video_frame'], []):
            tag = f.stem.rsplit('_', 1)[-1]
            tiles.append(tile(cv2.imread(str(f)), f'placed: {tag}'))
        rows.append(tiles)
    cap.release()
    cap_in.release()
    ncol = max(len(t) for t in rows)
    blank = np.full((tile_h, int(tile_h * 4 / 3), 3), 40, np.uint8)
    canvas = []
    for tiles in rows:
        tiles = tiles + [blank] * (ncol - len(tiles))
        widths = [t.shape[1] for t in tiles]
        canvas.append(np.hstack([cv2.resize(t, (max(widths), tile_h)) if t.shape[1] != max(widths)
                                 else t for t in tiles]))
    sheet = np.vstack(canvas)
    out = odir / 'astra_sheet.png'
    cv2.imwrite(str(out), sheet)
    print(f'[step 7] sheet {out}  ({sheet.shape[1]}x{sheet.shape[0]}, {len(rows)} keyframes)')


if __name__ == '__main__':
    main()
