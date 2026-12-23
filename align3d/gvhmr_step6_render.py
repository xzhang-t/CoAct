#!/usr/bin/env python3
"""GVHMR workflow — Step 6: render the scene-placed result from the GT DSLR view
plus two orbit views (-60 / +60).

Consumes Step 5's `<gvhmr_dir>/scene/motion_decoded.npz` (verts_world + faces +
T_cam2world + scene_mesh_path) and the GT intrinsics Step 1 recorded in
`<gvhmr_dir>/gvhmr_camera.json`, and renders the body inside the scan.

Angle 0 IS the ground-truth DSLR camera — the same viewpoint the keyframes were
generated from, so that panel is directly comparable against the input image and
against GVHMR's own `1_incam.mp4`. The +-60 orbits rotate about world Z through
the body centroid, preserving distance and elevation (`_orbital_pose`),
which is what exposes the along-ray depth error the DSLR view cannot show: a body
that looks perfectly placed head-on can be a metre too far into the room, and
only a side view reveals it.

Output is one contact sheet, rows = sampled frames, columns = angles.

Run in the **`agent`** env (pyrender) — NOT the `gvhmr` env used by Steps 1-5:

    AG=$HSI_PY_AGENT
    $AG align3d/gvhmr_step6_render.py --gvhmr_dir <passing dir>
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import pyrender  # noqa: E402


def _orbital_pose(
    T_dslr_cam2world: np.ndarray,
    pivot_world: np.ndarray,
    angle_rad: float,
) -> np.ndarray:
    """Rotate the DSLR camera around the world-Z axis through `pivot_world`
    by `angle_rad`. Preserves the camera's distance, elevation, and intrinsic
    orientation — the result still looks at `pivot_world`. Used to render
    supplementary orbital views of the body for occluded-surface checking.
    """
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    T_neg = np.eye(4, dtype=np.float32)
    T_neg[:3, 3] = -pivot_world.astype(np.float32)
    T_pos = np.eye(4, dtype=np.float32)
    T_pos[:3, 3] = pivot_world.astype(np.float32)
    R = np.eye(4, dtype=np.float32)
    R[0, 0] = c
    R[0, 1] = -s
    R[1, 0] = s
    R[1, 1] = c
    return T_pos @ R @ T_neg @ T_dslr_cam2world.astype(np.float32)

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
BODY_RGBA = np.array([235, 110, 50, 255], np.uint8)


class SceneRenderer:
    """Build the pyrender scene ONCE and swap only the body + camera per view.

    `agent_refine._render_keyframe` rebuilds everything per call — including
    `Mesh.from_trimesh` on the whole multi-million-vertex scan and a fresh
    OffscreenRenderer. That is fine for one keyframe but quadratic-feeling here
    (frames x angles), so Step 6 keeps the static scene resident and re-adds only
    the ~6.9k-vertex body.
    """

    def __init__(self, scene_mesh, K, w, h):
        self.w, self.h = w, h
        self.scene = pyrender.Scene(bg_color=[0.97, 0.97, 0.97, 1.0],
                                    ambient_light=[0.55, 0.55, 0.55])
        self.scene.add(pyrender.Mesh.from_trimesh(scene_mesh, smooth=False))
        cam = pyrender.IntrinsicsCamera(fx=float(K[0, 0]), fy=float(K[1, 1]),
                                        cx=float(K[0, 2]), cy=float(K[1, 2]))
        self.cam_node = self.scene.add(cam, pose=np.eye(4, dtype=np.float32))
        centroid = np.asarray(scene_mesh.centroid)
        for d in [(1, 1, 2), (-1, -1, 2)]:
            Lp = np.eye(4, dtype=np.float32)
            Lp[:3, 3] = centroid + np.asarray(d, np.float32) * 5.0
            self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5),
                           pose=Lp)
        self.renderer = pyrender.OffscreenRenderer(w, h)

    def render(self, body_verts, body_faces, T_cam2world):
        body = trimesh.Trimesh(vertices=body_verts.astype(np.float32), faces=body_faces,
                               vertex_colors=np.tile(BODY_RGBA, (len(body_verts), 1)),
                               process=False)
        node = self.scene.add(pyrender.Mesh.from_trimesh(body, smooth=False))
        # T_cam2world is OpenCV-convention; pyrender wants OpenGL (Y up, -Z fwd).
        self.scene.set_pose(self.cam_node, T_cam2world.astype(np.float32) @ CV_TO_GL)
        try:
            color, _ = self.renderer.render(self.scene)
        finally:
            self.scene.remove_node(node)
        return np.asarray(color)[:, :, :3].copy()

    def close(self):
        self.renderer.delete()


def load_mesh(p):
    m = trimesh.load(str(p), process=False)
    if isinstance(m, trimesh.Scene):
        return trimesh.util.concatenate(tuple(m.geometry.values()))
    return m


def front_cut(scene_mesh, body_pts, T_cam2world, margin):
    """Scene with geometry in front of the body removed, for one camera pose.

    Orbiting the GT camera regularly puts a wall between it and the subject; the
    render is then a grey slab. Drops faces whose centroid depth falls between the
    camera and the body's near face (`agent_refine`-style, as render_grounded.py
    does for the grounding sheets). Returns the mesh unchanged if nothing qualifies.
    """
    R, t = T_cam2world[:3, :3], T_cam2world[:3, 3]
    near = float(np.percentile(((body_pts - t) @ R)[:, 2], 2.0))
    faces_c = np.asarray(scene_mesh.vertices)[np.asarray(scene_mesh.faces)].mean(1)
    depth = ((faces_c - t) @ R)[:, 2]
    drop = (depth > 0.05) & (depth < near - margin)
    if not drop.any():
        return scene_mesh
    return scene_mesh.submesh([np.where(~drop)[0]], append=True)


ANGLE_TAG = lambda ang: 'dslr' if abs(ang) < 1e-6 else f"{'m' if ang < 0 else 'p'}{abs(ang):.0f}"


def safe_name(s: str) -> str:
    """Action name -> filename-safe token."""
    keep = ''.join(c if (c.isalnum() or c in '-_') else '_' for c in s)
    return keep.strip('_')[:60]


def hstack_videos(paths, out, fps):
    """Merge the per-view mp4s side by side (same order as --angles)."""
    cmd = ['ffmpeg', '-y', '-v', 'error']
    for p in paths:
        cmd += ['-i', str(p)]
    cmd += ['-filter_complex', f'hstack=inputs={len(paths)}',
            '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', str(fps), str(out)]
    subprocess.run(cmd, check=True)


def plan_keyframes(plan_path, n_total):
    """Plan step -> video frame, the canonical mapping.

    The FLF video concatenates (K-1) clips between the K plan keyframes, so plan
    step i (1-based) sits at ``round((i-1) * (F-1) / (K-1))`` — the same formula
    `extract_gvhmr_keyframes.py` uses, so Step 6's panels line up with the frames
    the pose optimizer grounds. Interpolation to 30 fps is uniform in time, so
    the fractions are unchanged by it.

    Returns [(step_number, frame_index, action_name)] or None if unreadable.
    """
    try:
        actions = json.loads(Path(plan_path).read_text()).get('actions') or []
    except Exception:
        return None
    K = len(actions)
    if K < 2:
        return None
    out = []
    for i, act in enumerate(actions):
        f = round(i * (n_total - 1) / (K - 1))
        out.append((act.get('step', i + 1), int(f), str(act.get('action', ''))))
    return out


def even_keyframes(n_total, n_want):
    if n_want >= n_total:
        idx = range(n_total)
    else:
        idx = np.linspace(0, n_total - 1, n_want).round().astype(int)
    return [(i + 1, int(f), '') for i, f in enumerate(idx)]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gvhmr_dir', required=True, type=Path,
                   help='The passing GVHMR dir (must already hold scene/ from Step 5).')
    p.add_argument('--scene_npz', default=None, type=Path,
                   help='Default <gvhmr_dir>/scene/motion_decoded.npz.')
    p.add_argument('--camera_json', default=None, type=Path,
                   help='Default <gvhmr_dir>/gvhmr_camera.json (Step 1 GT intrinsics).')
    p.add_argument('--angles', type=float, nargs='+', default=[-60, 0, 60],
                   help='Orbit angles in degrees; 0 = the GT DSLR view.')
    p.add_argument('--plan', default=None, type=Path,
                   help='plan.json whose steps pick the keyframes. Default: the '
                        'plan.json beside <gvhmr_dir>. Falls back to --n_frames '
                        'evenly-spaced sampling when absent.')
    p.add_argument('--n_frames', type=int, default=4,
                   help='Fallback count when there is no plan (default 4).')
    p.add_argument('--frames', type=int, nargs='+', default=None,
                   help='Explicit frame indices (overrides the plan).')
    p.add_argument('--render_size', default='928x618')
    p.add_argument('--no_keyframe_images', action='store_true',
                   help='Skip the individual per-keyframe / per-view PNGs in '
                        'render/keyframes/ (the grid and video are unaffected).')
    p.add_argument('--no_video', action='store_true',
                   help='Only write the keyframe sheet. By default Step 6 writes BOTH '
                        'the sheet and one mp4 per view (plus a side-by-side merge) — '
                        'the full sequence is rendered in the same pass, so the video '
                        'costs only the extra frames (~0.34 s each).')
    p.add_argument('--fps', type=int, default=30,
                   help='Video fps (GVHMR runs at 30 after interpolation).')
    p.add_argument('--video_stride', type=int, default=1,
                   help='Render every Nth frame into the video (1 = all).')
    p.add_argument('--orbit_pivot', choices=['keyframe', 'sequence'], default='keyframe',
                   help="What the +-60 orbits rotate about, for the STILLS. "
                        "'keyframe' (default) pivots on that keyframe's own body, so "
                        'every still frames its own subject. \'sequence\' pivots on the '
                        'body centroid averaged over all keyframes — one camera per '
                        'angle, cheaper, but a step where the person stands away from '
                        'that average can put the camera inside them. The VIDEO always '
                        'uses the sequence pivot: a per-frame pivot would make the '
                        'camera chase the body.')
    p.add_argument('--stills_only', action='store_true',
                   help='Re-render only the keyframe stills + grid, leaving the videos.')
    p.add_argument('--no_front_cut', action='store_true',
                   help='Keep scene geometry between the camera and the body. The cut '
                        'is ON by default because an orbit regularly swings BEHIND a '
                        'wall, which then fills the frame (measured on the treadmill '
                        'scene: the -60 view was ~15%% grey slab without it). Disabling '
                        'is faster (57 s vs 2 min) and fine in fully open rooms.')
    p.add_argument('--front_margin', type=float, default=0.2,
                   help='Keep geometry within this many m of the body (--front_cut).')
    p.add_argument('--render_dir', default=None, type=Path,
                   help='Folder for ALL multi-view renders (default '
                        '<gvhmr_dir>/render). Kept separate from scene/, which '
                        'holds the geometry Step 5 wrote.')
    a = p.parse_args()

    scene_npz = a.scene_npz or a.gvhmr_dir / 'scene' / 'motion_decoded.npz'
    cam_json = a.camera_json or a.gvhmr_dir / 'gvhmr_camera.json'
    render_dir = a.render_dir or a.gvhmr_dir / 'render'
    assert scene_npz.is_file(), f'no Step-5 output at {scene_npz} (run Step 5 first)'
    assert cam_json.is_file(), f'no GT camera record at {cam_json}'

    W, H = (int(x) for x in a.render_size.lower().split('x'))
    cam = json.loads(cam_json.read_text())['camera']
    # Step 1's intrinsics are for the source frame; rescale to the render canvas.
    sx, sy = W / cam['w'], H / cam['h']
    K = np.array([[cam['fl_x'] * sx, 0, cam['cx'] * sx],
                  [0, cam['fl_y'] * sy, cam['cy'] * sy],
                  [0, 0, 1]], float)

    d = np.load(scene_npz, allow_pickle=True)
    verts = np.asarray(d['verts_world'], float)
    faces = np.asarray(d['faces'], np.int64)
    T = np.asarray(d['T_cam2world'], float)
    scene_mesh = load_mesh(str(d['scene_mesh_path']))

    render_dir.mkdir(parents=True, exist_ok=True)
    if a.frames:
        kf = [(i + 1, f if f >= 0 else len(verts) + f, '') for i, f in enumerate(a.frames)]
        src = 'explicit --frames'
    else:
        plan_path = a.plan or (a.gvhmr_dir.parent / 'plan.json')
        kf = plan_keyframes(plan_path, len(verts))
        src = f'plan {Path(plan_path).name}'
        if kf is None:
            kf = even_keyframes(len(verts), a.n_frames)
            src = f'no plan at {plan_path} -> {a.n_frames} evenly spaced'
    frames = [f for _, f, _ in kf]
    labels = {f: (f'step {st}' + (f' {nm}' if nm else '')) for st, f, nm in kf}
    kf_meta = {f: (st, nm) for st, f, nm in kf}
    print(f'[step 6] keyframes from {src}: ' +
          ', '.join(f'step{st}->f{f}' for st, f, _ in kf))
    # Orbit about the body so the person stays framed in the side views; using the
    # scene centroid instead would swing the camera off the subject entirely.
    pivot = verts[frames].reshape(-1, 3).mean(0)
    print(f'[step 6] {len(frames)} keyframes x {len(a.angles)} angles '
          f'{[int(x) for x in a.angles]}  ({W}x{H}) -> {render_dir}')

    poses = [(ang, T if abs(ang) < 1e-6 else _orbital_pose(T, pivot, np.radians(ang)))
             for ang in a.angles]
    body_pts = verts[frames].reshape(-1, 3)

    # Angle-outer: the static scene (and its optional front cut) is built once per
    # column instead of once per panel.
    want_video = not a.no_video and not a.stills_only
    if want_video:
        import imageio.v2 as imageio

    frame_set = set(frames)
    # Frames the video needs; the sheet's sampled frames are pulled out of the SAME
    # pass, so asking for both costs nothing beyond the extra frames themselves.
    seq = (list(range(0, len(verts), a.video_stride)) if want_video else frames)
    seq = sorted(set(seq) | frame_set)

    kf_dir = render_dir / 'keyframes'
    kf_files = {}
    if not a.no_keyframe_images:
        kf_dir.mkdir(parents=True, exist_ok=True)

    cols = [{} for _ in poses]
    view_videos = []
    for ci, (ang, Tc) in enumerate(poses):
        mesh = (front_cut(scene_mesh, body_pts, Tc, a.front_margin)
                if (not a.no_front_cut and abs(ang) > 1e-6) else scene_mesh)
        rend = SceneRenderer(mesh, K, W, H)
        vpath = render_dir / f'view_{ANGLE_TAG(ang)}.mp4'
        writer = (imageio.get_writer(vpath, fps=a.fps, codec='libx264',
                                     quality=8, macro_block_size=1)
                  if want_video else None)
        try:
            col = {}
            for f in seq:
                raw = rend.render(verts[f], faces, Tc)
                if f in frame_set and not a.no_keyframe_images:
                    st, nm = kf_meta[f]
                    stem = f'step{st:02d}' + (f'_{safe_name(nm)}' if nm else '')
                    # Individual keyframes are saved CLEAN (no label burned in) so
                    # they drop straight into figures/comparisons; the filename
                    # carries step, action and view. The grid and video keep labels.
                    Image.fromarray(raw).save(kf_dir / f'{stem}_{ANGLE_TAG(ang)}.png')
                    kf_files.setdefault(f, []).append(f'{stem}_{ANGLE_TAG(ang)}.png')
                img = Image.fromarray(raw.copy())
                view = ('DSLR (GT camera)' if abs(ang) < 1e-6
                        else f'orbit {ang:+.0f} deg')
                lab = (f'{labels[f]}  f{f}  {view}' if f in labels
                       else f'f{f}  {view}')
                dr = ImageDraw.Draw(img)
                dr.rectangle([0, 0, 420, 26], fill=(0, 0, 0))
                dr.text((6, 7), lab, fill=(255, 255, 0))
                arr = np.asarray(img)
                if writer is not None:
                    writer.append_data(arr)
                if f in frame_set:
                    col[f] = arr
        finally:
            if writer is not None:
                writer.close()
            rend.close()
        cols[ci] = col
        if want_video:
            view_videos.append(vpath)
            print(f'  angle {ang:+.0f} done -> {vpath.name}', flush=True)
        else:
            print(f'  angle {ang:+.0f} done', flush=True)
    if a.orbit_pivot == 'keyframe':
        # Re-render the sampled keyframes with each one pivoting on its OWN body,
        # so no still is framed against a centroid its subject is nowhere near.
        # One camera per (keyframe, angle) — hence one front cut each, which is
        # why this is a separate pass rather than folded into the video loop.
        print('  [stills] per-keyframe orbit pivot', flush=True)
        for ci, (ang, _) in enumerate(poses):
            for f in frames:
                Tc = (T if abs(ang) < 1e-6
                      else _orbital_pose(T, verts[f].mean(0), np.radians(ang)))
                mesh = (front_cut(scene_mesh, verts[f], Tc, a.front_margin)
                        if (not a.no_front_cut and abs(ang) > 1e-6) else scene_mesh)
                r2 = SceneRenderer(mesh, K, W, H)
                try:
                    raw = r2.render(verts[f], faces, Tc)
                finally:
                    r2.close()
                if not a.no_keyframe_images:
                    st, nm = kf_meta[f]
                    stem = f'step{st:02d}' + (f'_{safe_name(nm)}' if nm else '')
                    Image.fromarray(raw).save(kf_dir / f'{stem}_{ANGLE_TAG(ang)}.png')
                img = Image.fromarray(raw.copy())
                view = ('DSLR (GT camera)' if abs(ang) < 1e-6 else f'orbit {ang:+.0f} deg')
                lab = f'{labels[f]}  f{f}  {view}' if f in labels else f'f{f}  {view}'
                dr = ImageDraw.Draw(img)
                dr.rectangle([0, 0, 420, 26], fill=(0, 0, 0))
                dr.text((6, 7), lab, fill=(255, 255, 0))
                cols[ci][f] = np.asarray(img)
            print(f'  [stills] angle {ang:+.0f} done', flush=True)

    tiles = [np.hstack([cols[c][r] for c in range(len(cols))]) for r in frames]
    sheet = Image.fromarray(np.vstack(tiles))
    sheet_path = render_dir / 'keyframes_pm60.png'
    sheet.save(sheet_path)
    print(f'[step 6] keyframe sheet {sheet_path}  ({sheet.width}x{sheet.height})')
    (render_dir / 'keyframes.json').write_text(json.dumps(
        {'source': src, 'n_video_frames': int(len(verts)),
         'keyframes': [{'step': st, 'frame': f, 'action': nm,
                        'images': kf_files.get(f, [])} for st, f, nm in kf],
         'angles': [float(x) for x in a.angles]}, indent=2))
    if not a.no_keyframe_images:
        n = sum(len(v) for v in kf_files.values())
        print(f'[step 6] {n} individual keyframe images -> {kf_dir}')

    if want_video:
        merged = render_dir / 'multiview.mp4'
        hstack_videos(view_videos, merged, a.fps)
        print(f'[step 6] side-by-side video {merged}  '
              f'({len(seq)} frames @ {a.fps} fps, {len(view_videos)} views)')
    print(f'[step 6 done] {render_dir}')


if __name__ == '__main__':
    main()
