#!/usr/bin/env python3
"""Render the keyframe calibration (gvhmr_keyframe_calib.py) as meshes from other
viewpoints — no skeletons. For every keyframe in <gvhmr_dir>/calib/:

    rows    = views around the keyframe body: the video camera's side (0°), +90°,
              -90° (side views show the depth error), and top-down
    columns = BEFORE: keyframe SMPL-X (green) + GVHMR SMPL (red)
              AFTER : keyframe SMPL-X (green) + GVHMR SMPL translated (blue)

The scene (static.ply) is cropped to a 1.3 m radius around the body, and per view
the part between the virtual camera and the body is cut away so it never hides
the bodies. Writes <gvhmr_dir>/calib/render_kfNNNN.png and render_all_side.png.
Run in the agent env (pyrender).
"""
import argparse, json, os
from pathlib import Path
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np, trimesh, pyrender
from PIL import Image, ImageDraw, ImageFont

GREEN, RED, BLUE = [70, 175, 95], [215, 75, 65], [65, 110, 225]


def look_at(eye, target, up=(0, 0, 1)):
    f = target - eye; f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    if abs(f @ up) > 0.98:
        up = np.array([0, 1.0, 0])
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    T = np.eye(4); T[:3, 0] = r; T[:3, 1] = u; T[:3, 2] = -f; T[:3, 3] = eye   # OpenGL camera
    return T


def body_mesh(path, rgb):
    m = trimesh.load(path, process=False)
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[c / 255 for c in rgb] + [1.0],
                                             metallicFactor=0.0, roughnessFactor=0.7)
    return pyrender.Mesh.from_trimesh(trimesh.Trimesh(m.vertices, m.faces, process=False), material=mat, smooth=True)


def font(sz):
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf']:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gvhmr_dir', required=True, type=Path)
    p.add_argument('--size', type=int, default=560)
    p.add_argument('--dist', type=float, default=2.4)
    p.add_argument('--crop', type=float, default=1.3)
    p.add_argument('--calib_name', default='calib', help='calib dir under gvhmr_dir (e.g. calib_shared)')
    a = p.parse_args()
    cdir = a.gvhmr_dir / a.calib_name
    calib = json.loads((cdir / 'keyframe_calib.json').read_text())
    cam = json.loads((Path(calib['hyp_dir']) / 'renders' / calib['stage'] / 'camera.json').read_text())
    cpos = np.linalg.inv(np.array(cam['world_to_camera_opencv'], float))[:3, 3]
    mesh_path = np.load(a.gvhmr_dir / 'scene' / 'motion_decoded.npz', allow_pickle=True)['scene_mesh_path'].item()
    S = trimesh.load(mesh_path, process=False)
    SV, SF = np.asarray(S.vertices), np.asarray(S.faces)
    SC = S.visual.vertex_colors if hasattr(S.visual, 'vertex_colors') else None
    r = pyrender.OffscreenRenderer(a.size, a.size)
    f_title, f_lab = font(20), font(16)
    side_tiles = []
    for kr in calib['keyframes']:
        k = kr['keyframe']
        kf = trimesh.load(cdir / f'kf{k:04d}_keyframe.ply', process=False)
        piv = np.asarray(kf.vertices).mean(0)
        h = cpos - piv; h[2] = 0; h /= np.linalg.norm(h)
        elev = np.deg2rad(20)
        def dir_az(deg):
            c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            d = np.array([c * h[0] - s * h[1], s * h[0] + c * h[1], 0])
            return np.cos(elev) * d + np.array([0, 0, np.sin(elev)])
        views = [('video side 0°', dir_az(0)), ('+90°', dir_az(90)), ('-90°', dir_az(-90)),
                 ('top-down', np.array([0.05 * h[0], 0.05 * h[1], 1.0]) / np.linalg.norm([0.05 * h[0], 0.05 * h[1], 1.0]))]
        # crop scene once per keyframe
        near = np.linalg.norm(SV[:, :2] - piv[:2], axis=1) < a.crop
        fk = near[SF].all(1)
        rows = []
        for vname, d in views:
            cent = SV[SF[fk]].mean(1)
            keep = (cent - piv) @ d < 0.25                     # drop geometry between camera and body
            if vname == 'top-down':
                keep &= cent[:, 2] < piv[2] - 0.15 if False else (cent[:, 2] < piv[2] + 0.1) | ((cent - piv) @ d < 0.25)
                keep = cent[:, 2] < piv[2] + 0.1 + 0 * cent[:, 0]  # top view: keep only what is below the pelvis level
            F = SF[fk][keep]
            used, inv = np.unique(F, return_inverse=True)
            sm = trimesh.Trimesh(SV[used], inv.reshape(-1, 3), process=False)
            if SC is not None and len(SC) == len(SV):
                sm.visual.vertex_colors = SC[used]
            scene_node_mesh = pyrender.Mesh.from_trimesh(sm, smooth=False) if len(F) else None
            eye = piv + a.dist * d
            tiles = []
            for col, (name, rgb) in enumerate([('gvhmr', RED), ('gvhmr_aligned', BLUE)]):
                sc = pyrender.Scene(bg_color=[0.96, 0.96, 0.96, 1.0], ambient_light=[0.35] * 3)
                if scene_node_mesh is not None:
                    sc.add(scene_node_mesh)
                sc.add(body_mesh(cdir / f'kf{k:04d}_keyframe.ply', GREEN))
                sc.add(body_mesh(cdir / f'kf{k:04d}_{name}.ply', rgb))
                T = look_at(eye, piv)
                sc.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(50)), pose=T)
                sc.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=T)
                sc.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.5), pose=look_at(piv + np.array([0, 0, 3.0]), piv))
                img, _ = r.render(sc)
                tiles.append(Image.fromarray(img))
            rows.append((vname, tiles))
            if vname == '+90°':
                side_tiles.append((k, kr, tiles))
        W = a.size; lab = 34; head = 74
        sheet = Image.new('RGB', (2 * W + lab * 0, head + len(rows) * (W + lab)), (255, 255, 255))
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 8), f"kf {k} -> GVHMR frame {kr['video_frame']}   move {kr['translation_norm_cm']:.1f} cm "
                          f"(along ray {kr['along_ray_cm']:+.1f})   MPJPE {kr['mpjpe_before_cm']:.1f} -> {kr['mpjpe_after_cm']:.1f} cm",
                fill=(0, 0, 0), font=f_title)
        dr.text((10, 40), 'BEFORE: green keyframe + red GVHMR', fill=tuple(RED), font=f_lab)
        dr.text((W + 10, 40), 'AFTER: green keyframe + blue GVHMR aligned', fill=tuple(BLUE), font=f_lab)
        y = head
        for vname, tiles in rows:
            dr.text((10, y + 8), vname, fill=(60, 60, 60), font=f_lab)
            for c, t in enumerate(tiles):
                sheet.paste(t, (c * W, y + lab))
            y += W + lab
        sheet.save(cdir / f'render_kf{k:04d}.png')
        print('wrote', cdir / f'render_kf{k:04d}.png')
    # overview: +90° side view of every keyframe, before / after
    W = a.size // 2 + 40
    ov = Image.new('RGB', (len(side_tiles) * W, 2 * W + 90), (255, 255, 255)); dr = ImageDraw.Draw(ov)
    dr.text((10, 6), f"{a.gvhmr_dir.parent.name}: +90° side view. top = before (red), bottom = after (blue), green = keyframe",
            fill=(0, 0, 0), font=f_lab)
    for i, (k, kr, tiles) in enumerate(side_tiles):
        dr.text((i * W + 8, 30), f"kf {k} -> f{kr['video_frame']}  {kr['along_ray_cm']:+.1f} cm ray", fill=(0, 0, 0), font=f_lab)
        for j, t in enumerate(tiles):
            ov.paste(t.resize((W, W)), (i * W, 60 + j * W))
    ov.save(cdir / 'render_all_side.png'); print('wrote', cdir / 'render_all_side.png')
    r.delete()


if __name__ == '__main__':
    main()
