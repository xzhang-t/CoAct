"""Evidence sheets for keyframe repair: each pose in the scan with every scan point inside the body in red and labelled joints,
from the case camera, three orbit views and a close-up of the deepest penetration. agent env (pyrender), compute node:
  python render.py --scene SCENE.ply --camera camera.json --out DIR --pose name=pose.npz [--pose ...]
Writes DIR/<name>_sheet.png (2x3 tiles, 640x480 each).
"""
import argparse, json, os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
from pathlib import Path
import numpy as np, trimesh, pyrender
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

LABELS = ['pelvis', 'L_hip', 'R_hip', 'spine1', 'L_knee', 'R_knee', 'spine2', 'L_ankle', 'R_ankle', 'spine3', 'L_foot', 'R_foot', 'neck', 'L_collar',
          'R_collar', 'head', 'L_shoulder', 'R_shoulder', 'L_elbow', 'R_elbow', 'L_wrist', 'R_wrist']
W_, H_ = 640, 480


def look_at(eye, tgt):
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, eye; return M


def main(a):
    scn = trimesh.load(a.scene, process=False); cam = json.loads(Path(a.camera).read_text()); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = pyrender.OffscreenRenderer(W_, H_); mat = lambda c: pyrender.MetallicRoughnessMaterial(baseColorFactor=c, doubleSided=True, alphaMode='BLEND' if c[3] < 1 else 'OPAQUE')
    for spec in a.pose:
        name, path = spec.split('=', 1); z = np.load(path, allow_pickle=True); V = z['verts_world'][a.frame]; F = z['faces']
        J = np.asarray(z['joints22']).reshape(-1, 22, 3)[a.frame] if 'joints22' in z.files else None   # written by run.py for every rendered pose
        c = V.mean(0); keep = np.all(np.abs(scn.triangles_center - c) < np.r_[1.5, 1.5, 1.3], 1)
        S = trimesh.Trimesh(scn.vertices, scn.faces[keep], process=False); S.remove_unreferenced_vertices(); body = trimesh.Trimesh(V, F, process=False)
        P = S.vertices[np.all((S.vertices > V.min(0) - .02) & (S.vertices < V.max(0) + .02), 1)]
        d, nn = cKDTree(V).query(P); ins = (((P - V[nn]) * body.vertex_normals[nn]).sum(1) < -.005) & (d < .15); Pin = P[ins]
        focus = P[ins][np.argmax(d[ins])] if ins.any() else c
        views = {'case_camera': None, 'front_oblique': (c + [1.6, -1.6, .9], c), 'side': (c + [-1.8, .3, .5], c), 'back_oblique': (c + [-1.2, 1.7, 1.0], c),
                 'top': (c + [.05, .05, 2.2], c), 'deepest_closeup': (focus + [-.5, -.4, .35], focus)}
        tiles = []
        for view, ev in views.items():
            s = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[.4, .4, .4])
            s.add(pyrender.Mesh.from_trimesh(S, material=mat([.75, .75, .78, 1]))); s.add(pyrender.Mesh.from_trimesh(body, material=mat([.93, .6, .3, .6])))
            if len(Pin):
                sp = trimesh.creation.icosphere(subdivisions=1, radius=.006); tf = np.tile(np.eye(4), (len(Pin), 1, 1)); tf[:, :3, 3] = Pin
                s.add(pyrender.Mesh.from_trimesh(sp, poses=tf, material=mat([.9, .05, .05, 1])))
            if ev is None:
                K = np.array(cam['K']); T = np.array(cam.get('matrix_world', cam.get('camera_to_world'))); sx = W_ / cam['resolution'][0]
                camn = pyrender.IntrinsicsCamera(K[0, 0] * sx, K[1, 1] * sx, K[0, 2] * sx, K[1, 2] * sx); fx, cx, cy = K[0, 0] * sx, K[0, 2] * sx, K[1, 2] * sx
            else:
                T = look_at(np.array(ev[0], float), np.array(ev[1], float)); yf = np.pi / 4 if view != 'deepest_closeup' else np.pi / 5
                camn = pyrender.PerspectiveCamera(yfov=yf, aspectRatio=W_ / H_); fx = (H_ / 2) / np.tan(yf / 2); cx, cy = W_ / 2, H_ / 2
            s.add(camn, pose=T); s.add(pyrender.DirectionalLight(intensity=2.5), pose=T)
            im = Image.fromarray(R.render(s)[0]); dr = ImageDraw.Draw(im)
            if J is not None:
                Wi = np.linalg.inv(T)
                for n, x in zip(LABELS, J):
                    q = Wi @ np.r_[x, 1]
                    if q[2] < 0: dr.text((cx + fx * q[0] / -q[2] + 4, cy - fx * q[1] / -q[2] - 4), n, fill=(10, 40, 160))
            dr.rectangle([0, 0, W_, 16], fill=(18, 32, 43)); dr.text((6, 3), f'{name} | {view} | red: {int(ins.sum())} scan pts inside, max {d[ins].max() * 100 if ins.any() else 0:.1f} cm', fill='white')
            tiles.append(im)
        sheet = Image.new('RGB', (W_ * 3, H_ * 2), 'white')
        for i, im in enumerate(tiles): sheet.paste(im, (W_ * (i % 3), H_ * (i // 3)))
        sheet.save(out / f'{name}_sheet.png'); print('SHEET', out / f'{name}_sheet.png', flush=True)
    R.delete()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--scene', required=True); p.add_argument('--camera', required=True); p.add_argument('--out', required=True)
    p.add_argument('--pose', action='append', required=True, help='name=path.npz (verts_world, faces, optional joints22)')
    p.add_argument('--frame', type=int, default=0, help='Frame index when rendering a saved motion')
    main(p.parse_args())
