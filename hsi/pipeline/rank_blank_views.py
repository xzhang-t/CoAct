"""Rescore view candidates by how much of the image is blank.
    rank_blank_views.py <hyp dir> <scan mesh> <candidates json (search_view.py, TOPN=...)> <decor spec json|none> <out json> <out jpg>
Renders each candidate (pyrender, flat vertex colours, decor region painted out the same way as
recolor_scene_region.py, keyframe bodies drawn) and measures blank = fraction of the image that is
background (scan holes / void) or featureless (16 px blocks with luma std < BLANK_STD, default 0.02).
Writes the candidates sorted by blank (+ the old score as a tie-break) with a 'blank_img' field."""
import hsi_paths
import os, json, sys
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
from pathlib import Path
import numpy as np, trimesh, pyrender
from PIL import Image, ImageDraw
R = Path(sys.argv[1]); cur = json.loads((R / 'keyframe_renders/optimized/camera.json').read_text()); W, H = cur['resolution']
cands = json.load(open(sys.argv[3])); scan = trimesh.load(sys.argv[2], process=False)
sys.path.insert(0, hsi_paths.ALIGN3D); from gpu_ray import Caster; CASTER = Caster(scan)
# front-side cameras (search_view.py MIN_FACING) win over relaxed ones from another lens's search
if any(not c.get('facing_relaxed') for c in cands): cands = [c for c in cands if not c.get('facing_relaxed')]
col = np.asarray(scan.visual.vertex_colors).astype(float) / 255
if sys.argv[4] != 'none':  # same plane fit + fill as recolor_scene_region.py
    ds = json.load(open(sys.argv[4])); P = np.load(ds['points']); v = np.asarray(scan.vertices); rng = np.random.default_rng(0); best = None
    for _ in range(2000):
        t = P[rng.choice(len(P), 3, replace=False)]; nn = np.cross(t[1] - t[0], t[2] - t[0])
        if np.linalg.norm(nn) < 1e-9: continue
        nn /= np.linalg.norm(nn)
        if abs(nn[2]) > .2: continue
        inl = np.abs((P - t[0]) @ nn) < .03
        if best is None or inl.sum() > best.sum(): best = inl
    P = P[best]; ctr = P.mean(0); _, _, vt = np.linalg.svd(P - ctr)
    d = (v - ctr) @ vt[2]; uv = np.stack([(v - ctr) @ vt[0], (v - ctr) @ vt[1]], 1); puv = np.stack([(P - ctr) @ vt[0], (P - ctr) @ vt[1]], 1)
    m = ds.get('margin_m', .15); region = (np.abs(d) < ds.get('plane_tol_m', .04)) & (uv >= puv.min(0) - m).all(1) & (uv <= puv.max(0) + m).all(1)
    luma = col[:, :3] @ np.array([.2126, .7152, .0722]); dark = region & (luma < ds.get('max_luma', .6))
    col[dark] = np.median(col[region & ~dark], 0) if (region & ~dark).sum() > 50 else [.8, .8, .8, 1.]
    print('decor painted', int(dark.sum()), 'vertices')
scan.visual.vertex_colors = (col * 255).astype(np.uint8)
sc = pyrender.Scene(ambient_light=[.9, .9, .9], bg_color=[0, 0, 0, 0]); sc.add(pyrender.Mesh.from_trimesh(scan))
bodies = []
for p in sorted((R / 'optimized_render_inputs').glob('frame_[0-9][0-9][0-9][0-9].npz')):  # bodies as orange points (no faces stored)
    bv = np.load(p)['vertices'][0]; bodies.append(pyrender.Mesh.from_points(bv, colors=np.tile([1., .47, 0.], (len(bv), 1)))); sc.add(bodies[-1])
# pitch variants (PITCHES deg, tilt the camera down about its x axis): more floor/equipment, less wall;
# kept only if every keyframe body stays in frame with the search_view margin (6%).
allv = [np.load(p)['vertices'][0][::10] for p in sorted((R / 'optimized_render_inputs').glob('frame_[0-9][0-9][0-9][0-9].npz'))]
allf = [v[v[:, 2] < np.quantile(v[:, 2], .04)] for v in (np.load(p)['vertices'][0][::2] for p in sorted((R / 'optimized_render_inputs').glob('frame_[0-9][0-9][0-9][0-9].npz')))]
out = []
for c in cands:
    for pd in [float(x) for x in os.environ.get('PITCHES', '0').split(',')]:
        a = np.radians(pd); Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        T = np.array(c['T']); T[:3, :3] = T[:3, :3] @ Rx  # opencv cam: +y down, +z forward -> positive a pitches down
        W2C = np.linalg.inv(T); fc = c.get('lens_mm', cur['lens_mm']) / cur['sensor_width_mm'] * W; ok = True
        for v in allv:
            z = v @ W2C[:3, :3].T + W2C[:3, 3]; u = fc * z[:, 0] / z[:, 2] + W / 2; w = fc * z[:, 1] / z[:, 2] + H / 2
            if u.min() < .06 * W or u.max() > .94 * W or w.min() < .06 * H or w.max() > .94 * H: ok = False; break
        if not ok: continue
        if pd == 0:  # feet (lowest 4% of each keyframe body) must be visible: the belt contact is the action
            C0 = np.array(c['T'])[:3, 3]; fv = []
            for v in allf:
                d = v - C0; L = np.linalg.norm(d, axis=1); d /= L[:, None]
                h = CASTER.first_hit(C0, d); fv.append(np.mean(h > L - .05))   # GPU (gpu_ray.py; GPU_RAY=0 = Embree)
            c['foot_vis'] = float(min(fv))
        if c['foot_vis'] >= float(os.environ.get('MIN_FOOT_VIS', .8)): out.append(dict(c, T=T.tolist(), pitch=pd))
print(len(cands), 'candidates ->', len(out), 'with pitch variants'); cands = out
r = pyrender.OffscreenRenderer(W, H); node = None; B = 16; STD = float(os.environ.get('BLANK_STD', .02))
for c in cands:
    T = np.array(c['T']) @ np.diag([1, -1, -1, 1]); fc = c.get('lens_mm', cur['lens_mm']) / cur['sensor_width_mm'] * W
    if node is not None: sc.remove_node(node)
    node = sc.add(pyrender.IntrinsicsCamera(fc, fc, W / 2, H / 2, znear=.05), pose=T)
    rgb = r.render(sc, flags=pyrender.RenderFlags.FLAT)[0]  # display: with bodies; metric: scan only (bodies hide the wall)
    for b in bodies: b.is_visible = False
    rgb0, dep = r.render(sc, flags=pyrender.RenderFlags.FLAT)
    for b in bodies: b.is_visible = True
    im = rgb0[:H // B * B, :W // B * B].astype(float) / 255
    lu = (im @ [.2126, .7152, .0722]).reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(H // B, W // B, -1)
    hole = (dep[:H // B * B, :W // B * B] == 0).reshape(H // B, B, W // B, B).mean((1, 3)) > .5
    c['blank_img'] = float(((lu.std(-1) < STD) | hole).mean()); c['hole_img'] = float(hole.mean()); c['_rgb'] = rgb
cands.sort(key=lambda c: c['blank_img'] + .1 * c['score'])
tiles = []
for i, c in enumerate(cands[:12]):
    im = Image.fromarray(c['_rgb']).resize((400, 300)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 400, 16), fill=(0, 0, 0)); d.text((4, 2), f"#{i} cam {c['c']} p{c['pitch']:.0f} blank {c['blank_img']:.2f} hole {c['hole_img']:.2f} hmin {c['hmin']:.2f} foot {c['foot_vis']:.2f}", fill=(255, 255, 0)); tiles.append(im)
S = Image.new('RGB', (1600, 300 * ((len(tiles) + 3) // 4))); [S.paste(t, (400 * (i % 4), 300 * (i // 4))) for i, t in enumerate(tiles)]; S.save(sys.argv[6], quality=88)
for c in cands: c.pop('_rgb')
json.dump(cands, open(sys.argv[5], 'w'), indent=1)
for i, c in enumerate(cands[:12]): print(i, c['c'], 'pitch', c['pitch'], 'blank %.2f hole %.2f hmin %.2f vis %.2f foot %.2f score %.2f' % (c['blank_img'], c['hole_img'], c['hmin'], c['vis_min'], c['foot_vis'], c['score']))
ref = [c for c in cands if c['c'] == [3.32, 2.25, 1.9] and c['pitch'] == 0]
if ref: print('current view24 blank %.2f rank %d' % (ref[0]['blank_img'], cands.index(ref[0])))
