"""Free virtual-camera search over the whole room.
View rules, all defaults here: (1) the person is in frame in EVERY keyframe, away from
the image edges (MARGIN, default 6%); (2) person and interaction object not too small: the person's
longer box side >= MIN_HMIN (default 0.4) in every keyframe, the keyframes' contact targets all in frame
with an extent >= MIN_OBJ (default 0.12); (3) action clearly visible: body visibility >= MIN_VIS
(0.85) and contact-target visibility >= 0.75 in every keyframe. LENS_MM may lengthen the lens. Camera centers on a 0.25 m grid
inside the scan's room box, heights 1.2-1.9 m, always aimed at the h0 motion center (so the person is
centered). Hard: every h0 keyframe body fully in frame (5% margin), >= MIN_DEPTH (1.0 m) away, camera >= 0.35 m
from geometry. Score: occlusion, near-camera clutter, mural closeness to the person (px), size."""
import hsi_paths
import json, os, sys, itertools
from pathlib import Path
import numpy as np, trimesh
# generic: search_view.py <hyp dir with optimized_render_inputs + keyframe_renders/optimized> <scan mesh> <out json>
R = Path(sys.argv[1]); OUTJ = Path(sys.argv[3]); D = OUTJ.parent
cur = json.loads((R / 'keyframe_renders/optimized/camera.json').read_text())
W, H = cur['resolution']; LENS = float(os.environ.get('LENS_MM', cur['lens_mm'])); f = LENS / cur['sensor_width_mm'] * W; K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])  # LENS_MM: try a longer lens; K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
kfp = sorted((R / 'optimized_render_inputs').glob('frame_[0-9][0-9][0-9][0-9].npz')); bodies = [np.load(p)['vertices'][0][::20] for p in kfp]
MARGIN = float(os.environ.get('MARGIN', .06)); MIN_OBJ = float(os.environ.get('MIN_OBJ', .12)); MIN_VIS = float(os.environ.get('MIN_VIS', .85))
os.environ.setdefault('MIN_HMIN', '0.4')
MIN_DEPTH = float(os.environ.get('MIN_DEPTH', 1))  # nearest body point along the viewing direction (m), every keyframe
# contact targets of the keyframes (draft frame_specs) = where the action happens on the object
ex = json.loads((R / 'run_config.json').read_text())['example']; specs = json.loads((R / 'draft' / ex / 'frame_specs.json').read_text())
kids = {int(p.stem.split('_')[1]) for p in kfp}
CT = np.array([a['target_world'] for fs in specs if fs.get('frame') in kids for a in fs.get('constraints', []) if a.get('contact') and a.get('target_world')] or np.zeros((0, 3)))
allb = np.concatenate(bodies); target = (allb.min(0) + allb.max(0)) / 2
# FACING: the camera must be on the person's front side. Body forward per keyframe = horizontal (left hip - right hip) x up (SMPL-X
# J_regressor hips 1/2). facing = cos(forward, camera - pelvis); hard: mean over keyframes >= MIN_FACING (default 0.2, ~front half incl.
# three-quarter views); score: - FACING_W (default 1) * mean. MIN_FACING=-1 FACING_W=0 = old behaviour.
_J = np.load(hsi_paths.smplx('male'), allow_pickle=True)['J_regressor']; _J = _J.toarray() if hasattr(_J, 'toarray') else np.asarray(_J)
FWD, PEL = [], []
for _p in kfp:
    _v = np.load(_p)['vertices'][0]; _lh, _rh = _J[1] @ _v, _J[2] @ _v; _fw = np.cross(_lh - _rh, [0, 0, 1.]); _fw[2] = 0
    FWD.append(_fw / max(np.linalg.norm(_fw), 1e-9)); PEL.append(_J[0] @ _v)
FWD, PEL = np.array(FWD), np.array(PEL)
MIN_FACING = float(os.environ.get('MIN_FACING', .2)); FACING_W = float(os.environ.get('FACING_W', 1))
mesh = trimesh.load(sys.argv[2], process=False)
# ray casting on the GPU (align3d/gpu_ray.py, Warp BVH) and batched over all cameras of the grid; GPU_RAY=0 = the same code on Embree (CPU
# reference). Same candidates as the per-camera Embree loop (search_view_cpu.py).
sys.path.insert(0, hsi_paths.ALIGN3D); from gpu_ray import Caster; ray = Caster(mesh)
MURAL = np.zeros((0, 3))  # human-like decor is handled by the render-time decor check
# BLANK_W: penalise the image fraction that is featureless -- rays that miss the scan (holes / void) or hit a vertical wall whose local
# colour is flat or that the decor registry paints out (DECOR=<decor spec json>). 0 = off (old behaviour).
BLANK_W = float(os.environ.get('BLANK_W', 0)); blank_of = None
if BLANK_W:
    from scipy.spatial import cKDTree
    V = np.asarray(mesh.vertices); LU = np.asarray(mesh.visual.vertex_colors)[:, :3] @ np.array([.2126, .7152, .0722]) / 255
    TREE = cKDTree(V); FN = np.asarray(mesh.face_normals); DREG = None
    if os.environ.get('DECOR'):
        ds = json.load(open(os.environ['DECOR'])); P = np.load(ds['points']); rng = np.random.default_rng(0); best = None
        for _ in range(2000):  # same wall-plane fit as recolor_scene_region.py
            t = P[rng.choice(len(P), 3, replace=False)]; nn = np.cross(t[1] - t[0], t[2] - t[0])
            if np.linalg.norm(nn) < 1e-9: continue
            nn /= np.linalg.norm(nn)
            if abs(nn[2]) > .2: continue
            inl = np.abs((P - t[0]) @ nn) < .03
            if best is None or inl.sum() > best.sum(): best = inl
        P = P[best]; ctr = P.mean(0); _, _, vt = np.linalg.svd(P - ctr); puv = np.stack([(P - ctr) @ vt[0], (P - ctr) @ vt[1]], 1)
        m = ds.get('margin_m', .15); DREG = (ctr, vt, puv.min(0) - m, puv.max(0) + m, ds.get('plane_tol_m', .04))
    def blank_of(c, d):
        loc, idx, ray_i = ray.intersects_location(np.repeat(c[None], len(d), 0), d, multiple_hits=False)
        flat = np.abs(FN[idx][:, 2]) < .3
        _, nb = TREE.query(loc, k=48); tex = LU[nb].std(1) < float(os.environ.get('BLANK_STD', .035))
        bl = flat & tex
        if DREG is not None:
            ctr, vt, lo, hi, tol = DREG; q = loc - ctr; uv = np.stack([q @ vt[0], q @ vt[1]], 1)
            bl |= flat & (np.abs(q @ vt[2]) < tol) & (uv >= lo).all(1) & (uv <= hi).all(1)
        return float((len(d) - len(loc) + bl.sum()) / len(d))
def look(c, t):
    z = t - c; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c; return T
dirs = np.array([v for v in itertools.product([-1, 0, 1], repeat=3) if any(v)], float); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
gy, gx = np.mgrid[0:H:H / 24, 0:W:W / 32] + 8
pix = np.stack([(gx.ravel() - W / 2) / f, (gy.ravel() - H / 2) / f, np.ones(gx.size)], 1); pix /= np.linalg.norm(pix, axis=1, keepdims=True)
# room box: around the motion, clipped to the scan
lo3, hi3 = np.asarray(mesh.vertices).min(0), np.asarray(mesh.vertices).max(0)
xs = np.arange(max(lo3[0], target[0] - 5), min(hi3[0], target[0] + 5), .25); ys = np.arange(max(lo3[1], target[1] - 5), min(hi3[1], target[1] + 5), .25)
rows, rows_back = [], []
# 1. camera grid, >= 1.2 m from the motion centre; inside the room (ceiling + floor hit) and >= 0.35 m clearance: one batched cast
C = np.array([[x, y, zc] for x, y, zc in itertools.product(xs, ys, [float(h) for h in os.environ.get('CAM_HEIGHTS', '1.2,1.55,1.9').split(',')])  # CAM_HEIGHTS: higher cameras see into tubs
              if np.linalg.norm(np.array([x, y]) - target[:2]) >= 1.2]).reshape(-1, 3)
D0 = np.concatenate([np.array([[0, 0, 1.], [0, 0, -1.]]), dirs]); n0 = len(D0)
h0 = ray.first_hit(np.repeat(C, n0, 0), np.tile(D0, (len(C), 1))).reshape(len(C), n0)
# the up ray (ceiling hit) is an indoor test; NEED_CEILING=0 for an open outdoor scene
NEED_CEILING = os.environ.get('NEED_CEILING', '1') == '1'
C = C[(np.isfinite(h0[:, :2]).all(1) if NEED_CEILING else np.isfinite(h0[:, 1])) & (h0[:, 2:].min(1) >= .35)]
print('NEED_CEILING', NEED_CEILING, len(C), 'cameras after the in-scene test', flush=True)
# MAX_DIST = largest median camera -> pelvis distance over the keyframes (m); 0 = no limit
MAX_DIST = float(os.environ.get('MAX_DIST', '0'))
if MAX_DIST > 0:
    _md = np.array([np.median(np.linalg.norm(PEL - c[None], axis=1)) for c in C]); C = C[_md <= MAX_DIST]
    print('MAX_DIST', MAX_DIST, len(C), 'cameras within the median camera-body distance', flush=True)
# 2. projection rules (no rays): bodies in frame with margin, >= MIN_DEPTH away, contact targets in frame and large enough, person size
cams = []
for c in C:
    _dc = c[None] - PEL; _dc[:, 2] = 0; facing = float(np.mean(np.sum(FWD * _dc, 1) / np.maximum(np.linalg.norm(_dc, axis=1), 1e-9)))
    back = facing < MIN_FACING   # kept aside: used only if NO camera of this search is on the front side (ladder, wall-facing actions)
    T = look(c, target); W2C = np.linalg.inv(T); ok = True; boxes = []
    for v in bodies:
        z = v @ W2C[:3, :3].T + W2C[:3, 3]
        if z[:, 2].min() < MIN_DEPTH: ok = False; break
        uv = z @ K.T; uv = uv[:, :2] / uv[:, 2:]; boxes.append((uv.min(0), uv.max(0)))
    if not ok: continue
    lo = np.min([b[0] for b in boxes], 0); hi = np.max([b[1] for b in boxes], 0)
    if lo[0] < MARGIN * W or lo[1] < MARGIN * H or hi[0] > (1 - MARGIN) * W or hi[1] > (1 - MARGIN) * H: continue
    obj = 0.
    if len(CT):
        zc = CT @ W2C[:3, :3].T + W2C[:3, 3]
        if zc[:, 2].min() < .3: continue
        ut = zc @ K.T; ut = ut[:, :2] / ut[:, 2:]
        if (ut.min(0) < [.05 * W, .05 * H]).any() or (ut.max(0) > [.95 * W, .95 * H]).any(): continue
        obj = max(np.ptp(ut[:, 0]) / W, np.ptp(ut[:, 1]) / H)
        if obj < MIN_OBJ: continue
    hmax = max((b[1][1] - b[0][1]) / H for b in boxes); hmin = min(max((b[1][0] - b[0][0]) / W, (b[1][1] - b[0][1]) / H) for b in boxes)  # longer box side: lying poses are wide, not tall
    if hmax < .3 or hmin < float(os.environ.get('MIN_HMIN', 0)): continue  # MIN_HMIN: person height in EVERY keyframe
    cams.append(dict(c=c, T=T, facing=facing, back=back, obj=obj, hmin=hmin, hmax=hmax))
# 3. visibility rays of every remaining camera in one batched cast: contact targets, body points (every keyframe), image grid (clutter)
P = [v[::6] for v in bodies]; nb = [len(p) for p in P]; Pall = np.concatenate(P) if P else np.zeros((0, 3))
O, Dd, Lr = [], [], []
for cm in cams:
    c = cm['c']; d1 = CT - c; L1 = np.linalg.norm(d1, axis=1); d2 = Pall - c; L2 = np.linalg.norm(d2, axis=1); d3 = pix @ cm['T'][:3, :3].T
    Dd += [d1 / L1[:, None], d2 / L2[:, None], d3]; Lr += [L1, L2, np.full(len(d3), np.nan)]; O.append(np.repeat(c[None], len(d1) + len(d2) + len(d3), 0))
hit = ray.first_hit(np.concatenate(O), np.concatenate(Dd)) if cams else np.zeros(0); Lr = np.concatenate(Lr) if cams else np.zeros(0)
per = len(CT) + len(Pall) + len(pix); MIN_CVIS = float(os.environ.get('MIN_CVIS', .75))   # MIN_CVIS: compromise fallback
for k, cm in enumerate(cams):
    hk, Lk = hit[k * per:(k + 1) * per], Lr[k * per:(k + 1) * per]; c, T, hmin, obj = cm['c'], cm['T'], cm['hmin'], cm['obj']
    if len(CT):
        cvis = float(np.mean(hk[:len(CT)] > Lk[:len(CT)] - .06))
        if cvis < MIN_CVIS: continue
    else: cvis = 1.
    hb, Lb = hk[len(CT):len(CT) + len(Pall)], Lk[len(CT):len(CT) + len(Pall)]; vis = []; s0 = 0
    for n_ in nb: vis.append(np.mean(hb[s0:s0 + n_] > Lb[s0:s0 + n_] - .05)); s0 += n_
    if min(vis) < MIN_VIS: continue
    clutter = np.mean(hk[len(CT) + len(Pall):] < 1.2)
    mural_frac, gap = 0., 1e3
    blank = blank_of(c, pix @ T[:3, :3].T) if blank_of else 0.
    facing = cm['facing']; back = cm['back']
    score = 2 * (1 - min(vis)) + 2 * clutter + (1 - cvis) - .5 * hmin - .3 * obj + BLANK_W * blank - FACING_W * facing
    (rows_back if back else rows).append(dict(c=c.round(2).tolist(), facing=facing, facing_relaxed=bool(back), hmin=hmin, obj=obj, contact_vis=cvis, lens_mm=LENS, vis_min=min(vis), clutter=clutter, mural_in_view=mural_frac, mural_gap_px=gap, blank=blank, hmax=cm['hmax'], score=score, T=T.tolist()))
if not rows and rows_back:
    print(f'FACING_RELAXED: no camera on the front side (mean facing >= {MIN_FACING}); using the {len(rows_back)} other valid cameras')
    rows = rows_back
rows.sort(key=lambda r: r['score'])
pick = []
for r in rows:
    if all(np.linalg.norm(np.subtract(r['c'], q['c'])) > .6 for q in pick): pick.append(r)
print(len(rows), 'valid; diverse best:')
for r in pick[:8]: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != 'T'})
for r in pick: r.update(dl=0., dfw=0., dz=0., center=0.)
json.dump(pick[:int(os.environ.get('TOPN', 8))], open(OUTJ, 'w'), indent=1)  # TOPN: keep more diverse candidates for a rescoring pass
