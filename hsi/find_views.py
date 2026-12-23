"""Find the DSLR frames that best show a given annotated object in a ScanNet++ scene.

Uses COLMAP poses (dslr/colmap/images.txt, world->camera) with the undistorted
PINHOLE intrinsics from nerfstudio/transforms_undistorted.json, applied to
dslr/resized_undistorted_images.  NOTE: the *poses* inside transforms*.json are in
a different frame from mesh_aligned_0.05.ply and do NOT line up with the
annotations - only the intrinsics from that file are used.

Object pixels come from the object's own mesh vertices (segments_anno "segments"
indexes mesh_aligned_0.05.ply directly), and a point-splat z-buffer of the whole
scene rejects frames where the object is hidden behind a wall.
"""
import json
import hsi_paths
import numpy as np

ROOT = hsi_paths.SCANNETPP


def read_ply_xyz(path):
    with open(path, 'rb') as f:
        n = None
        while True:
            line = f.readline()
            if line.startswith(b'element vertex'):
                n = int(line.split()[-1])
            if line.strip() == b'end_header':
                break
        dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                       ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
        v = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
    return np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def read_colmap(scene):
    """-> (list of (name, R, t)), intrinsics dict."""
    cam = None
    for l in open(f'{ROOT}/{scene}/dslr/colmap/cameras.txt'):
        if l.startswith('#') or not l.strip():
            continue
        p = l.split()
        cam = dict(model=p[1], w=int(p[2]), h=int(p[3]),
                   fx=float(p[4]), fy=float(p[5]), cx=float(p[6]), cy=float(p[7]),
                   k=[float(x) for x in p[8:12]])
        break
    und = json.load(open(f'{ROOT}/{scene}/dslr/nerfstudio/transforms_undistorted.json'))
    cam = dict(model='PINHOLE', w=und['w'], h=und['h'], fx=und['fl_x'], fy=und['fl_y'],
               cx=und['cx'], cy=und['cy'], k=[0.0, 0.0, 0.0, 0.0])
    poses = []
    for i, l in enumerate(open(f'{ROOT}/{scene}/dslr/colmap/images.txt')):
        if l.startswith('#') or not l.strip():
            continue
        p = l.split()
        if len(p) < 10:          # the POINTS2D continuation line
            continue
        poses.append((p[-1], qvec2rot([float(x) for x in p[1:5]]),
                      np.array([float(x) for x in p[5:8]])))
    return poses, cam


def project(pts, R, t, cam):
    """World points -> undistorted pinhole pixel coords."""
    pc = pts @ R.T + t
    z = pc[:, 2]
    ok = z > 0.05
    x, y = pc[ok, 0] / z[ok], pc[ok, 1] / z[ok]
    return cam['fx'] * x + cam['cx'], cam['fy'] * y + cam['cy'], z[ok]




def score_frames(poses, cam, xyz, obj_idx, topk=4, stride=20, ds=8, prefilter=40):
    W, H, cx, cy = cam['w'], cam['h'], cam['cx'], cam['cy']
    gw, gh = W // ds + 1, H // ds + 1
    bg = xyz[::stride]
    obj = xyz[obj_idx]
    if len(obj) > 4000:
        obj = obj[np.linspace(0, len(obj) - 1, 4000).astype(int)]

    rough = []                       # cheap pass: projected extent, no occlusion test
    for name, R, t in poses:
        ou, ov, oz = project(obj, R, t, cam)
        m = (ou >= 0) & (ou < W) & (ov >= 0) & (ov < H)
        if m.sum() < 40:
            continue
        u, v = ou[m], ov[m]
        cen = 1 - min(1.0, (abs(u.mean() - cx) / cx + abs(v.mean() - cy) / cy) / 2)
        rough.append((((u.max()-u.min())*(v.max()-v.min())/(W*H))**0.5 * cen * (m.sum()/len(obj))**0.5,
                      name, R, t))
    rough.sort(key=lambda x: -x[0])

    out = []
    for _, name, R, t in rough[:prefilter]:
        ou, ov, oz = project(obj, R, t, cam)
        inview = (ou >= 0) & (ou < W) & (ov >= 0) & (ov < H)
        if inview.sum() < 40:
            continue
        bu, bv, bz = project(bg, R, t, cam)
        m = (bu >= 0) & (bu < W) & (bv >= 0) & (bv < H)
        cell = (bv[m] // ds).astype(np.int32) * gw + (bu[m] // ds).astype(np.int32)
        zbuf = np.full(gw * gh, np.inf)
        np.minimum.at(zbuf, cell, bz[m])
        ocell = (ov[inview] // ds).astype(np.int32) * gw + (ou[inview] // ds).astype(np.int32)
        vis = oz[inview] < zbuf[ocell] + 0.10       # within 10cm of the nearest surface
        nvis = int(vis.sum())
        frac = nvis / len(obj)
        if nvis < 40 or frac < 0.08:
            continue
        u, v = ou[inview][vis], ov[inview][vis]
        area = np.unique((v // ds).astype(np.int32) * gw + (u // ds).astype(np.int32)).size * ds * ds / (W * H)
        cen = 1 - min(1.0, (abs(u.mean() - cx) / cx + abs(v.mean() - cy) / cy) / 2)
        out.append((float(area ** 0.5 * cen * frac ** 0.5), name,
                    (u.min(), v.min(), u.max(), v.max()), float(np.median(oz[inview][vis])), frac))
    out.sort(key=lambda x: -x[0])
    return out[:topk]


