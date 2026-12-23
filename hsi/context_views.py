"""Real DSLR context photos of contact regions.

The main image (often a crop, or a frame where the contact area is at the edge / occluded) can hide what
stands on a surface: climb_shelf h1 placed a sole target under a canister that the f18 crop cut off.
For each region (targets clustered within CLUSTER_M) this picks up to PER_REGION other ScanNet++ DSLR frames
that see the scan around it (scan vertices within REGION_R_M; COLMAP poses + point-splat occlusion test,
find_views.score_frames), with no two cameras (main frame included) both within MIN_CAM_SEP_M and
MIN_DIR_SEP_DEG of each other (DSLR bursts). Pure geometry, no model call. Images are written downscaled (LONG_SIDE px), optionally
with projected marks [(world xyz, label, rgb)].

    views = pick(original_image, targets, out_dir, marks=None) -> [dict(path, frame, region, ...)]
CONTEXT_VIEWS=0 disables it (callers then pass no extra images).
"""
import json, os, re, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'hsi'))
import find_views as fv  # noqa: E402

CLUSTER_M, REGION_R_M, REGION_MIN_VERTS = .5, .30, 60
PER_REGION, MAX_VIEWS, MIN_CAM_SEP_M, MIN_DIR_SEP_DEG, LONG_SIDE, RANKED = 2, 4, .5, 30., 1024, 60


def enabled():
    return os.environ.get('CONTEXT_VIEWS', '1').lower() not in ('0', 'off', 'false')


def scene_of(original_image):
    """ScanNet++ scene id and the main frame's DSLR name (crop / hash-prefixed variants share its pose)."""
    image = Path(original_image); image = image if image.is_absolute() else ROOT / image
    info = json.loads((image.parent / 'scene_info.json').read_text())
    base = re.sub(r'_f\d+(?=\.[A-Za-z]+$)', '', re.sub(r'^[0-9a-f]{8}_', '', image.name))
    return info.get('scene'), base


def clusters(points):
    out = []
    for p in np.asarray(points, float).reshape(-1, 3):
        for c in out:
            if np.linalg.norm(c['centre'] - p) <= CLUSTER_M:
                c['members'].append(p); c['centre'] = np.mean(c['members'], 0); break
        else:
            out.append(dict(centre=p.copy(), members=[p]))
    return [c['centre'] for c in out]


def centre_of(R, t):
    return -R.T @ t


def duplicate(a, b):
    """(centre, view dir) pairs: same place AND same direction = a burst duplicate."""
    return np.linalg.norm(a[0] - b[0]) < MIN_CAM_SEP_M and a[1] @ b[1] > np.cos(np.radians(MIN_DIR_SEP_DEG))


def pick(original_image, targets, out_dir, marks=None):
    if not enabled() or targets is None or not len(targets): return []
    scene, ref = scene_of(original_image)
    if not scene or not (Path(fv.ROOT) / scene).exists(): return []   # not a ScanNet++ scene: no other photos
    poses, cam = fv.read_colmap(scene)
    xyz = fv.read_ply_xyz(f'{fv.ROOT}/{scene}/scans/mesh_aligned_0.05.ply'); tree = cKDTree(xyz)
    refpose = next(((R, t) for n, R, t in poses if n == ref), None)
    taken = [(centre_of(*refpose), refpose[0][2])] if refpose is not None else []
    others = [p for p in poses if p[0] != ref]; views = []
    for k, c in enumerate(clusters(targets)):
        idx = tree.query_ball_point(c, REGION_R_M)
        if len(idx) < REGION_MIN_VERTS: idx = tree.query_ball_point(c, 2 * REGION_R_M)
        if len(idx) < REGION_MIN_VERTS: continue
        n = 0
        for score, name, box, depth, frac in fv.score_frames(others, cam, xyz, idx, topk=RANKED, prefilter=4 * RANKED):
            R, t = next((R, t) for nm, R, t in others if nm == name); C = centre_of(R, t); here = (C, R[2])
            if any(duplicate(here, q) for q in taken): continue
            taken.append(here); n += 1
            views.append(dict(frame=name, region=k, region_centre=np.round(c, 3).tolist(), score=score, region_box_px=[float(x) for x in box],
                              median_depth_m=depth, visible_fraction=frac, camera_centre=np.round(C, 3).tolist(), R=R, t=t))
            if n == PER_REGION: break
        if len(views) >= MAX_VIEWS: break
    views = views[:MAX_VIEWS]; out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(views):
        img = Image.open(f'{fv.ROOT}/{scene}/dslr/resized_undistorted_images/{v["frame"]}').convert('RGB')
        s = LONG_SIDE / max(img.size); img = img.resize((round(img.width * s), round(img.height * s)))
        R, t = v.pop('R'), v.pop('t'); d = ImageDraw.Draw(img); drawn = []
        for p, label, rgb in marks or []:
            u, w, z = fv.project(np.asarray(p, float)[None], R, t, cam)
            if not len(z): continue
            u, w = float(u[0]) * s, float(w[0]) * s
            if not (0 <= u < img.width and 0 <= w < img.height): continue
            d.ellipse([u - 5, w - 5, u + 5, w + 5], fill=tuple(rgb), outline=(0, 0, 0)); d.text((u + 7, w - 7), str(label), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            drawn.append(str(label))
        v['path'] = str(out_dir / f'context_{i:02d}_{Path(v["frame"]).stem}.jpg'); v['marks_drawn'] = drawn; img.save(v['path'], quality=90)
    (out_dir / 'context_views.json').write_text(json.dumps(dict(scene=scene, main_frame=ref, targets=np.round(np.asarray(targets, float), 4).tolist(),
                                                               settings=dict(cluster_m=CLUSTER_M, region_r_m=REGION_R_M, per_region=PER_REGION, max_views=MAX_VIEWS,
                                                                             min_cam_sep_m=MIN_CAM_SEP_M, min_dir_sep_deg=MIN_DIR_SEP_DEG, long_side=LONG_SIDE), views=views), indent=1))
    return views


def draft_targets(hyp_dir, frames=None, contact_ids=None):
    """[(label 'f<frame>:<contact id>', world xyz)] of a draft hypothesis's scene contacts (self contacts excluded);
    frames default = the representative keyframes (draft_review_selection.json), else every frame spec."""
    hyp_dir = Path(hyp_dir); cfg = json.loads((hyp_dir / 'run_config.json').read_text())
    specs = json.loads((hyp_dir / 'draft' / cfg['example'] / 'frame_specs.json').read_text())
    if frames is None and (hyp_dir / 'draft_review_selection.json').exists():
        sel = json.loads((hyp_dir / 'draft_review_selection.json').read_text()); frames = sel.get('frames') or sel.get('selected_frames')
    out = []
    for f in specs:
        if frames is not None and f['frame'] not in set(map(int, frames)): continue
        for c in f.get('contacts', []):
            if c.get('target_body_feature') or (contact_ids and c['id'] not in contact_ids): continue
            out.append((f"f{f['frame']}:{c['id']}", c['target_world']))
    return cfg, out


def for_hypothesis(hyp_dir, out_dir, frames=None, contact_ids=None, points=None, mark=True):
    """The tool behind director context_photos: context photos for a draft hypothesis's contact targets (or explicit points)."""
    cfg, labelled = draft_targets(hyp_dir, frames, contact_ids)
    targets = [p for _, p in labelled] + [list(map(float, p)) for p in points or []]
    if not targets: raise ValueError('no scene contact targets selected')
    marks = [(p, k, (255, 200, 0)) for k, p in labelled] + [(p, f'P{i}', (0, 200, 255)) for i, p in enumerate(points or [])] if mark else None
    views = pick(ROOT / cfg['original_image'], targets, out_dir, marks)
    return dict(original_image=str(ROOT / cfg['original_image']), targets=[dict(label=k, target_world=p) for k, p in labelled], points=points or [],
                views=views, index=str(Path(out_dir) / 'context_views.json'))
