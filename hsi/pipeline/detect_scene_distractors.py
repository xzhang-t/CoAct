"""Find human-like scene decor in the Ref2VA reference renders.
    gvhmr-python detect_scene_distractors.py <render dir> <scan mesh> [<out dir>]
YOLOv8 (GVHMR's checkpoint) person boxes on every frame_NNNN__reference.png that do not belong to the
rendered SMPL-X body (box covered < 20% by frame_NNNN__reference_mask.png, box IoU with the body bbox < 0.2,
box height >= 15% of the image) are distractors (murals, posters/photos of people, mannequins). Their pixels outside the
body mask are ray-cast onto the scan -> <out>/decor_points.npy + decor_recolor.json (spec for
recolor_scene_region.py) + decor_detections.jpg. Prints DECOR_FOUND <n> or DECOR_NONE.
"""
import hsi_paths
import json, sys
from pathlib import Path
import numpy as np, trimesh
from PIL import Image, ImageDraw
from ultralytics import YOLO
rd, mesh_path = Path(sys.argv[1]), sys.argv[2]; out = Path(sys.argv[3]) if len(sys.argv) > 3 else rd
cam = json.loads((rd / 'camera.json').read_text()); W2C = np.array(cam['world_to_camera_opencv']); C2W = np.linalg.inv(W2C)
W, H = cam['resolution']; f = cam['lens_mm'] / cam['sensor_width_mm'] * W
yolo = YOLO(hsi_paths.gvhmr_ckpt('yolo/yolov8x.pt'))
dets, pix = [], []
for ref in sorted(rd.glob('frame_*__reference.png')):
    im = Image.open(ref).convert('RGB'); m = np.array(Image.open(str(ref).replace('__reference.png', '__reference_mask.png')).convert('L')) > 127
    ys, xs = np.where(m); bb = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None
    res = yolo(np.array(im)[:, :, ::-1], classes=[0], conf=.25, verbose=False)[0].boxes
    for b, conf in zip(res.xyxy.cpu().numpy(), res.conf.cpu().numpy()):
        x0, y0, x1, y1 = b.astype(int); area = max(1, (x1 - x0) * (y1 - y0))
        cover = m[y0:y1, x0:x1].sum() / area
        iou = 0.
        if bb is not None:
            ix = max(0, min(x1, bb[2]) - max(x0, bb[0])); iy = max(0, min(y1, bb[3]) - max(y0, bb[1])); inter = ix * iy
            iou = inter / (area + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter)
        # Decor must be big enough to matter to the video model (>= 15% of the image height):
        # small low-confidence boxes are furniture corners (bike armchair 0.25, 101 px), while the
        # treadmill mural boxes were ~360 px (conf 0.26-0.33, so confidence alone cannot separate).
        if cover < .2 and iou < .2 and (y1 - y0) >= .15 * H:
            dets.append(dict(frame=ref.name, box=[int(x0), int(y0), int(x1), int(y1)], conf=float(conf)))
            yy, xx = np.mgrid[y0:y1, x0:x1]; keep = ~m[y0:y1, x0:x1]; pix.append(np.stack([xx[keep], yy[keep]], 1))
out.mkdir(parents=True, exist_ok=True)
if not dets:
    (out / 'decor_detections.json').write_text(json.dumps(dict(found=0)));print('DECOR_NONE'); sys.exit()
pix = np.unique(np.concatenate(pix), axis=0); pix = pix[np.random.default_rng(0).choice(len(pix), min(len(pix), 6000), replace=False)]
d = np.stack([(pix[:, 0] + .5 - W / 2) / f, (pix[:, 1] + .5 - H / 2) / f, np.ones(len(pix))], 1) @ C2W[:3, :3].T
d /= np.linalg.norm(d, axis=1, keepdims=True)
mesh = trimesh.load(mesh_path, process=False)
# Ray-cast only against faces whose centroid projects into a detection box (+5%) in front of the camera: whole-scan BVHs of large scans OOM
# the dev job.
cz = mesh.triangles_center @ W2C[:3, :3].T + W2C[:3, 3]; front = cz[:, 2] > .05
uvc = np.full((len(cz), 2), -1e9); uvc[front] = cz[front, :2] / cz[front, 2:] * f + [W / 2, H / 2]
keep = np.zeros(len(cz), bool)
for e in dets:
    x0, y0, x1, y1 = e['box']; mx, my = .05 * W, .05 * H
    keep |= front & (uvc[:, 0] > x0 - mx) & (uvc[:, 0] < x1 + mx) & (uvc[:, 1] > y0 - my) & (uvc[:, 1] < y1 + my)
mesh = mesh.submesh([np.where(keep)[0]], append=True)
try:
    from trimesh.ray.ray_pyembree import RayMeshIntersector; ray = RayMeshIntersector(mesh)
except Exception: ray = mesh.ray
loc, _, _ = ray.intersects_location(np.repeat(C2W[None, :3, 3], len(d), 0), d, multiple_hits=False)
np.save(out / 'decor_points.npy', loc)
spec = dict(points=str(out / 'decor_points.npy'), plane_tol_m=.04, margin_m=.15, max_luma=.6, source='detect_scene_distractors.py', detections=dets)
(out / 'decor_recolor.json').write_text(json.dumps(spec, indent=1))
(out / 'decor_detections.json').write_text(json.dumps(dict(found=len(dets), detections=dets, points=len(loc)), indent=1))
first = sorted(rd.glob('frame_*__reference.png'))[0]; im = Image.open(first).convert('RGB'); dr = ImageDraw.Draw(im)
for e in dets: dr.rectangle(e['box'], outline=(255, 0, 0), width=4); dr.text((e['box'][0] + 4, e['box'][1] + 4), f"{e['frame'][6:10]} {e['conf']:.2f}", fill=(255, 0, 0))
im.save(out / 'decor_detections.jpg', quality=88)
print('DECOR_FOUND', len(dets), 'boxes,', len(loc), 'scan points')
