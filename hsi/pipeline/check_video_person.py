"""Is there a person in a generated Ref2VA video?
    gvhmr-python check_video_person.py <video_gen dir>
Samples N_FRAMES frames evenly, YOLOv8 (GVHMR checkpoint) person boxes with conf >= CONF and longer box
side >= MIN_H of the frame, on the frame and its 90/270-degree rotations (YOLO misses lying bodies upright). PASS when at least MIN_FRAC of the sampled frames have such a person.
Writes <dir>/person_check.json and prints PERSON_OK / PERSON_FAIL. (A white mannequin also counts as a
person here; only "no person" is checked.)"""
import hsi_paths
import json, os, sys
from pathlib import Path
import numpy as np, cv2
from ultralytics import YOLO
D = Path(sys.argv[1]); V = D / 'ref2va_silent.mp4'
N = int(os.environ.get('N_FRAMES', 16)); CONF = float(os.environ.get('CONF', .3)); MIN_H = float(os.environ.get('MIN_H', .15)); MIN_FRAC = float(os.environ.get('MIN_FRAC', .6))
cap = cv2.VideoCapture(str(V)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); idx = np.linspace(0, max(n - 1, 0), N).round().astype(int)
yolo = YOLO(hsi_paths.gvhmr_ckpt('yolo/yolov8x.pt')); rows = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, im = cap.read()
    if not ok: rows.append(dict(frame=int(i), read=False, person=False)); continue
    hs, cs = [], []
    for rot in [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
        img = im if rot is None else cv2.rotate(im, rot); b = yolo(img, classes=[0], conf=CONF, verbose=False)[0].boxes
        hs += [float(max((x2 - x1) / img.shape[1], (y2 - y1) / img.shape[0])) for x1, y1, x2, y2 in b.xyxy.cpu().numpy()]; cs += [round(float(c), 3) for c in b.conf.cpu().numpy()]
        if hs and max(hs) >= MIN_H: break
    rows.append(dict(frame=int(i), read=True, person=bool(hs and max(hs) >= MIN_H), max_box_h=max(hs) if hs else 0., confs=cs))
frac = float(np.mean([r['person'] for r in rows])) if rows else 0.
res = dict(video=str(V), frames=n, sampled=len(rows), person_fraction=frac, passed=frac >= MIN_FRAC, conf=CONF, min_box_h=MIN_H, min_fraction=MIN_FRAC, rows=rows)
(D / 'person_check.json').write_text(json.dumps(res, indent=1)); print('PERSON_OK' if res['passed'] else 'PERSON_FAIL', f'{frac:.2f}', V)
