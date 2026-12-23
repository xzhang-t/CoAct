#!/usr/bin/env python3
"""GVHMR astra workflow — Step 3: silhouette gate against EVERY astra keyframe
mask, in one process.

For each `frame_NNNN__<view>_mask.png` in the keyframe dir the GVHMR SMPL body
is rendered at the matching video frame (default --frame_map search: best-matching frame per keyframe in
keyframe order; or the flf/native maps of gvhmr_astra_camera.map_keyframes_to_video)
and compared to the mask on the GVHMR canvas:

    iou = |g∩r|/|g∪r|   ios = |g∩r|/min(|g|,|r|)   recall_g = |g∩r|/|g|   recall_r = |g∩r|/|r|

Per-keyframe PASS = metric > threshold (default IoS > 80, as in gvhmr_eval_mask.py).
The gate verdict combines them with --gate: `all` (default — every keyframe must
pass), `majority`, or `any`. Exit 0 = PASS, 3 = FAIL (the workflow then runs Step 4
on the WORST keyframe, which the summary names).

Why all keyframes: one astra keyframe is one pose of the whole motion; a body that
matches at frame 0 and drifts onto a distractor later is still a failed recovery.

Outputs (in --gvhmr_dir unless overridden):
    step3_gate.json         summary + per-keyframe stats + the keyframe→video-frame map
    step3_overlays/kfNNNN_vfMMMM.png   the matched VIDEO frame with the GVHMR silhouette
                            (orange, translucent) and the mask outline (blue)

Run in the `gvhmr` env (pytorch3d renderer + SMPL-X body model).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gvhmr_astra_camera import list_keyframes, map_keyframes_to_video  # noqa: E402
# NOTE: importing gvhmr_eval_mask chdir's into GVHMR_ROOT; use _abs for user paths.
from gvhmr_eval_mask import overlap_stats, _abs  # noqa: E402

import torch  # noqa: E402
from hmr4d.utils.smplx_utils import make_smplx  # noqa: E402
from hmr4d.utils.vis.renderer import Renderer  # noqa: E402


class GvhmrSilhouettes:
    """Load the GVHMR result + body model ONCE and render silhouettes per frame."""

    def __init__(self, gvhmr_dir: Path):
        self.pred = torch.load(Path(gvhmr_dir) / 'hmr4d_results.pt', map_location='cuda')
        self.params = self.pred['smpl_params_incam']
        self.n = int(self.params['body_pose'].shape[0])
        self.smplx = make_smplx('supermotion').cuda()
        self.smplx2smpl = torch.load('hmr4d/utils/body_model/smplx2smpl_sparse.pt').cuda()
        faces = make_smplx('smpl').faces
        K = self.pred['K_fullimg'][0].cuda()
        self.W = int(round(float(K[0, 2]) * 2))
        self.H = int(round(float(K[1, 2]) * 2))
        self.renderer = Renderer(self.W, self.H, device='cuda', faces=faces, K=K)
        self.black = np.zeros((self.H, self.W, 3), np.uint8)

    @torch.no_grad()
    def mask(self, frame: int) -> np.ndarray:
        assert 0 <= frame < self.n, f'frame {frame} out of range [0,{self.n})'
        one = {k: v[frame:frame + 1].cuda() for k, v in self.params.items()}
        verts = torch.matmul(self.smplx2smpl, self.smplx(**one).vertices[0])
        img = self.renderer.render_mesh(verts.cuda(), self.black, [1.0, 1.0, 1.0])
        return img.sum(axis=2) > 10


def monotone_best(score, min_gap=1):
    """Strictly increasing frame per keyframe (gap >= min_gap) maximising the summed score."""
    K, F = score.shape
    best = np.full((K, F), -np.inf); arg = np.zeros((K, F), int)
    best[0] = score[0]
    for i in range(1, K):
        run, run_arg = -np.inf, -1
        for f in range(F):
            j = f - min_gap
            if j >= 0 and best[i - 1, j] > run:
                run, run_arg = best[i - 1, j], j
            if run_arg >= 0:
                best[i, f] = run + score[i, f]; arg[i, f] = run_arg
    f = int(np.argmax(best[-1])); out = [f]
    for i in range(K - 1, 0, -1):
        f = int(arg[i, f]); out.append(f)
    return out[::-1]


def _centroid(mask):
    ys, xs = np.where(mask)
    return [float(xs.mean()), float(ys.mean())] if len(xs) else None


def video_frame(video_path, idx):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def overlay(img, mask_g, mask_r, label, out_path):
    """Video frame + GVHMR silhouette (orange, translucent) + mask outline (blue)."""
    H, W = mask_g.shape
    if img is None:
        img = np.zeros((H, W, 3), np.uint8)
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    vis = img.copy()
    orange = np.array([0, 110, 255], np.uint8)          # BGR
    vis[mask_g] = (0.45 * vis[mask_g] + 0.55 * orange).astype(np.uint8)
    cnts, _ = cv2.findContours(mask_r.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (255, 120, 0), 2)
    cv2.rectangle(vis, (0, 0), (min(W, 760), 28), (0, 0, 0), -1)
    cv2.putText(vis, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)
    cv2.putText(vis, 'orange = GVHMR body   blue outline = provided mask', (6, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), vis)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gvhmr_dir', required=True, help='GVHMR out_dir (has hmr4d_results.pt).')
    p.add_argument('--keyframe_dir', required=True, help='dir with *_mask.png (+ camera.json)')
    p.add_argument('--view', default=None)
    p.add_argument('--frame_map', default='search', choices=['search', 'flf', 'native'],
                   help='search (default): score every video frame against every keyframe mask '
                        'and pick the best frame per keyframe, in keyframe order (DP). For '
                        'Ref2VA-style videos where the keyframes guide stages, not timing.')
    p.add_argument('--min_gap', type=int, default=1,
                   help='search: minimum video-frame gap between consecutive keyframes.')
    p.add_argument('--draft_frames', type=int, default=None,
                   help='native map: length of the rendered draft (default max frame number).')
    p.add_argument('--eval_frames', type=int, nargs='+', default=None,
                   help='Explicit video frame per keyframe (overrides --frame_map).')
    p.add_argument('--threshold', type=float, default=80.0)
    p.add_argument('--metric', default='ios', choices=['iou', 'ios', 'recall_g', 'recall_s'])
    p.add_argument('--gate', default='all', choices=['all', 'majority', 'any'])
    p.add_argument('--json', default=None, help='Default <gvhmr_dir>/step3_gate.json')
    p.add_argument('--overlay_dir', default=None, help='Default <gvhmr_dir>/step3_overlays')
    p.add_argument('--no_overlays', action='store_true')
    a = p.parse_args()

    gvhmr_dir = _abs(a.gvhmr_dir)
    keyframe_dir = _abs(a.keyframe_dir)
    out_json = _abs(a.json) if a.json else gvhmr_dir / 'step3_gate.json'
    overlay_dir = _abs(a.overlay_dir) if a.overlay_dir else gvhmr_dir / 'step3_overlays'

    view, kfs = list_keyframes(keyframe_dir, a.view)
    kfs = [k for k in kfs if k['mask']]
    if not kfs:
        raise SystemExit(f'no *_mask.png for view {view!r} in {keyframe_dir}')

    g = GvhmrSilhouettes(gvhmr_dir)
    refs = []
    for k in kfs:
        ref = cv2.imread(k['mask'], cv2.IMREAD_GRAYSCALE)
        if ref is None:
            raise SystemExit(f'cannot read mask {k["mask"]}')
        refs.append(cv2.resize((ref > 127).astype(np.uint8), (g.W, g.H),
                               interpolation=cv2.INTER_NEAREST).astype(bool))
    score_matrix = None
    if a.frame_map == 'search' and not a.eval_frames:
        score_matrix = np.zeros((len(kfs), g.n))
        for f in range(g.n):
            mg = g.mask(f)
            for i, mr in enumerate(refs):
                score_matrix[i, f] = overlap_stats(mg, mr)[a.metric]
        vidx = monotone_best(score_matrix, a.min_gap)
        src = f'search over {g.n} video frames (best {a.metric}, keyframe order, gap>={a.min_gap})'
    else:
        vidx = map_keyframes_to_video([k['frame'] for k in kfs], g.n, a.frame_map,
                                      a.draft_frames, a.eval_frames)
        src = ('explicit --eval_frames' if a.eval_frames else
               f'{a.frame_map} map over {g.n} video frames')
    print(f'[step 3] {len(kfs)} keyframes ({view}) -> video frames {vidx}  [{src}]')
    if not a.no_overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for k, vf, mask_r in zip(kfs, vidx, refs):
        mask_g = g.mask(vf)
        st = overlap_stats(mask_g, mask_r)
        st.update(frame=k['frame'], video_frame=int(vf), mask=k['mask'],
                  metric=a.metric, value=float(st[a.metric]), threshold=float(a.threshold),
                  passed=bool(st[a.metric] > a.threshold),
                  centroid_gvhmr=_centroid(mask_g), centroid_ref=_centroid(mask_r))
        if not a.no_overlays:
            op = overlay_dir / f"kf{k['frame']:04d}_vf{vf:04d}.png"
            overlay(video_frame(gvhmr_dir / '0_input_video.mp4', vf), mask_g, mask_r,
                    f"kf {k['frame']:04d} -> video f{vf}   {a.metric}={st['value']:.1f}%  "
                    f"IoU={st['iou']:.1f}%   {'PASS' if st['passed'] else 'FAIL'}", op)
            st['overlay'] = str(op)
        rows.append(st)
        print(f"   kf {k['frame']:04d} -> f{vf:4d}  IoU={st['iou']:5.1f}%  IoS={st['ios']:5.1f}%  "
              f"recall_gvhmr={st['recall_g']:5.1f}%  recall_ref={st['recall_s']:5.1f}%  "
              f"-> {'PASS' if st['passed'] else 'FAIL'}")

    n_pass = sum(r['passed'] for r in rows)
    passed = {'all': n_pass == len(rows),
              'majority': n_pass * 2 > len(rows),
              'any': n_pass > 0}[a.gate]
    worst = min(rows, key=lambda r: r['value'])
    summary = dict(gvhmr_dir=str(gvhmr_dir), keyframe_dir=str(keyframe_dir), view=view,
                   n_video_frames=g.n, frame_map=('explicit' if a.eval_frames else a.frame_map),
                   draft_frames=a.draft_frames, metric=a.metric, threshold=float(a.threshold),
                   gate=a.gate, n_keyframes=len(rows), n_pass=int(n_pass), passed=bool(passed),
                   worst=dict(frame=worst['frame'], video_frame=worst['video_frame'],
                              value=worst['value'], mask=worst['mask']),
                   keyframes=rows)
    if score_matrix is not None:
        summary['search_best_unordered'] = [int(x) for x in score_matrix.argmax(1)]
        summary['search_scores'] = np.round(score_matrix, 2).tolist()
    out_json.write_text(json.dumps(summary, indent=2, default=float))
    print(f"[step 3] gate={a.gate}: {n_pass}/{len(rows)} keyframes pass "
          f"({a.metric} > {a.threshold:.0f}%)  ->  "
          f"{'PASS' if passed else 'FAIL -> go to step 4'}   "
          f"(worst kf {worst['frame']:04d}: {worst['value']:.1f}%)")
    print(f'[step 3] wrote {out_json}' + ('' if a.no_overlays else f'  overlays in {overlay_dir}'))
    sys.exit(0 if passed else 3)


if __name__ == '__main__':
    main()
