"""Evidence for the video keyframe repair author. Used by keyframe_repair.agents.author for a VideoCase; no model calls.

  video_sheet(case, out) the video around the keyframe (vf-12 .. vf+12, every 4 frames, person crop) with the GVHMR motion of the chain drawn on
                          every frame (green skeleton: the B-aligned motion when the chain has one, else the base motion), the keyframe's contact
                          targets (yellow dots, labelled) and, on the keyframe itself, the failed optimized pose (magenta) -> one JPEG.
  problems(case, d0) the failed pose's main problems as short sentences, from the repair's own diagnosis: which limb is how deep inside
                          which object (deepest scene point -> nearest planner sample), which bone passes through which object, contacts
                          outside tolerance, targets far from where the video (GVHMR) puts the limb, joints the optimization moved far from
                          the GVHMR pose, self collision."""
import hsi_paths
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
SMPL_J = [16, 17, 18, 19, 20, 21, 4, 5, 7, 8, 1, 2]; BONES = [(0, 2), (2, 4), (1, 3), (3, 5), (10, 6), (6, 8), (11, 7), (7, 9), (0, 1), (10, 11), (0, 10), (1, 11)]
JN = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
      'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist']


def jl(p): return json.loads(Path(p).read_text())


def _jr():
    return np.load(Path(hsi_paths.smplx('neutral')), allow_pickle=True)['J_regressor'][:22]


def chain_motion(O):
    """Scene-world GVHMR motion of the chain (verts): B-aligned > base_motion > motion_fit base."""
    for p in (O / 'align_B/motion_B.npz', O / 'base_motion/motion.npz', O / 'motion_fit/motion_fit.npz'):
        if p.exists(): return np.load(p)['base_verts_world'], p.parent.name
    return None, None


def _samples(case):
    from hsi.video_chain.geometry_contact_proposals import author_samples
    s = author_samples(case.hypothesis); return np.stack([x['world'] for x in s]), [x.get('object_id') or x.get('object') or '?' for x in s]


def _label(pt, S):
    if S is None: return ''
    W, ids = S; i = int(np.argmin(np.linalg.norm(W - np.asarray(pt, float), axis=1))); return ids[i]


def problems(case, d0):
    O = case.stage; out = []
    try: S = _samples(case)
    except Exception: S = None
    u = d0.get('unified') or {}
    # penetration: limb depth beyond allowance (gate) + where the deepest scene point is
    by = d0.get('scene_in_body_by_part') or {}
    for part, x in sorted(by.items(), key=lambda kv: -kv[1].get('max_cm', 0)):
        if x.get('max_cm', 0) < 3: continue
        obj = _label(x['deepest_scene_point'], S)
        out.append(f"{part.replace('_', ' ')} is {x['max_cm']} cm inside the scene ({x.get('points')} scan points){' -- inside ' + obj if obj else ''}, deepest point {[round(v, 2) for v in x['deepest_scene_point']]}")
    seen = set()
    for c in u.get('limb_crossings') or []:
        k = (c['limb'], c['bone'])
        if k in seen: continue
        seen.add(k); obj = _label(c['point'], S)
        out.append(f"{c['limb'].replace('_', ' ')} {c['bone']} passes THROUGH a surface{' of ' + obj if obj else ''} at {[round(v, 2) for v in c['point']]} ({c['at_cm']} of {c['length_cm']} cm along the bone)")
    # contacts outside tolerance
    for c in u.get('contacts') or []:
        if not c.get('passed', True):
            out.append(f"{c['feature']} contact NOT met: normal gap {c.get('normal_gap_cm')} cm (tol {c.get('normal_tol_cm')}), tangential {c.get('tangential_cm')} cm (tol {c.get('tangential_tol_cm')})")
    # targets far from the video: GVHMR (A/B/C input) patch vs target
    try:
        V0 = np.load(case.kf / 'aligned_input.npz', allow_pickle=True)['verts_world'][0]
        for c in jl(case.contacts_path)['contacts']:
            t = c.get('target_position_world') or c.get('target_world'); ids = (c.get('body_patch') or {}).get('vertices')
            if t is None or not ids: continue
            d = float(np.linalg.norm(V0[ids].mean(0) - np.asarray(t, float))) * 100
            if d > 8:
                conf = (c.get('confidence') or {}); out.append(f"{c['body_part']} target is {d:.0f} cm from where the VIDEO (GVHMR) has the {c['body_part'].replace('_', ' ')} "
                                                               f"(target source {conf.get('position')}, agent confidence {conf.get('agent')}): reaching it drags the body away from the video -- check the target against the frames")
    except Exception as e: out.append(f'(video-vs-target check unavailable: {type(e).__name__})')
    # joints moved far from the GVHMR pose by the failed optimization
    try:
        Jr = _jr(); Jsel = Jr @ np.load(case.selected, allow_pickle=True)['verts_world'][0]; J0 = Jr @ V0
        mv = sorted(((float(np.linalg.norm(Jsel[i] - J0[i])) * 100, JN[i]) for i in range(22)), reverse=True)
        far = [f'{n} {d:.0f} cm' for d, n in mv if d > 15]
        if far: out.append('the failed optimization moved these joints far from the GVHMR (video) pose: ' + ', '.join(far[:8]))
    except Exception: pass
    for f in (u.get('gate') or {}).get('failures', []):
        if f.startswith('self collision'): out.append(f)
    return out


def video_sheet(case, out, half=12, step=4):
    from PIL import Image, ImageDraw, ImageFont
    O = case.stage; cfg = jl(O / 'audit_config.json'); A = Path(cfg['output_dir']); crop = cfg.get('crop')
    cam = jl(O / 'video_audit/camera.json'); W = np.asarray(cam['world_to_camera_opencv'], float); K = np.asarray(cam['K'], float)
    uv = lambda P: (lambda q: q[..., :2] / q[..., 2:])((np.asarray(P, float) @ W[:3, :3].T + W[:3, 3]) @ K.T)
    M, src = chain_motion(O); Jr = _jr(); T = len(M) if M is not None else 0
    frames = [f for f in range(case.frame - half, case.frame + half + 1, step) if 0 <= f < max(T, case.frame + 1) and (A / f'frames/vf_{f:04d}.png').exists()]
    tg = [(c['body_part'], c.get('target_position_world') or c.get('target_world')) for c in jl(case.contacts_path)['contacts']]
    Jsel = Jr @ np.load(case.selected, allow_pickle=True)['verts_world'][0]
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 14); tiles = []
    for f in frames:
        im = Image.open(A / f'frames/vf_{f:04d}.png').convert('RGB'); d = ImageDraw.Draw(im)
        sk = [(uv(Jr @ M[f])[SMPL_J], (34, 197, 94))] if M is not None and f < T else []
        if f == case.frame: sk.append((uv(Jsel)[SMPL_J], (217, 70, 239)))
        for J, col in sk:
            for a, b in BONES: d.line([tuple(J[a]), tuple(J[b])], fill=col, width=3)
        if f == case.frame:
            for name, t in tg:
                if t is None: continue
                p = uv(np.asarray(t, float)[None])[0]; d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], outline=(255, 210, 0), width=3)
                d.text((p[0] + 8, p[1] - 8), name.replace('_surface', ''), fill=(255, 210, 0), font=font)
        if crop: im = im.crop(tuple(crop))
        d = ImageDraw.Draw(im); d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
        d.text((4, 3), f'vf{f}' + (' KEYFRAME  magenta=failed  yellow=targets' if f == case.frame else '  green = GVHMR (video)'), fill='white', font=font)
        tiles.append(im)
    if not tiles: return None
    cols = 4; w, h = tiles[0].size; sheet = Image.new('RGB', (cols * w, ((len(tiles) + cols - 1) // cols) * h), (16, 24, 32))
    for i, t in enumerate(tiles): sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    sheet.thumbnail((2000, 2000)); Path(out).parent.mkdir(parents=True, exist_ok=True); sheet.save(out, quality=88)
    return Path(out)


def author_context(case, d0, folder):
    """(prompt text, [image]) for the repair author."""
    img = None
    try: img = video_sheet(case, Path(folder).parent / 'video_gvhmr_sheet.jpg')
    except Exception as e: (Path(folder).parent / 'video_gvhmr_sheet_error.txt').write_text(f'{type(e).__name__}: {e}')
    probs = problems(case, d0)
    txt = ('\nVIDEO + GVHMR: ' + ('image 2 is the video around this keyframe (every 4 frames, vf' + f'{case.frame - 12}..vf{case.frame + 12}) with the GVHMR '
           'motion (green skeleton) the keyframe came from, the failed pose (magenta) and the contact targets (yellow) on the keyframe frame. Use it for '
           'what the person really does (which limbs are on what, which are free, how the body moves into and out of this pose); the evidence '
           'sheets of the failed pose follow it.' if img else 'no video sheet (see video_gvhmr_sheet_error.txt).')
           + '\nMAIN PROBLEMS OF THE FAILED POSE (from its diagnosis):\n' + '\n'.join(f'- {p}' for p in probs) + '\n')
    return txt, ([img] if img else [])
