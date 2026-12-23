"""Generic Path A setup for one hypothesis. Writes <out>/audit_config.json for verify_video_contact_reuse.py.
    python -m hsi.video_chain.setup_path_a <hypothesis dir> <contacts dir> <out dir>
Inputs come from the case itself: keyframe_renders/optimized (old-pose references + camera + masks),
<contacts dir>/contacts_source.json (draft contacts = old hypotheses), video_gen/gvhmr_astra*/calib
(keyframe <-> video matching), scene_full/<example>_full_crop.ply (unsimplified optimization crop).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--gvhmr-dir', type=Path)
parser.add_argument('--review-mode', choices=['keyframe_first_v1','legacy'], default='keyframe_first_v1')
options = parser.parse_args(sys.argv[4:])
h, cdir, out = map(lambda p: Path(p).resolve(), sys.argv[1:4])
from hsi.video_gen.camera_policy import require_static_camera, POLICY as CAMERA_POLICY
camera_check = require_static_camera(h)
out.mkdir(parents=True, exist_ok=True)
scene_assets = json.loads((cdir / 'config.json').read_text()).get('scene_assets') if (cdir / 'config.json').exists() else None  # completed slabs, also for contact targets
run = h.parents[3]; ex = json.loads((h / 'run_config.json').read_text())['example']
K = h / 'keyframe_renders' / 'optimized'
cands = sorted([d for d in (h / 'video_gen').glob('gvhmr_astra*') if (d / 'calib' / 'keyframe_calib.json').exists()], key=lambda d: d.stat().st_mtime)
if options.gvhmr_dir: cands = [options.gvhmr_dir.resolve()]
assert cands and (cands[-1]/'calib/keyframe_calib.json').exists(), 'run run_gvhmr.sh first or pass an explicit calibrated --gvhmr-dir'
g = cands[-1]
# verify_video_contact_reuse reads <old_branch>/renders/<variant>/frame_KKKK__reference.png
shim = out / 'old_branch'; (shim / 'renders').mkdir(parents=True, exist_ok=True)
if not (shim / 'renders' / 'optimized').exists(): (shim / 'renders' / 'optimized').symlink_to(K)
# human ROI = union of the keyframe body masks + 15% margin (replaces the per-case hard-coded crop)
ms = [np.array(Image.open(p).convert('L')) > 127 for p in sorted(K.glob('frame_*__reference_mask.png'))]
u = np.any(ms, 0); ys, xs = np.where(u); H, W = u.shape
mx, my = .15 * (xs.max() - xs.min()), .15 * (ys.max() - ys.min())
crop = [int(max(0, xs.min() - mx)), int(max(0, ys.min() - my)), int(min(W, xs.max() + mx)), int(min(H, ys.max() + my))]
# Airborne keyframes: a keyframe whose draft frame has no contact (running flight, jump) is represented by the nearest draft frame WITH a
# support contact (within +-6 frames). Its draft contacts are copied onto the keyframe in a chain-local contacts dir, and the proposed video
# frame is shifted by the same draft-time offset.
matching = g / 'calib' / 'keyframe_calib.json'; subs = {}
src = json.loads((cdir / 'contacts_source.json').read_text()); byf = {f['frame']: f for f in src['frames']}
calib = json.loads(matching.read_text()); T = calib['n_video_frames']; N = max(byf)
for i, k in enumerate(calib['keyframes'] if options.review_mode == 'legacy' else []):
    kf = k['keyframe']
    if byf.get(kf, {}).get('contacts'): continue
    cand = [f for d in range(1, 7) for f in (kf + d, kf - d) if byf.get(f, {}).get('contacts')]
    if not cand: continue
    sub = cand[0]; lo = calib['keyframes'][i - 1]['video_frame'] + 1 if i else 0; hi = calib['keyframes'][i + 1]['video_frame'] - 1 if i + 1 < len(calib['keyframes']) else T - 1
    nv = int(np.clip(k['video_frame'] + round((sub - kf) * (T - 1) / max(N - 1, 1)), lo, hi))
    subs[kf] = dict(support_frame=sub, video_frame_before=k['video_frame'], video_frame=nv); k['video_frame'] = nv
if subs:
    local = out / 'contacts_local'; local.mkdir(exist_ok=True)
    for f in cdir.iterdir():
        if f.name not in ('contacts_source.json', 'full_contacts.json') and not (local / f.name).exists(): (local / f.name).symlink_to(f)
    for kf, v in subs.items():
        byf[kf]['contacts'] = json.loads(json.dumps(byf[v['support_frame']]['contacts'])); byf[kf]['support_substitute_from'] = v['support_frame']
    (local / 'contacts_source.json').write_text(json.dumps(src, indent=1))
    full = json.loads((cdir / 'full_contacts.json').read_text())
    full['records'] += [dict(r, draft_frame=kf, support_substitute_from=v['support_frame']) for kf, v in subs.items() for r in full['records'] if r['draft_frame'] == v['support_frame']]
    (local / 'full_contacts.json').write_text(json.dumps(full, indent=1))
    calib['airborne_keyframe_substitutions'] = subs; matching = out / 'matching.json'; matching.write_text(json.dumps(calib, indent=1))
    cdir = local; print('AIRBORNE_KEYFRAMES', subs)
if options.review_mode == 'keyframe_first_v1':
    from hsi.keyframe_first_contact_review import complete_reference_bank
    selection = json.loads((h / 'keyframe_selection.json').read_text())
    selected = {int(x['frame']) for x in selection} if isinstance(selection, list) else set(selection['selected_frames'])
    rendered = {int(p.name.split('__')[0].split('_')[-1]) for p in K.glob('frame_*__reference.png')}
    expanded = complete_reference_bank(calib, selected & rendered & set(byf))
    if len(expanded['keyframes']) != len(calib['keyframes']):
        matching = out / 'reference_bank_matching.json'; matching.write_text(json.dumps(expanded, indent=2))
# every chain works on its own snapshot of the example crop, taken here
_shared_crop = run / 'scene_full' / f'{ex}_full_crop.ply'; _snap = out / 'scene_full_crop.ply'
if _shared_crop.exists() and not _snap.exists():
    import shutil
    shutil.copy2(_shared_crop, _snap)
    if _shared_crop.with_suffix('.json').exists(): shutil.copy2(_shared_crop.with_suffix('.json'), _snap.with_suffix('.json'))
cfg = dict(camera_policy=CAMERA_POLICY, camera_report=str(h / 'video_gen/reframe.json'), review_mode=options.review_mode, retain_video_endpoints=options.review_mode == 'keyframe_first_v1', example=ex, variant='optimized', output_dir=str(out / 'video_audit'), video=str(g / '0_input_video.mp4'),
           old_branch=str(shim), source_contact_file=str(cdir / 'contacts_source.json'), matching_file=str(matching), airborne_keyframe_substitutions=subs,
           camera=str(K / 'camera.json'), scene_mesh=str(_snap if _snap.exists() else _shared_crop), gvhmr_dir=str(g),
           source_video=json.loads((g / 'gvhmr_camera.json').read_text())['video'], crop=crop,
           hypothesis_dir=str(h), contacts_dir=str(cdir), scene_assets=scene_assets)
(out / 'video_audit').mkdir(exist_ok=True)
(out / 'audit_config.json').write_text(json.dumps(cfg, indent=2) + '\n')
print('PATH_A_CONFIG', out / 'audit_config.json', 'gvhmr', g.name, 'crop', crop)
