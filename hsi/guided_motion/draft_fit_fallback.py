"""First-fit fallback.
run.py calls this after the first fit failed twice. It never stops the case:
  * the latent fit completed for this exact draft/selection (first_fit_status.json completed, case.json draft sha = the draft) and only the
    keyframe renders failed -> the fit is kept as is, nothing is written (renders stay missing, recorded);
  * otherwise every representative frame gets the DRAFT pose as its A/B/C input, written where the fit would be
    (vposer_fit/fit_NNNN/output_pose.npz, same keys minus the latent 'z', vertices rebuilt with the A/B/C adapter's SMPL-X so its 1e-5 m
    reconstruction check holds). A partial / stale vposer_fit/ is moved aside first.
vposer_fit/fallback.json records which frames are draft poses and why; prepare_keyframe_abc.py labels them pose_source='draft_fallback'.
    python hsi/guided_motion/draft_fit_fallback.py --folder <hypothesis dir> (compute node, gvhmr env)"""
import hsi_paths
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch, smplx
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'hsi'))
from hsi.ik_pose_math import PATCHES

MODEL = Path(hsi_paths.smplx('male'))   # = run_keyframe_abc.sh --model / --gender male (the draft A/B/C body)


def read(p): return json.loads(Path(p).read_text())


def fit_complete(b, sha, frames):
    try:
        st, case = read(b / 'first_fit_status.json'), read(b / 'case.json')
        return st.get('status') == 'completed' and st.get('frames') == len(frames) and case['provenance']['draft_sha256'] == sha and \
            all((b / 'vposer_fit' / f'fit_{f:04d}' / 'output_pose.npz').exists() for f in frames)
    except (OSError, ValueError, KeyError): return False


def main(b):
    cfg = read(b / 'run_config.json'); scene = b / 'draft' / cfg['example']
    sha = hashlib.sha256((scene / 'planned_motion.npz').read_bytes()).hexdigest()
    sel = read(b / 'draft_review_selection.json'); assert sel['draft_sha256'] == sha, 'Reviewed draft changed'
    frames = [e['frame'] for e in sel['events']]
    errors = {p.name: read(p) for p in sorted(b.glob('first_fit_error*.json'))}
    if fit_complete(b, sha, frames):
        rec = dict(version='first_fit_fallback_v1', time=time.strftime('%Y-%m-%d %H:%M:%S'), draft_sha256=sha, frames=[], fit_kept=frames,
                   reason='The latent fit completed for this draft; only the keyframe renders failed twice. The fit is used; renders are missing.', errors=errors)
        (b / 'vposer_fit' / 'fallback.json').write_text(json.dumps(rec, indent=1) + '\n'); print('FIRST_FIT_FALLBACK fit kept, renders missing', flush=True); return
    if (b / 'vposer_fit').exists(): (b / 'vposer_fit').rename(b / f'vposer_fit_incomplete_{time.strftime("%m%d_%H%M%S")}')
    data = np.load(scene / 'planned_motion.npz')
    model = smplx.SMPLX(str(MODEL), gender='male', ext='npz', use_pca=False, flat_hand_mean=True, num_betas=10, num_expression_coeffs=10, use_face_contour=False).eval()
    patches = {k: v for k, v in PATCHES.items() if k != 'right_index_tip'}
    for f in frames:
        i = f - 1; local = data['local_rotations'][i]; root = data['global_rotations'][i]; J = data['rest_joints']; world = data['world_joints'][i]
        p = dict(body_pose=Rotation.from_matrix(local[1:22]).as_rotvec().reshape(1, 63), global_orient=Rotation.from_matrix(root).as_rotvec()[None],
                 transl=(world[0] - J[0])[None], left_hand_pose=Rotation.from_matrix(local[25:40]).as_rotvec().reshape(1, 45),
                 right_hand_pose=Rotation.from_matrix(local[40:55]).as_rotvec().reshape(1, 45), betas=np.zeros((1, 10)), expression=np.zeros((1, 10)),
                 jaw_pose=np.zeros((1, 3)), leye_pose=np.zeros((1, 3)), reye_pose=np.zeros((1, 3)))
        p = {k: np.asarray(v, np.float32) for k, v in p.items()}
        with torch.no_grad(): o = model(**{k: torch.from_numpy(v) for k, v in p.items()})
        V = o.vertices[0].numpy(); Jt = o.joints.numpy()
        names = np.array(['pelvis'] + list(patches)); tgt = np.array([world[0]] + [data['vertices_world'][i][ids].mean(0) for ids in patches.values()], np.float32)
        pred = np.array([Jt[0, 0]] + [V[ids].mean(0) for ids in patches.values()], np.float32)
        d = b / 'vposer_fit' / f'fit_{f:04d}'; d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / 'output_pose.npz', **p, vertices=V, faces=model.faces.astype(np.int64), joints=Jt, target_names=names,
                            target_positions=tgt, predicted_positions=pred, gender=np.asarray('male'), pose_source=np.asarray('draft_fallback'))
        print(f'FALLBACK draft pose frame {f}: draft-vs-rebuilt vertices {float(np.abs(V - data["vertices_world"][i]).max()) * 100:.2f} cm', flush=True)
    rec = dict(version='first_fit_fallback_v1', time=time.strftime('%Y-%m-%d %H:%M:%S'), draft_sha256=sha, frames=frames, fit_kept=[],
               reason='The first VPoser fit failed twice; the draft poses (rebuilt with the A/B/C SMPL-X male model, draft fingers) are the A/B/C input.',
               errors=errors)
    (b / 'vposer_fit' / 'fallback.json').write_text(json.dumps(rec, indent=1) + '\n')
    print('FIRST_FIT_FALLBACK draft poses', frames, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--folder', type=Path, required=True); main(p.parse_args().folder.resolve())
