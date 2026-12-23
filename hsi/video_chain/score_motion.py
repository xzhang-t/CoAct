"""Motion scores of a video chain: GEO/100 = max(0, 50 * (1 - weighted penetration / crossing rate) + contact % / 2 - external-support
penalty) (hsi/motion_score/score.py), for the motions gvhmr (as placed, before keyframe corrections), fit and refined.
Scene = the motion fit's collision scene, contacts = video_audit/contact_decisions.json. Writes <chain>/motion_fit/scores.json.
    python -m hsi.video_chain.score_motion <chain dir>      (gvhmr env, GPU)
"""
import hsi_paths
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'hsi'), str(ROOT / 'align3d')]
from motion_score.common import read, dump
from motion_score.score import Scorer, SETTINGS


class VideoMotionCase:
    """The attributes motion_score.score.Scorer reads, for a video chain dir."""
    def __init__(self, chain):
        self.chain = Path(chain).resolve(); cfg = read(self.chain / 'audit_config.json'); M = self.chain / 'motion_fit'
        self.model_path, self.gender = str(Path(hsi_paths.smplx('neutral'))), 'neutral'
        self.scene_mesh, self.scene_sdf = str(M / 'scene_static.ply'), str(M / 'sdf/scene_sdf.npz')
        self.hypothesis = Path(cfg['hypothesis_dir']); self.patches = self.hypothesis / 'anatomical_patch_definitions.json'
        act = self.hypothesis / 'draft' / cfg['example'] / 'action.txt'; self.action = act.read_text().strip() if act.exists() else ''
        self.fps = 30.; self.scene_assets = cfg.get('scene_assets')   # pedals for the moving-contact score (motion_score/score.py)

    def episodes(self): return read(self.chain / 'video_audit/contact_decisions.json')


def main(a):
    case = VideoMotionCase(a.chain); M = case.chain / 'motion_fit'
    fit = np.load(M / 'motion_fit.npz')
    np.savez(M / 'motion_gvhmr.npz', **{k: fit['base_' + k] for k in ('transl', 'global_orient', 'body_pose', 'verts_world')})  # GVHMR before keyframe corrections
    mot = {'gvhmr': M / 'motion_gvhmr.npz', 'fit': M / 'motion_fit.npz', 'refined': M / 'motion_refined.npz'}; mot = {k: v for k, v in mot.items() if v.exists()}
    sc = Scorer(case, a.support_region_allow_cm, unified=a.unified or None); out = dict(chain=str(case.chain), prompt=case.action, settings=dict(SETTINGS, **({'support_region_allow_cm': sc.region_cm} if sc.region_cm > 0 else {})), scores={})
    if getattr(a, 'variants', None): mot = {k:p for k,p in mot.items() if k in a.variants}
    for k, p in mot.items():
        sc.crank = None; s, _ = sc.score(p); out['scores'][k] = s
        if sc.crank:  # crank angle read off this motion (moving contacts)
            s['crank'] = {g: dict(rpm=round(x['rpm'], 1), direction=x['direction'], theta_first_last_deg=[round(float(x['theta_deg'][0]), 1), round(float(x['theta_deg'][-1]), 1)],
                                  last10_increase_deg=round(float(x['theta_deg'][-1] - x['theta_deg'][-11]), 1)) for g, x in sc.crank.items()}
        print(f"GEO {k}: {s['geo_100']} (collision >2cm {s['collision_frames_over_2cm_pct']}% worst {s['collision_worst_cm']} cm, contact {s['contact_pct']}%)", flush=True)
    # the unified metric is the default (env ABC_UNIFIED_METRIC, default 1) -> scores.json; an explicit --unified keeps writing
    # scores_unified.json (side-by-side comparisons); ABC_UNIFIED_METRIC=0 -> the legacy metric in scores.json.
    name = 'scores_unified.json' if a.unified else 'scores.json'
    output = Path(a.output) if getattr(a, 'output', None) else M / name
    dump(output, out); print('SCORES', output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('chain')
    p.add_argument('--output', help='Separate score report; preserve historical reports')
    p.add_argument('--variants', nargs='+', choices=['gvhmr','fit','refined'])
    p.add_argument('--support-region-allow-cm', type=float, default=None, help='seated body-region allowance (cm); default env SUPPORT_REGION_ALLOW_CM, else off')
    p.add_argument('--unified', action='store_true', help='unified metric (pose_metric.py / abc_config.json); output scores_unified.json'); main(p.parse_args())
