"""Gross plan-lock violation of a generated video.
    python -m hsi.video_chain.check_plan_locks <chain dir> [--out json] (gvhmr env, compute node)
Gross = the VIDEO itself shows another hypothesis:
  forbidden the review (pre-lock contact decisions) reports an episode on a forbidden pair overlapping the pair's frames for >= MIN_FRAMES
             frames, or the GVHMR body of the video (motion_fit base_verts_world: before keyframe corrections) has the object part >=
             GROSS_DEPTH_M inside the forbidden body region in >= GROSS_SHARE of the pair's frames (localized object parts only);
  fixed a fixed plan contact with no review episode and no kept keyframe contact while its plan phases are in the video.
Writes <chain>/plan_lock_check.json {gross, reasons, forbidden: [...], fixed: [...]}; no labels / PLAN_CONTACT_LOCKS=0: gross false."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / 'hsi'), str(ROOT / 'align3d')]
import plan_locks as pl
MIN_FRAMES, GROSS_DEPTH_M, GROSS_SHARE = 10, .05, .30


def check(chain):
    O = Path(chain).resolve(); cfg = json.loads((O / 'audit_config.json').read_text()); L = pl.chain_locks(O)
    out = dict(chain=str(O), gross=False, reasons=[], forbidden=[], fixed=[], thresholds=dict(min_frames=MIN_FRAMES, gross_depth_m=GROSS_DEPTH_M, gross_share=GROSS_SHARE))
    if L is None: out['note'] = 'no plan lock labels (or PLAN_CONTACT_LOCKS=0)'; return out
    A = O / 'video_audit'; pre = A / 'contact_decisions_prelock.json'; dec = json.loads((pre if pre.exists() else A / 'contact_decisions.json').read_text())
    if 'plan_locks' in dec:   # applied without a prelock copy: the dropped episodes are what the review reported
        dec = dict(dec, contact_episodes=dec['contact_episodes'] + dec.get('dropped_forbidden_episodes', []))
    PA = dec.get('phase_alignment', []); mf = O / 'motion_fit/motion_fit.npz'; G = np.load(mf) if mf.exists() else None
    n = len(G['base_verts_world']) if G is not None else None
    for f in L['forbidden'] if pl.forbidden_enabled() else []:
        iv = pl.video_intervals(f['phases'], PA, n); frames = [q for a, b in iv for q in range(a, b + 1)]; r = dict(id=f['id'], intervals=iv, frames=len(frames))
        eps = [e for e in dec.get('contact_episodes', []) if pl.match_forbidden(f, e.get('feature'), e.get('surface_id'))]
        ov = sum(max(0, min(b, e['active_interval'][1]) - max(a, e['active_interval'][0]) + 1) for e in eps for a, b in iv)
        r['review_episodes'] = [(e['id'], e['feature'], e['surface_id'], e['active_interval']) for e in eps]; r['review_overlap_frames'] = ov
        if ov >= MIN_FRAMES: out['reasons'].append(f"video review reports {f['body_parts']} on {f.get('surface_ids')} for {ov} frames of the forbidden phases ({f['id']})")
        loc, _ = pl.localizers(f, dec, O, cfg.get('hypothesis_dir'))
        if G is not None and len(loc) and frames:
            import trimesh
            S = trimesh.load(O / 'motion_fit/scene_static.ply', process=False); P = np.asarray(S.vertices)[pl.object_points(S.vertices, loc, cap=3000)]
            vm = pl.body_mask(f['body_parts'], G['base_verts_world'].shape[1]); F = np.asarray(G['faces'], int)
            mins = [pl.clearance(G['base_verts_world'][q], F, P, vm)['min_m'] for q in frames]; deep = [m is not None and m < -GROSS_DEPTH_M for m in mins]
            r.update(gvhmr_min_clearance_cm=round(min([m for m in mins if m is not None], default=0.) * 100, 1), gvhmr_frames_deeper=int(sum(deep)), gvhmr_share=round(sum(deep) / len(frames), 2))
            if sum(deep) >= GROSS_SHARE * len(frames):
                out['reasons'].append(f"the video's GVHMR body has {f.get('object_part')} > {GROSS_DEPTH_M * 100:.0f} cm inside {f['body_parts']} in {sum(deep)}/{len(frames)} forbidden frames ({f['id']})")
        out['forbidden'].append(r)
    for cid, x in L['contacts'].items():
        if x['lock'] != 'fixed': continue
        iv = pl.video_intervals(x['active_phases'], PA, n); eps = [e['id'] for e in dec.get('contact_episodes', []) if cid in (e.get('old_contact_ids') or [])]
        kept = [fr['video_frame'] for fr in dec['frames'] for c in fr['contacts'] if c.get('id') == cid and c.get('decision') != 'remove']
        r = dict(id=cid, video_intervals=iv, review_episodes=eps, keyframes_kept=kept); out['fixed'].append(r)
        if iv and not eps and not kept: out['reasons'].append(f'fixed contact {cid} ({x["body_part"]} on {x["surface_id"]}) is absent from the video review although its phases are in the video')
    out['gross'] = bool(out['reasons']); return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('chain'); p.add_argument('--out'); a = p.parse_args()
    r = check(a.chain); o = Path(a.out) if a.out else Path(a.chain) / 'plan_lock_check.json'; o.write_text(json.dumps(r, indent=1, default=str))
    print('PLAN_LOCK_CHECK gross' if r['gross'] else 'PLAN_LOCK_CHECK ok', o, r['reasons'])
