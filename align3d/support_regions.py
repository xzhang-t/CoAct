"""Body-region support allowance for seated poses.

Shared by the optimizer (optimize_frame_pose.py --support_region_allowance), the keyframe_repair gate (keyframe_repair/common.py)
and the motion scorers (motion_score/score.py, video_chain/score_motion.py), so all of them count the same thing:
* regions: smplx_support_regions.npz (build_smplx_support_regions.py: gluteal, left/right posterior thigh, back; SMPL-X topology).
* applies only when seated: an active SUPPORT contact on a seat/backrest body part (SEAT_RE: gluteal/pelvis/buttock/ischial/sacrum/
  back/thigh). Motions: per frame, from the active contact episodes.
* allowance D: a support-region vertex deeper than D in the scene SDF, or a scan point inside the body whose nearest
  body vertex is a support-region vertex, counts only its excess max(0, depth - D) (same convention as the 3 cm seat-target allowance).
  Everything outside the regions stays strict.
* limb pass-through: per limb (trunk/head/legs/arms by LBS argmax) the depth of NON-support vertices / of scan
  points whose nearest vertex is non-support; the support excess is reported separately ('support_excess').
"""
import os, re
from pathlib import Path
import numpy as np

SEAT_RE = re.compile(r'glute|pelvis|buttock|ischial|sacr|(^|_)back($|_)|thigh')
RULE_D_M = .03   # was .06
REGIONS = Path(__file__).with_name('smplx_support_regions.npz')


def is_seat(part): return bool(SEAT_RE.search(str(part or '')))


def locks_on(): return os.environ.get('PLAN_CONTACT_LOCKS', '1') not in ('0', 'off', 'false')


def seat_contacts(contacts, need_type=True):
    """Names of the seat/backrest SUPPORT contacts in a list of contact dicts (rich contacts: body_part/feature + contact_type;
    contact episodes carry no type: need_type=False).
    when the contacts carry plan lock labels ('plan_lock', hsi/plan_locks.py
    annotate_contacts_doc / video_chain/apply_plan_locks.py) only a FIXED or ADJUSTABLE seat contact makes the pose seated
; unlabelled lists or PLAN_CONTACT_LOCKS=0 = the old rule."""
    out = []; locked = locks_on() and any('plan_lock' in c for c in contacts)
    for c in contacts:
        part = c.get('body_part', c.get('feature'))
        if locked and c.get('plan_lock') not in ('fixed', 'adjustable'): continue   # adjustable seat contacts are seated too; forbidden / unlabelled ('none') never
        if is_seat(part) and (c.get('contact_type') == 'support' or (not need_type and c.get('contact_type') is None)):
            out.append(str(c.get('id', part)))
    return out


def load(path=None, n_vertices=None):
    d = np.load(Path(path or REGIONS), allow_pickle=False); r = {k: d[k] for k in d.files}
    if n_vertices is not None and len(r['support']) != n_vertices:
        raise ValueError(f'support regions are for {len(r["support"])} vertices, body has {n_vertices} (SMPL-X topology only)')
    r['limb_names'] = [str(x) for x in r['limb_names']]; return r


def report(regions, allow_v, sdf_depth=None, scan_depth=None, scan_nn=None, scan_inside=None, tol=.005):
    """Region-aware collision numbers of one body pose (numpy, metres in, cm out).
    allow_v: [V] allowed depth per body vertex (0 = strict; all 0 when not seated). sdf_depth: [V] scene-SDF depth of the body
    vertices (>0 inside). scan_depth/scan_nn/scan_inside: scan points inside the body (nearest-vertex distance, nearest vertex, inside test).
    Returns raw / region max, the support excess and the per-limb non-support max (the pass-through check)."""
    sup = regions['support'].astype(bool); limb = regions['limb']; names = regions['limb_names']; cm = lambda x: round(float(x) * 100, 2)
    out = dict(allowance_cm=cm(float(np.max(allow_v)) if len(allow_v) else 0.), limbs_nonsupport_cm={n: dict(sdf=0., scan=0.) for n in names})
    if sdf_depth is not None:
        sd = np.maximum(sdf_depth, 0); ex = np.maximum(sd - allow_v, 0)
        out.update(sdf_raw_max_cm=cm(sd.max()), sdf_region_max_cm=cm(ex.max()), sdf_support_excess_cm=cm(ex[sup].max() if sup.any() else 0.))
        for i, n in enumerate(names):
            m = (limb == i) & ~sup; out['limbs_nonsupport_cm'][n]['sdf'] = cm(sd[m].max() if m.any() else 0.)
    if scan_depth is not None:
        ins = scan_inside.astype(bool); d = np.where(ins, scan_depth, 0.); ex = np.where(ins, scan_depth - allow_v[scan_nn], 0.)
        keep = ex > tol; s_nn = sup[scan_nn]
        out.update(scan_raw_max_cm=cm(d.max() if len(d) else 0.), scan_raw_points=int(ins.sum()), scan_region_max_cm=cm(ex[keep].max() if keep.any() else 0.),
                   scan_region_points=int(keep.sum()), scan_region_mean_cm=cm(ex[keep].mean() if keep.any() else 0.),
                   scan_support_excess_cm=cm(ex[keep & s_nn].max() if (keep & s_nn).any() else 0.))
        for i, n in enumerate(names):
            m = ins & ~s_nn & (limb[scan_nn] == i); out['limbs_nonsupport_cm'][n]['scan'] = cm(d[m].max() if m.any() else 0.)
    for v in out['limbs_nonsupport_cm'].values(): v['max'] = max(v['sdf'], v['scan'])
    return out
