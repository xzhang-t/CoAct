"""Step 1 of the video contact re-planning.
Geometry-only contact proposals from the aligned GVHMR motion -- no model calls, no 2D keypoint detector.

Per frame and per contact patch (left/right sole, left/right palm: the registry patch centroid on the GVHMR body placed in the scene):
  ray = camera centre -> the patch point, i.e. through the GVHMR point's own 2D position in the video
  hit = first scan surface along that ray; depth gap = hit depth - GVHMR depth (GVHMR's error is mostly along the ray)
  visible : |gap| <= RAY_TOL -> candidate = the hit point (exact on the surface, 2D position kept)
  occluded: gap < -RAY_TOL -> something in front of the limb -> candidate = closest scan point to the GVHMR point
  free : gap > +RAY_TOL -> the limb is in front of the surface along the ray -> candidate = closest scan point, flagged
Contact frame = the patch nearly still AND (visible: the ray hit within RAY_TOL along the ray -- the along-ray gap IS the GVHMR depth
error, so it is not a distance test | occluded/free: closest scan point within NEAR_M), with the patch nearly still (speed <= STILL_CMF cm/frame, centred 3-frame
window). Episodes = runs of >= MIN_LEN contact frames; target = median candidate, labelled with the nearest planner/author scene
sample (object_id, sample_id; measurements.uniform_view_samples of the draft author request).
    python -m hsi.video_chain.geometry_contact_proposals <chain dir> [--out <dir>] (gvhmr env, compute node)"""
import argparse, json
from pathlib import Path
import numpy as np, trimesh

PARTS = ('left_sole', 'right_sole', 'left_palm', 'right_palm')


def author_samples(hyp):
    # an old procedural draft has no authoring/ (no scene samples); <hyp>/samples_source.txt names a draft of the SAME scan whose author
    # samples are used instead
    src = Path(hyp) / 'samples_source.txt'
    if not (Path(hyp) / 'authoring').exists() and src.exists(): hyp = Path(src.read_text().strip())
    att = sorted((Path(hyp) / 'authoring').glob('attempt_*'))[-1]
    r = (att / 'request.txt').read_text().partition('\nREQUEST:\n')[2]
    for cut in ('\nCURRENT-RUN', '\nREDRAFT'):
        i = r.find(cut); r = r[:i] if i >= 0 else r
    u = json.loads(r)['measurements']['uniform_view_samples']
    if isinstance(u, list):   # pre-11-04 drafts -- list of dicts without object ids -> object 'scene'
        return [dict(sample_id=x['sample_id'], object_id=x.get('object_id') or 'scene', world=np.asarray(x['world'], float), normal=x.get('normal')) for x in u]
    rows = u['rows']
    if rows and len(rows[0]) == 4:   # camera-grid drafts (SCENE_SAMPLES=view) -- [sample_id, uv, world, normal], no object id
        return [dict(sample_id=x[0], object_id='scene', world=np.asarray(x[2], float), normal=x[3]) for x in rows]
    return [dict(sample_id=x[0], object_id=x[1], world=np.asarray(x[4], float), normal=x[5]) for x in rows]


def patches(chain, hyp):
    """Patch vertices: the hypothesis' anatomical registry (same patches as the plan / draft), else the chain's rich contact docs.
    Parts = soles + palms + every body region the plan contacts use."""
    reg = Path(hyp) / 'anatomical_patch_definitions.json'
    if reg.exists():
        R = json.loads(reg.read_text()); plan = Path(hyp) / 'planner/interaction_plan.json'
        extra = [c.get('body_region') for c in json.loads(plan.read_text()).get('contacts', [])] if plan.exists() else []
        names = list(dict.fromkeys(list(PARTS) + [x for x in extra if x in R]))
        return {k: R[k]['vertices'] for k in names if k in R}
    for p in sorted((chain / 'rich_contacts').glob('vf_*/contacts.json')):
        got = {c['body_part']: c['body_patch']['vertices'] for c in json.loads(p.read_text())['contacts']}
        if all(k in got for k in PARTS): return got
    raise ValueError('no rich contact doc with all four sole/palm patches')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('chain', type=Path); ap.add_argument('--out', type=Path)
    ap.add_argument('--ray_tol', type=float, default=.25); ap.add_argument('--float_tol', type=float, default=.08); ap.add_argument('--near_m', type=float, default=.10)
    ap.add_argument('--still_cmf', type=float, default=1.5); ap.add_argument('--min_len', type=int, default=4)
    ap.add_argument('--motion', type=Path, help='motion override (npz with base_verts_world); default <chain>/motion_fit/motion_fit.npz')
    ap.add_argument('--scene', type=Path, help='scene mesh override (scan-hole completion: scan + completed slabs); default <chain>/sdf_scene_path.txt')
    a = ap.parse_args(); O = a.chain.resolve(); out = a.out or O / 'geometry_contacts_test'; out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((O / 'audit_config.json').read_text()); hyp = Path(cfg['hypothesis_dir'])
    cam = json.loads((O / 'video_audit/camera.json').read_text()); W2C = np.asarray(cam['world_to_camera_opencv'], float); K = np.asarray(cam['K'], float)
    C = -W2C[:3, :3].T @ W2C[:3, 3]
    V = np.load(a.motion or O / 'motion_fit/motion_fit.npz')['base_verts_world'].astype(float)        # aligned GVHMR (no keyframe corrections)
    scene = trimesh.load(str(a.scene) if a.scene else (O / 'sdf_scene_path.txt').read_text().strip(), process=False)
    samples = author_samples(hyp); SW = np.stack([s['world'] for s in samples])
    P = patches(O, hyp); T = len(V); parts = list(P)
    X = {k: V[:, P[k]].mean(1) for k in parts}
    # GPU (torch) instead of trimesh's CPU ray / closest-point queries.
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    allx = np.concatenate([X[k] for k in parts]); lo, hi = allx.min(0) - 1.0, allx.max(0) + 1.0
    tri = np.asarray(scene.vertices)[np.asarray(scene.faces)]; keep = ((tri.max(1) >= np.minimum(lo, C)) & (tri.min(1) <= np.maximum(hi, C))).all(1)
    TR = torch.tensor(tri[keep], dtype=torch.float32, device=dev); FN = torch.tensor(scene.face_normals[keep], dtype=torch.float32, device=dev)
    PTS = torch.cat([TR.reshape(-1, 3), TR.mean(1)]); PN = torch.cat([FN.repeat_interleave(3, 0), FN])
    def nearest(q):
        q = torch.tensor(q, dtype=torch.float32, device=dev); best = torch.full((len(q),), 1e9, device=dev); idx = torch.zeros(len(q), dtype=torch.long, device=dev)
        for i in range(0, len(PTS), 400000):
            d, j = torch.cdist(q, PTS[i:i + 400000]).min(1); m = d < best; best[m] = d[m]; idx[m] = j[m] + i
        return PTS[idx].cpu().numpy().astype(float), PN[idx].cpu().numpy().astype(float)
    def raycast(o, dirs):
        o = torch.tensor(o, dtype=torch.float32, device=dev); D_ = torch.tensor(dirs, dtype=torch.float32, device=dev); tbest = torch.full((len(D_),), float('inf'), device=dev)
        for i in range(0, len(TR), 200000):
            v0, e1, e2 = TR[i:i + 200000, 0], TR[i:i + 200000, 1] - TR[i:i + 200000, 0], TR[i:i + 200000, 2] - TR[i:i + 200000, 0]
            pv = torch.cross(D_[:, None], e2[None], dim=-1); det = (e1[None] * pv).sum(-1); inv = 1 / det
            tv = o - v0; u = (tv[None] * pv).sum(-1) * inv; qv = torch.cross(tv[None].expand_as(pv), e1[None].expand_as(pv), dim=-1)
            v = (D_[:, None] * qv).sum(-1) * inv; t = (e2[None] * qv).sum(-1) * inv
            ok = (det.abs() > 1e-9) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
            tbest = torch.minimum(tbest, torch.where(ok, t, torch.full_like(t, float('inf'))).min(1).values)
        t = tbest.cpu().numpy().astype(float); return o.cpu().numpy()[0] + dirs * t[:, None], np.isfinite(t)
    frames = {k: [] for k in parts}
    for k in parts:
        x = X[k]; d = x - C; dg = np.linalg.norm(d, axis=1); d /= dg[:, None]
        loc, ok = raycast(C[None], d); hit = np.where(ok[:, None], loc, np.nan)
        cp, cpn = nearest(x)
        sp = np.r_[0, np.linalg.norm(np.diff(x, axis=0), axis=1) * 100]
        # GVHMR speed jitters around the limit (1.7, 0.9, 1.6, 0.8 ...), so stillness = the 5-frame MEDIAN speed (a 3-frame mean broke every
        # run below MIN_LEN)
        sp = np.array([np.median(sp[max(0, t - 2):t + 3]) for t in range(T)])
        for t in range(T):
            dh = np.linalg.norm(hit[t] - C) if np.isfinite(hit[t]).all() else np.inf; gap = dh - dg[t]
            # asymmetric -- GVHMR behind / inside the hit surface (gap < 0) is depth error or penetration (real rung contacts: -13..-21 cm),
            # but a limb > FLOAT_TOL in FRONT of the surface along the ray floats (vf145-152: +18..+23 cm).
            mode = 'visible' if -a.ray_tol <= gap <= a.float_tol else 'occluded' if gap < 0 else 'free'
            cand = hit[t] if mode == 'visible' else cp[t]
            up = float(cpn[t][2])
            uv = K @ (W2C[:3, :3] @ x[t] + W2C[:3, 3]); uv = (uv[:2] / uv[2]).tolist()
            near = float(np.linalg.norm(cand - x[t]))
            frames[k].append(dict(frame=t, mode=mode, ray_gap_m=round(float(gap), 3) if np.isfinite(gap) else None, cand=cand.round(4).tolist(),
                                  near_m=round(near, 3), speed_cmf=round(float(sp[t]), 2), uv=[round(v, 1) for v in uv], gvhmr=x[t].round(4).tolist(),
                                  contact=bool(sp[t] <= a.still_cmf and (mode == 'visible' or (near <= a.near_m and (('palm' in k or 'index' in k or 'forearm' in k) or up > .5)))),
                                  still_no_surface=bool(sp[t] <= a.still_cmf and mode != 'visible' and near > a.near_m)))
    episodes = []
    for k in parts:
        f = frames[k]; t = 0
        while t < T:
            if not f[t]['contact']: t += 1; continue
            e = t
            while e + 1 < T and f[e + 1]['contact']: e += 1
            if e - t + 1 >= a.min_len:
                c = np.median([f[i]['cand'] for i in range(t, e + 1)], 0); j = int(np.argmin(np.linalg.norm(SW - c, axis=1)))
                modes = [f[i]['mode'] for i in range(t, e + 1)]
                episodes.append(dict(part=k, start=t, end=e, target=c.round(4).tolist(), object_id=samples[j]['object_id'], sample_id=samples[j]['sample_id'],
                                     sample_dist_cm=round(float(np.linalg.norm(SW[j] - c) * 100), 1), modes={m: modes.count(m) for m in set(modes)},
                                     spread_cm=round(float(np.linalg.norm(np.array([f[i]['cand'] for i in range(t, e + 1)]) - c, axis=1).max() * 100), 1)))
            t = e + 1
    # still hand/foot with no scan surface near it (>= MIN_LEN frames): a possible hole in the scan -> candidate for on-demand scene
    # completion, never a fabricated target
    holes = []
    for k in parts:
        f = frames[k]; t = 0
        while t < T:
            if not f[t]['still_no_surface']: t += 1; continue
            e = t
            while e + 1 < T and f[e + 1]['still_no_surface']: e += 1
            if e - t + 1 >= a.min_len: holes.append(dict(part=k, start=t, end=e, gvhmr=np.median([f[i]['gvhmr'] for i in range(t, e + 1)], 0).round(4).tolist(),
                                                         nearest_scan_cm=round(min(f[i]['near_m'] for i in range(t, e + 1)) * 100, 1)))
            t = e + 1
    # comparison with the current video contacts at the A/B/C keyframes
    comp = []
    for p in sorted((O / 'rich_contacts').glob('vf_*/contacts.json')):
        vf = int(p.parent.name[3:])
        for c in json.loads(p.read_text())['contacts']:
            if c['body_part'] not in parts: continue
            ep = [e for e in episodes if e['part'] == c['body_part'] and e['start'] - 3 <= vf <= e['end'] + 3]
            tv = np.asarray(c['target_position_world'], float)
            comp.append(dict(vf=vf, part=c['body_part'], surface=c.get('surface_id'), video_target=tv.round(4).tolist(),
                             gvhmr_dist_cm=round(float(np.linalg.norm(tv - X[c['body_part']][vf]) * 100), 1),
                             geometry_episode=[ep[0]['start'], ep[0]['end']] if ep else None, geometry_object=ep[0]['object_id'] if ep else None,
                             dist_to_geometry_cm=round(float(np.linalg.norm(tv - np.asarray(ep[0]['target'])) * 100), 1) if ep else None))
    res = dict(chain=str(O), camera='video_audit/camera.json', motion='motion_fit.npz base_verts_world (aligned GVHMR)', params=vars(a) | dict(chain=str(a.chain), out=str(out), scene=str(a.scene) if a.scene else None, motion=str(a.motion) if a.motion else None),
               episodes=episodes, still_no_surface=holes, comparison=comp, frames=frames)
    (out / 'proposals.json').write_text(json.dumps(res, default=str))
    print('EPISODES', len(episodes)); [print(' ', e['part'], f"vf{e['start']}-{e['end']}", e['object_id'], e['sample_id'], f"spread {e['spread_cm']}cm", e['modes']) for e in episodes]
    print('STILL_NO_SURFACE', [(h['part'], h['start'], h['end'], h['nearest_scan_cm']) for h in holes])


if __name__ == '__main__': main()
