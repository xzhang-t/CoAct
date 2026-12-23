"""Scan-hole completion in the video chain.

Trigger: contacts of the grounded re-plan (contact_replan.ground) with source 'scan_hole' -- the video shows a still limb in contact,
but no scanned or completed surface lies near it.

  tier 1 extend an existing completed slab (rule, no model call): the hole lies at the slab's contact-face height, just outside one
          or more of its side edges, and within that edge's recorded `extendable_m` allowance (the completion agent's own bound for
          an unmeasured, deliberately truncated edge; predict_contact_surfaces PROMPT). The edge grows to the hole + MARGIN_M, never
          past the allowance. The grown slab goes through surface_visual_check; rejected -> the original slab stays.
  tier 2 local completion (predict_contact_surfaces.complete, the draft's tool, focus = the holes; real DSLR context photos of the
          focus region via context_views). Only original scan evidence + images reach the model (no body points); the scope names
          the contacts semantically. A returned slab with the id of an existing one replaces it (a larger truncated slab).
  then merged manifest -> new scene bundle -> geometry_contact_proposals on it -> contact_replan.ground again (same semantic plan).
          A box tier 2 proposed but dropped as already present in the full mesh grounds its hole on that scan surface. A contact still without surface is RELEASED (source 'released_no_surface', no target: the limb stays free).
Assets without `extendable_m` skip tier 1.
Nothing is written into the chain's own sdf_scene / geometry_contacts_test; everything goes under --out.
    python -m hsi.video_chain.scan_hole_completion <chain> --replan <contact_replan dir> --matching <keyframe_calib.json>
        [--out <replan dir>/scan_hole_completion] (agent env, compute node)"""
import hsi_paths
import argparse, copy, json, os, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / 'hsi')]
from hsi.contact_surface_assets import validate, write, export_assets
from hsi.video_chain import contact_replan as CR

MARGIN_M = .05      # grown edge passes the hole by this much (palm / sole half-size)
FACE_TOL_M = .08    # hole within this (+ slab position uncertainty) of the contact-face plane
PRESENT_MAX_M = .35  # a dropped (already scanned) completion box grounds a hole within this of the GVHMR limb
PG = hsi_paths.python('gvhmr')


def jl(p): return json.loads(Path(p).read_text())


def local(part, p):
    B = np.asarray(part['basis_columns_world'], float); return B.T @ (np.asarray(p, float) - np.asarray(part['center_world'], float))


def grow(part, p):
    """Tier 1 for one hole point: grown copy of `part` (or None, reason)."""
    lim = part.get('extendable_m')
    if not lim: return None, 'no extendable_m'
    h = np.asarray(part['size_m'], float) / 2; l = local(part, p); ax = part['contact_face']['axis']; side = part['contact_face']['side']
    off = abs(l[ax] - side * h[ax])
    if off > FACE_TOL_M + part['position_uncertainty_m']: return None, f'{off * 100:.0f} cm off the contact-face plane'
    lo, hi, used = -h.copy(), h.copy(), {}
    for i in range(3):
        if i == ax: continue
        k = 'xyz'[i]
        if l[i] > h[i]: key, excess = k + '+', l[i] - h[i]
        elif l[i] < -h[i]: key, excess = k + '-', -h[i] - l[i]
        else: continue
        avail = float(lim.get(key, 0))
        if excess > avail: return None, f'edge {key}: hole {excess * 100:.0f} cm out, allowance {avail * 100:.0f} cm'
        g = min(excess + MARGIN_M, avail); used[key] = g
        if key[1] == '+': hi[i] += g
        else: lo[i] -= g
    if not used: return None, 'hole already over the face footprint'
    q = copy.deepcopy(part); B = np.asarray(part['basis_columns_world'], float)
    q['center_world'] = (np.asarray(part['center_world'], float) + B @ ((lo + hi) / 2)).round(4).tolist(); q['size_m'] = (hi - lo).round(4).tolist()
    q['extendable_m'] = {k: round(float(v) - used.get(k, 0), 4) for k, v in lim.items()}
    q.setdefault('extensions', []).append(dict(by='video_chain.scan_hole_completion tier 1', grown_m={k: round(v, 4) for k, v in used.items()}))
    q['assumptions'] = list(q['assumptions']) + [f"Video chain grew edges {', '.join(f'{k} by {v:.2f} m' for k, v in used.items())} within the recorded extendable_m allowance (a video contact rests there)."]
    return q, used


def face_centre(part):
    """Centre of a completion box's contact face (axes_world named axes, or basis_columns_world)."""
    c = np.asarray(part['center_world'], float); f = part.get('contact_face') or dict(axis=2, side=1); k = int(f['axis'])
    ax = part.get('axes_world'); u = np.asarray(ax['xyz'[k]], float) if ax else np.asarray(part['basis_columns_world'], float)[:, k]
    return c + (1 if f.get('side', 1) >= 0 else -1) * u / np.linalg.norm(u) * float(part['size_m'][k]) / 2


def existing_surface(x, present, scene, max_m=PRESENT_MAX_M):
    """tier 2 proposed the missing surface, but the coverage check found it
    already in the full mesh (dropped_present_in_full_mesh) -> the contact is grounded on that existing scan surface instead of released:
    target = the scan point nearest the proposed box's contact-face centre (the box nearest the hole's GVHMR limb, within max_m)."""
    import trimesh
    g = np.asarray(x['gvhmr'], float); best = min(((float(np.linalg.norm(face_centre(d['part']) - g)), d) for d in present if d.get('part')),
                                                  key=lambda t: t[0], default=None)
    if best is None or best[0] > max_m: return False
    fc = face_centre(best[1]['part']); m = trimesh.load(scene, force='mesh')
    p, dist, _ = trimesh.proximity.closest_point(m, fc[None])
    x.update(target=p[0].round(4).tolist(), source='existing_surface', existing_part=best[1]['part']['id'], existing_face_centre=fc.round(4).tolist(),
             existing_gap_cm=round(float(dist[0]) * 100, 1), existing_vs_gvhmr_cm=round(best[0] * 100, 1), ungrounded_source=x['source'])
    return True


def run(chain, replan, matching=None, out=None, tier2=True):
    """Returns the path of the re-grounded plan (out/grounded_plan.json), or None when the plan has no scan hole."""
    a = argparse.Namespace(matching=matching, no_tier2=not tier2)
    O = Path(chain).resolve(); R = Path(replan).resolve(); out = Path(out or R / 'scan_hole_completion').resolve()
    out.mkdir(parents=True, exist_ok=False)
    grounded = jl(R / 'grounded_plan.json'); sem = jl(R / 'semantic_plan.json')
    holes = [r for r in grounded if r['source'] == 'scan_hole']
    rep = dict(chain=str(O), replan=str(R), holes=[dict(phase=r['phase'], part=r['part'], object_id=r['object_id'], frames=[r['start'], r['end']], gvhmr=r['gvhmr']) for r in holes])
    print('SCAN_HOLES', [(r['part'], r['start'], r['end']) for r in holes], flush=True)
    if not holes: write(out / 'report.json', dict(rep, status='no_scan_hole')); return None
    # no scene assets -> no bundle : the base scene is the scan itself (sdf_scene_path.txt)
    bundle = jl(O / 'sdf_scene/bundle.json') if (O / 'sdf_scene/bundle.json').exists() else dict(source_scene_path=(O / 'sdf_scene_path.txt').read_text().strip(), frame=0)
    src_manifest = jl(bundle['asset_manifest_path']) if bundle.get('asset_manifest_path') else None
    hyp = Path(jl(O / 'audit_config.json')['hypothesis_dir']); rc = jl(hyp / 'run_config.json'); folder = hyp / f"draft/{rc['example']}"
    camera = jl(folder / 'reference_camera.json'); mesh_source = jl(folder / 'inputs.json')['mesh_source']
    manifest = copy.deepcopy(src_manifest) if src_manifest else dict(version='contact_surface_assets_v1', units='metres', coordinate_system='world_z_up', preview_frames=60, fps=30, inspection={}, parts=[], unresolved=[])
    static = [p for p in manifest['parts'] if not p.get('motion')]
    # ---- tier 1: grow a truncated slab within its own allowance
    left, t1 = [], []
    for h in holes:
        tries = []
        for i, p in enumerate(manifest['parts']):
            if p.get('motion'): continue
            q, why = grow(p, h['gvhmr']); tries.append(dict(part=p['id'], result=why if q is None else 'grown', grown_m=why if q is not None else None))
            if q is not None:
                t1.append(dict(hole=[h['part'], h['start'], h['end']], part=p['id'], before=p, after=q)); manifest['parts'][i] = q; break
        else: left.append(h)
        rep.setdefault('tier1_tries', []).append(dict(hole=[h['part'], h['start'], h['end']], tries=tries))
    if t1:
        from hsi.surface_visual_check import visual_check
        grown = {x['part'] for x in t1}; v = visual_check(out / 'tier1_visual_check', [p for p in manifest['parts'] if p['id'] in grown], camera, mesh_source, 'check')
        for x in t1:
            x['visual_check'] = v.get(x['part'])
            if not (v.get(x['part']) or {}).get('on_surface'):
                manifest['parts'] = [x['before'] if p['id'] == x['part'] else p for p in manifest['parts']]
                left += [h for h in holes if [h['part'], h['start'], h['end']] == x['hole']]
    rep['tier1'] = [dict(hole=x['hole'], part=x['part'], grown_m=x['after']['extensions'][-1]['grown_m'], kept=bool((x.get('visual_check') or {}).get('on_surface')),
                         visual_check=x.get('visual_check')) for x in t1]
    # ---- tier 2: local completion around the remaining holes (the draft's own tool, no body points to the model)
    if left and not a.no_tier2:
        from hsi.predict_contact_surfaces import complete
        from hsi import context_views
        focus = [h['gvhmr'] for h in left]
        try: ctx = [v['path'] for v in context_views.pick(ROOT / rc['original_image'], focus, out / 'context_completion')]
        except Exception as e: ctx = []; rep['context_views_error'] = str(e)
        need = '; '.join(f"{h['part']} {h.get('function') or 'support'} on {h['object_id']}" + (f" ({h['surface_id']})" if h.get('surface_id') else '') for h in left)
        existing = [dict(id=p['id'], center_world=p['center_world'], size_m=p['size_m'], axes_world=p.get('axes_world'), evidence=p.get('evidence'), assumptions=p.get('assumptions')) for p in static]
        scope = ('Reinspect only the surfaces these video contacts rest on: ' + need + '. In the generated video of this action the limb rests there, '
                 'but the scan has no surface near it. Add geometry only when original image/scan evidence independently supports a missing, fragmented '
                 'or truncated surface. Never fabricate a support to fit targets. Never add seat or saddle slabs. Already completed slabs (do not duplicate; '
                 'if the needed surface continues one that was truncated, return it under the SAME id with the corrected extent and it replaces the old one): '
                 + json.dumps(existing))
        try:
            pred = complete(folder, scope, hyp / 'planner/interaction_plan.json', out / 'tier2', focus=focus, context_images=ctx)
            ids = {p['id']: i for i, p in enumerate(manifest['parts'])}; t2 = []
            for p in pred['parts']:
                if p['id'] in ids: t2.append(dict(id=p['id'], action='replaced')); manifest['parts'][ids[p['id']]] = p
                else: t2.append(dict(id=p['id'], action='added')); manifest['parts'].append(p)
            rep['tier2'] = dict(parts=t2, dropped_visual_check=pred.get('dropped_visual_check', []), dropped_present_in_full_mesh=pred.get('dropped_present_in_full_mesh', []), context_photos=ctx)
        except Exception as e:
            # a paused Opus switch is a launch error, never a completion result -- stop the chain instead of continuing without the
            # completion
            if 'Opus calls paused' in str(e): raise
            rep['tier2'] = dict(error=f'{type(e).__name__}: {e}')
    validate(manifest); write(out / 'contact_surface_assets.json', manifest)
    # ---- new scene, geometry, re-grounding
    from scene_asset_bundle import build_bundle
    sm = dict(manifest, parts=[p for p in manifest['parts'] if not p.get('motion')]); write(out / 'scene_static_assets.json', sm)
    build_bundle(bundle['source_scene_path'], out / 'scene_static_assets.json', out / 'scene', bundle.get('frame', 0), 'video')
    scene = jl(out / 'scene/bundle.json')['collision_mesh_path']; (out / 'sdf_scene_path.txt').write_text(scene + '\n')
    gp = jl(O / 'geometry_contacts_test/proposals.json')['params']
    cmd = [PG, '-m', 'hsi.video_chain.geometry_contact_proposals', str(O), '--out', str(out / 'geometry'), '--scene', scene] + \
          sum([[f'--{k}', str(gp[k])] for k in ('ray_tol', 'float_tol', 'near_m', 'still_cmf', 'min_len') if k in gp], []) + \
          (['--motion', str(gp['motion'])] if gp.get('motion') else [])   # chain: the same base motion as the first proposals
    env = dict(os.environ, PYTHONPATH=f'{ROOT}/hsi:{ROOT}/align3d:{ROOT}')
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True); (out / 'geometry.log').write_text(r.stdout + r.stderr)
    if r.returncode: raise RuntimeError(f'geometry_contact_proposals failed, see {out / "geometry.log"}')
    I = CR.Inputs(O, a.matching, proposals=out / 'geometry/proposals.json'); g = CR.ground(I, sem)
    key = lambda x: (x['phase'], x['part'], int(x['start']), int(x['end']))
    hk = {key(h) for h in holes}; changes = []
    present = (rep.get('tier2') or {}).get('dropped_present_in_full_mesh') or []
    for x in g:
        if x['source'] in ('scan_hole', 'unresolved') and key(x) in hk and present:
            existing_surface(x, present, scene)
        if x['source'] in ('scan_hole', 'unresolved') and key(x) in hk:
            x.update(source='released_no_surface', released_reason='no scanned or completed surface after scan-hole completion; the limb stays free')
        if key(x) in hk: changes.append(dict(contact=list(key(x)), source=x['source'], target=x.get('target'), episode=x.get('episode')))
    old = {key(x): x for x in grounded}
    rep['other_changed'] = [list(key(x)) for x in g if key(x) not in hk and key(x) in old and (old[key(x)].get('source'), old[key(x)].get('target')) != (x.get('source'), x.get('target'))]
    rep['holes_after'] = changes; rep['scene'] = scene; rep['status'] = 'done'
    (out / 'grounded_plan.json').write_text(json.dumps(g, indent=1, default=str)); write(out / 'report.json', json.loads(json.dumps(rep, default=str)))
    export_assets(manifest, out / 'contact_surface_assets')
    print('HOLES_AFTER', [(c['contact'][1], c['contact'][2], c['contact'][3], c['source']) for c in changes], flush=True)
    print('OTHER_CHANGED', rep['other_changed'], flush=True)
    return out / 'grounded_plan.json'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('chain', type=Path); ap.add_argument('--replan', type=Path, required=True)
    ap.add_argument('--matching', type=Path); ap.add_argument('--out', type=Path); ap.add_argument('--no-tier2', action='store_true')
    a = ap.parse_args(); run(a.chain, a.replan, a.matching, a.out, not a.no_tier2)


if __name__ == '__main__': main()
