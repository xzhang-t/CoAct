"""Video chain, contact re-plan route. Stages besides the existing modules:

  base <chain> [--assets A]
          base motion = the GVHMR motion placed in the scene exactly as fit_motion_keyframes.py base_* (render camera + keyframe-calib
          translation interpolated in video time; no smoothing, no keyframe corrections) -> <chain>/base_motion/motion.npz
          (base_verts_world, base_transl, base_global_orient, base_body_pose, betas, faces). The old flow only had it after the motion fit.
          Also the scan + draft static slabs bundle the geometry proposals / re-plan ground on (sdf_scene/bundle.json, sdf_scene_path.txt;
          prepare_video_sdf.py rebuilds it later with the completed slabs for A/B/C).
  inputs <chain> --replan R --align B
          A/B/C inputs at the video keyframes of R/video_keyframes.json (its contact rows = the final grounded plan + the non-divergent
          draft phases' geometry episodes, i.e. exactly what the keyframes were selected on):
            aligned_inputs/vf_NNNN/aligned_input.npz GVHMR params of that frame (SMPL-X NEUTRAL, mean hands), placement = base + B shift
            rich_contacts/vf_NNNN/contacts.json, full_contacts.json, camera.json one full_contact_v1 record per contact active at the
                keyframe, target = the grounded target; attributes (contact type, surface normal, direction, solver flags) = the draft
                record of the same plan contact at the nearest draft frame -- the draft A/B/C's own record format. The normal / direction
                are dropped (weights 0) when the video contact is on another surface than that draft record or has no plan contact.
            video_audit/contact_decisions.json the re-planned contacts in the review schema refine / plan locks / scoring read:
                one episode per contact row, keyframe contacts, phase_alignment (draft phases re-timed), plan-lock annotations (never
                overwriting the re-plan) and forbidden episodes. review_mode 'contact_replan'.
            replan_inputs.json provenance and the contact-state draft match of every keyframe (draft pose candidate).
  review <chain> [--replan R] R/contact_review.json (dropped rows) -> R/grounded_plan_reviewed.json, used by B / keyframes / inputs.
No model calls. python -m hsi.video_chain.replan_chain base|review|inputs <chain> ... (gvhmr env, GPU)"""
import hsi_paths
import os, argparse, copy, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / 'hsi')]
NO_TARGET = ('released_no_surface', 'scan_hole', 'unresolved')
RANK = {'plan_agrees': 0, 'geometry_episode': 1, 'geometry_episode_near': 2, 'ray_hit': 3, 'draft_phase_episode': 4, 'draft_phase_draft_target': 4, 'plan_target': 5, 'held_previous_phase': 5, 'held_next_phase': 5, 'existing_surface': 6, 'geometry_episode_other_object': 6, 'ray_hit_other_object': 7}   # hold / existing surface


def jl(p): return json.loads(Path(p).read_text())
def dump(p, x): p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, indent=1, default=str) + '\n')


def models(n):
    import smplx
    kw = dict(gender='neutral', ext='npz', use_pca=False, num_betas=10, num_expression_coeffs=10, use_face_contour=False, batch_size=n)
    path = str(Path(hsi_paths.smplx('neutral')))
    return smplx.SMPLX(path, flat_hand_mean=True, **kw).eval(), smplx.SMPLX(path, flat_hand_mean=False, **kw).eval()


def placement(O):
    """GVHMR params placed in the scene (= fit_motion_keyframes.py)."""
    from scipy.spatial.transform import Rotation as Rot
    cfg = jl(O / 'audit_config.json'); G = Path(cfg['gvhmr_dir'])
    md = np.load(G / 'scene/motion_decoded.npz', allow_pickle=True); cal = np.load(G / 'calib/keyframe_calib.npz'); n = len(md['body_pose'])
    T = md['T_cam2world'].astype(float); R, t = T[:3, :3], T[:3, 3]
    model, mean = models(n); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model = model.to(dev); betas = md['betas'].astype(np.float32)
    with torch.no_grad(): J0 = model(betas=torch.from_numpy(betas).to(dev)).joints[:, 0].cpu().numpy().astype(float)
    delta = np.stack([np.interp(np.arange(n), cal['video_frames'], cal['translation'][:, j]) for j in range(3)], 1)
    go = (Rot.from_matrix(R) * Rot.from_rotvec(md['global_orient'])).as_rotvec(); tr = (R @ (J0 + md['transl']).T).T + t - J0 + delta
    hands = (mean.left_hand_mean.detach().numpy(), mean.right_hand_mean.detach().numpy())
    return dict(md=md, n=n, go=go, tr=tr, pose=md['body_pose'].reshape(n, 63).astype(float), betas=betas, model=model, dev=dev, hands=hands, cfg=cfg, G=G)


def forward(P, idx, tr):
    m = P['model']; k = len(idx); lh, rh = P['hands']; f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=P['dev'])
    with torch.no_grad():
        out = m(betas=f(P['betas'][idx]), global_orient=f(P['go'][idx]), body_pose=f(P['pose'][idx]), transl=f(tr),
                left_hand_pose=f(np.repeat(lh[None], k, 0)), right_hand_pose=f(np.repeat(rh[None], k, 0)),
                jaw_pose=f(np.zeros((k, 3))), leye_pose=f(np.zeros((k, 3))), reye_pose=f(np.zeros((k, 3))), expression=f(np.zeros((k, 10))))
    return out.vertices.cpu().numpy()


def base(chain, assets=None):
    O = Path(chain).resolve(); P = placement(O); n = P['n']; out = O / 'base_motion'; out.mkdir(exist_ok=True)
    V = forward(P, np.arange(n), P['tr'])
    # same body as GVHMR's own vertices (smplx2smpl) + the calib translation; checked on every frame
    mapping = torch.load(Path(hsi_paths.GVHMR)/'hmr4d/utils/body_model/smplx2smpl_sparse.pt', weights_only=False)
    cal = np.load(P['G'] / 'calib/keyframe_calib.npz'); delta = np.stack([np.interp(np.arange(n), cal['video_frames'], cal['translation'][:, j]) for j in range(3)], 1)
    err = max(float(np.linalg.norm(torch.sparse.mm(mapping, torch.as_tensor(V[t], dtype=mapping.dtype)).numpy() - (P['md']['verts_world'][t] + delta[t]), axis=1).max()) for t in range(0, n, 10))
    assert err < 1e-3, f'base motion != GVHMR placement ({err * 1000:.2f} mm)'
    np.savez_compressed(out / 'motion.npz', base_verts_world=V.astype(np.float32), base_transl=P['tr'].astype(np.float32), base_global_orient=P['go'].astype(np.float32),
                        base_body_pose=P['pose'].astype(np.float32), betas=P['betas'], faces=P['model'].faces.astype(np.int32), calib_translation=delta.astype(np.float32))
    dump(out / 'report.json', dict(chain=str(O), gvhmr_dir=str(P['G']), frames=n, check_vs_gvhmr_max_err_mm=round(err * 1000, 3),
                                   note='placement = fit_motion_keyframes.py base_* (render camera + keyframe-calib translation); no smoothing'))
    # scene the proposals / re-plan ground on: scan + the draft's STATIC slabs (prepare_video_sdf.py rule), no crop pose needed yet
    if not (O / 'sdf_scene/bundle.json').exists():
        from scene_asset_bundle import build_bundle
        scene = P['cfg']['scene_mesh']
        if assets:
            man = jl(assets); sa = assets
            if any(q.get('motion') for q in man['parts']): sa = O / 'sdf_static_assets.json'; dump(sa, dict(man, parts=[q for q in man['parts'] if not q.get('motion')]))
            build_bundle(scene, sa, O / 'sdf_scene', 0, 'video'); scene = jl(O / 'sdf_scene/bundle.json')['collision_mesh_path']
        (O / 'sdf_scene_path.txt').write_text(str(scene) + '\n')
    print('BASE_MOTION', out / 'motion.npz', n, 'frames; check', round(err * 1000, 3), 'mm; scene', (O / 'sdf_scene_path.txt').read_text().strip(), flush=True)


def lock_info(O, cfg, phase_alignment, n):
    import plan_locks as pl
    L = pl.load(cfg.get('hypothesis_dir'))
    if L is None: return None, [], {}
    forb = []
    for f in (L['forbidden'] if pl.forbidden_enabled() else []):
        loc, src = pl.localizers(f, None, O, cfg.get('hypothesis_dir'))
        forb.append(dict(id=f['id'], body_parts=f['body_parts'], surface_ids=f.get('surface_ids'), keywords=f['keywords'], object_part=f.get('object_part'),
                         phases=f['phases'], intervals=pl.video_intervals(f['phases'], phase_alignment, n), clearance_m=pl.CLEARANCE_M, rationale=f.get('rationale'),
                         localizer_points=np.asarray(loc).round(4).tolist(), localizer_sources=src))
    info = dict(version=pl.VERSION, source=L['source'], mode_id=L['mode_id'], fixed_seat=L['fixed_seat'], seat_contacts=L['seat_contacts'],
                contacts={c: x['lock'] for c, x in L['contacts'].items()}, forbidden_policy='strict' if pl.forbidden_enabled() else 'ordinary_collision',
                rule='contact_replan: the agent re-plan already decided identities with the plan; locks are annotations only, never overwrite it.')
    return info, forb, {c: x['lock'] for c, x in L['contacts'].items()}


def contact_rows(R):
    """Contact rows of the A/B/C inputs = video_keyframes.json contacts (the rows the keyframes were selected on) joined with the grounded
    plan (function, continuity, evidence, the agent's confidence). Episode id replan_<index>_<part>, stable for a given video_keyframes.json.
    agent_confidence: the re-plan agent's own high / medium / low; rows outside the re-planned phases (non-divergent draft phases,
    geometry episode = draft contact) are 'high'."""
    vk = jl(R / 'video_keyframes.json')
    final = next(q for q in (R / 'grounded_plan_reviewed.json', R / 'grounded_plan_final.json', R / 'grounded_plan.json') if q.exists())
    gkey = {(r['phase'], r['part'], int(r['start']), int(r['end'])): r for r in jl(final)}
    rows = []
    for i, c in enumerate(vk['contacts']):
        if c.get('target') is None or c['source'] in NO_TARGET: continue
        gs = c.get('grounded_span') or [c['start'], c['end']]   # rows extended over uncovered head / tail frames (video_keyframes)
        gr = gkey.get((c['phase'], c['part'], int(gs[0]), int(gs[1])), {})
        rows.append(dict(c, eid=f"replan_{i:03d}_{c['part']}", function=gr.get('function') or 'support', continuity=gr.get('continuity'), evidence=gr.get('evidence'),
                         confidence=gr.get('confidence'), agent_confidence=gr.get('confidence') or 'high'))
    return vk, final, rows


def inputs(chain, replan, align):
    from scipy.spatial.transform import Rotation as Rot
    from export_draft_full_contacts import patch_geometry, frame_matrix
    O = Path(chain).resolve(); R = Path(replan).resolve(); B = Path(align).resolve()
    P = placement(O); n = P['n']; cfg = P['cfg']; reg = jl(Path(cfg['hypothesis_dir']) / 'anatomical_patch_definitions.json')
    shift = np.load(B / 'motion_B.npz')['delta_m'].astype(float); assert shift.shape == (n, 3)
    Vb = np.load(B / 'motion_B.npz')['base_verts_world']
    camera = jl(cfg['camera']); fps = float(jl(O / 'video_audit/inputs.json')['fps'])
    draft = jl(Path(cfg['contacts_dir']) / 'full_contacts.json'); drec = {}
    for r in draft['records']: drec.setdefault(r['id'], []).append(r)
    vk, final, rows = contact_rows(R); kfs = [int(v) for v in vk['video_keyframes']]; match = (vk.get('draft_match') or {}).get('video_keyframes', {})
    for r in rows: r['plan_id'] = r['id'] if r['id'] in drec else None
    div = jl(R / 'divergence.json'); PA = [dict(old_phase=d['phase'], video_interval=[int(d['video_frames'][0]), int(d['video_frames'][1])], confidence='retimed',
                                                 reason='draft phase re-timed through the keyframe matching (contact_replan divergence)', scope='re-timed draft phase') for d in div]
    locks, forbidden, lock_of = lock_info(O, cfg, PA, n)
    # a contact row that IS a forbidden pair inside the pair's video frames is dropped here too (the agent prompt / validation already
    # excludes them)
    import plan_locks as pl
    def _forb(r):
        return next((f['id'] for f in forbidden if pl.match_forbidden(f, r['part'], r.get('surface_id'))
                     and any(min(b, int(r['end'])) >= max(a, int(r['start'])) for a, b in (f['intervals'] or [[0, n - 1]]))), None)
    dropped_forb = [dict(row_id=r['eid'], part=r['part'], surface_id=r.get('surface_id'), frames=[int(r['start']), int(r['end'])], forbidden=_forb(r)) for r in rows if _forb(r)]
    rows = [r for r in rows if not _forb(r)]
    if dropped_forb: print('DROPPED_FORBIDDEN', dropped_forb, flush=True)
    cont = lambda r: 'fixed' if (r.get('continuity') or 'fixed') in ('fixed', 'continuous', 'held', 'intermittent') else ('sliding' if r.get('continuity') == 'sliding' else 'unknown')
    episodes = [dict(id=r['eid'], feature=r['part'], surface_id=r.get('surface_id'), object_id=r['object_id'], active_interval=[int(r['start']), int(r['end'])],
                     continuity=cont(r), replan_continuity=r.get('continuity'), existence='replan_' + r['source'], old_contact_ids=[r['plan_id']] if r['plan_id'] else [],
                     plan_lock=lock_of.get(r['plan_id'], 'none'), replan_contact_id=r['id'], phase=r['phase'], function=r['function'], agent_confidence=r['agent_confidence'],
                     reason=r.get('evidence') or '', uncertainty='', target_world=r['target']) for r in rows]
    # the collision scene drops floating scan fragments (scene_floating.clean_scene: < 2000-face components > 20 cm from any large surface);
    # A/B/C, the motion-fit scene, refine and GEO use it
    from hsi.video_chain.scene_floating import clean_scene
    COLL_SCENE = str(clean_scene(cfg['scene_mesh'])) if os.environ.get('SCENE_DROP_FLOATING', '1') != '0' else cfg['scene_mesh']
    print('COLLISION_SCENE', COLL_SCENE, flush=True)
    AI, RC = O / 'aligned_inputs', O / 'rich_contacts'
    for d in (AI, RC):
        if d.exists() and any(d.iterdir()): raise ValueError(f'{d} exists: use a new chain dir')
    AI.mkdir(exist_ok=True); RC.mkdir(exist_ok=True); dump(AI / 'camera.json', camera); dump(RC / 'camera.json', camera)
    frames, records, valid = [], [], []
    lh, rh = P['hands']; F = P['model'].faces.astype(np.int32); P1 = dict(P, model=models(1)[0].to(P['dev']))   # batch-1 model: smplx default buffers are batch-sized
    for vf in kfs:
        act = [r for r in rows if int(r['start']) <= vf <= int(r['end'])]
        by = {}
        for r in act: by.setdefault(r['part'], []).append(r)
        act = [min(rs, key=lambda r: (RANK.get(r['source'], 9), -int(r['start']))) for rs in by.values()]   # one target per body part
        tr = P['tr'][vf] + shift[vf]
        params = dict(body_pose=P['pose'][vf:vf + 1].astype(np.float32), betas=P['betas'][vf:vf + 1], global_orient=P['go'][vf:vf + 1].astype(np.float32),
                      transl=tr[None].astype(np.float32), left_hand_pose=lh[None].astype(np.float32), right_hand_pose=rh[None].astype(np.float32))
        V = forward(P1, [vf], tr[None])[0]
        err = float(np.abs(V - Vb[vf]).max()); assert err < 1e-3, (vf, err)
        w = AI / f'vf_{vf:04d}'; w.mkdir(exist_ok=True)
        np.savez_compressed(w / 'aligned_input.npz', **params, verts_world=V[None].astype(np.float32), faces=F, scene_mesh_path=np.array(COLL_SCENE),
                            T_cam2world=np.eye(4, dtype=np.float32), video_frame=vf)
        dm = match.get(str(vf)) or {}; dframe = dm.get('draft_frame')
        cur = []
        for r in act:
            ids = reg[r['part']]['vertices']; tmpl = None
            cands = drec.get(r['plan_id']) or [x for x in draft['records'] if x['body_part'] == r['part']]
            if cands: tmpl = min(cands, key=lambda x: abs(int(x['draft_frame']) - (dframe or 0)))
            rec = copy.deepcopy(tmpl) if tmpl else dict(contact_type=r['function'] if r['function'] in ('support', 'grasp', 'touch') else 'support', contact_role='', type_evidence='',
                                                        surface_side='', grasp=None, solver=dict(), body_orientation={}, surface_normal=dict(world=None, status='unknown'))
            same_surface = bool(tmpl) and r['plan_id'] is not None and (r.get('surface_id') or None) == (tmpl.get('surface_id') or None)
            for k in ('draft_frame', 'phase_id', 'diagnostics'): rec.pop(k, None)
            an, coh = patch_geometry(V, F, ids)
            rec.update(id=r['eid'], episode_id=r['eid'], video_frame=vf, body_part=r['part'], object_id=r['object_id'], surface_id=r.get('surface_id'),
                       target_position_world=[float(x) for x in r['target']],
                       body_patch=dict(vertices=ids, model='SMPL-X', center_world=V[ids].mean(0).tolist(), outward_normal_world=an.tolist(), normal_coherence=coh,
                                       source='aligned GVHMR (base + B shift) native SMPL-X mesh; reference only'),
                       contact_region=dict(kind='unknown_surface_extent', polygon_world=None, constraint_eligible=False), allowed_surface_region=None,
                       motion_relation=dict(video=cont(r), coordinate_frame='world', episode_id=r['eid']),
                       active_interval=dict(frame_start=int(r['start']), frame_end=int(r['end']), frame_index_base=0, fps=fps),
                       confidence=dict(contact_existence='replan_' + r['source'], position=r['source'], agent=r['agent_confidence'], surface_normal=(rec.get('surface_normal') or {}).get('status') if same_surface else 'unknown',
                                       direction='draft_record' if same_surface else 'unknown'),
                       uncertainty=[x for x in [r.get('evidence')] if x],
                       provenance=dict(source_kind='video_contact_replan', grounded_row=dict(phase=r['phase'], part=r['part'], start=r['start'], end=r['end'], source=r['source'], id=r['id']),
                                       attribute_template=dict(file=str(Path(cfg['contacts_dir']) / 'full_contacts.json'), id=tmpl['id'], draft_frame=tmpl['draft_frame']) if tmpl else None,
                                       attributes_kept=same_surface, keyframe_draft_match=dm.get('draft_frame'), keyframe_draft_match_exact=dm.get('exact')))
            if not same_surface:   # another surface than the template (or no plan contact): its normal / direction would be wrong
                rec['surface_normal'] = dict(world=None, status='unknown', source='video contact on another surface than the draft record', independently_measured=False, angular_uncertainty_deg=None)
                bo = rec.get('body_orientation') or {}
                bo.update(desired_contact_patch_normal_world=None, desired_direction_world=None, authored_direction_world=None, desired_frame_world=None,
                          actual_patch_normal_world=an.tolist(), twist_constraint='unconstrained', direction_status='unknown')
                rec['body_orientation'] = bo
                rec['optimization'] = dict(weights={'normal': 0., 'direction': 0.}, normal_reliability=0., direction_reliability=0.)
            else:
                bo = rec.get('body_orientation') or {}; bo['actual_patch_normal_world'] = an.tolist(); rec['body_orientation'] = bo
            cur.append(rec); records.append(rec)
        frames.append(dict(video_frame=vf, old_keyframe=dframe, draft_match_exact=dm.get('exact'), contacts=[dict(id=r['plan_id'] or r['id'], episode_id=r['eid'], feature=r['part'],
                           surface_id=r.get('surface_id'), object_id=r['object_id'], target_world=r['target'], position_status=r['source'], selected_for_use=True, decision='replan',
                           plan_lock=lock_of.get(r['plan_id'], 'none')) for r in act]))
        dump(RC / f'vf_{vf:04d}/contacts.json', dict(schema_version='full_contact_v1', video_frame=vf, contacts=cur, excluded_contacts=[]))
        dump(w / 'contacts.json', dict(video_frame=vf, contacts=[dict(id=x['id'], feature=x['body_part'], vertices=x['body_patch']['vertices'], target_world=x['target_position_world'],
                                                                       source=x['confidence']['position'], surface_id=x['surface_id']) for x in cur], excluded_contacts=[]))
        valid.append(dict(video_frame=vf, check_vs_B_motion_max_err_mm=round(err * 1000, 3), b_shift_cm=(shift[vf] * 100).round(2).tolist(), contacts=len(cur), draft_match=dframe))
    full = dict(schema_version='full_contact_v1', source_kind='video', world_units='metres', world_up=[0, 0, 1], frame_index_base=0, fps=fps, representative_frames=kfs,
                episodes=episodes, records=records, scope='contact_replan: grounded re-planned contacts at the video keyframes; attributes from the draft record of the same plan contact')
    dump(RC / 'full_contacts.json', full); dump(AI / 'validation.json', dict(frames=valid, source='replan_chain.inputs'))
    dec = dict(route='A', review_mode='contact_replan', source=dict(replan=str(R), grounded=str(final), video_keyframes=str(R / 'video_keyframes.json'), align=str(B)),
               summary='Re-planned video contacts (contact_replan agent + deterministic grounding + scan-hole completion) in the review schema.',
               frames=frames, phase_alignment=PA, contact_episodes=episodes, plan_locks=locks, forbidden_episodes=forbidden, dropped_forbidden_episodes=dropped_forb,
               scope='contact decisions of the contact re-plan route; no VLM keyframe review')
    if (O / 'video_audit/contact_decisions.json').exists(): raise ValueError('video_audit/contact_decisions.json exists (old-flow review?): use a new chain dir')
    dump(O / 'video_audit/contact_decisions.json', dec)
    dump(O / 'replan_inputs.json', dict(replan=str(R), align=str(B), keyframes=kfs, draft_match={str(v): (match.get(str(v)) or {}) for v in kfs}, validation=valid))
    print('REPLAN_INPUTS', [(v['video_frame'], v['contacts'], v['check_vs_B_motion_max_err_mm']) for v in valid], 'episodes', len(episodes), 'forbidden', len(forbidden), flush=True)


def review(replan):
    """Contact review: R/contact_review.json =
    [{part, start, end, action: 'drop', reason, by}] applied to the final grounded plan -> R/grounded_plan_reviewed.json (+ report). A review
    entry must match an existing row exactly (part + start + end), else it is an error. Rows are removed, i.e. the limb is free there."""
    R = Path(replan).resolve(); fin = R / 'grounded_plan_final.json'; g = jl(fin); rv = jl(R / 'contact_review.json')
    key = lambda x: (x['part'], int(x['start']), int(x['end']))
    have = {key(r) for r in g}; miss = [e for e in rv if key(e) not in have]
    if miss: raise ValueError(f'contact_review entries match no grounded row: {miss}')
    drop = {key(e): e for e in rv if e.get('action', 'drop') == 'drop'}
    out = [r for r in g if key(r) not in drop]
    dump(R / 'grounded_plan_reviewed.json', out)
    dump(R / 'contact_review_report.json', dict(source=str(fin), review=str(R / 'contact_review.json'), rows_before=len(g), rows_after=len(out),
                                                 dropped=[dict(part=r['part'], start=r['start'], end=r['end'], phase=r['phase'], source=r['source'], target=r.get('target'),
                                                               reason=drop[key(r)].get('reason'), by=drop[key(r)].get('by')) for r in g if key(r) in drop]))
    print('CONTACT_REVIEW dropped', sorted(drop), flush=True)


def annotate_confidence(chain, replan=None):
    """Add the agent confidence (confidence.agent / agent_confidence) to A/B/C inputs written (same episode ids;
    rich_contacts, abc/vf_*/contacts.json, contact_decisions episodes). Values only added, nothing else changes."""
    O = Path(chain).resolve(); R = Path(replan or O / 'contact_replan').resolve(); _, _, rows = contact_rows(R); conf = {r['eid']: r['agent_confidence'] for r in rows}; n = 0
    for f in [*O.glob('rich_contacts/vf_*/contacts.json'), *O.glob('abc/vf_*/contacts.json'), O / 'rich_contacts/full_contacts.json']:
        doc = jl(f)
        for c in doc.get('contacts', []) + doc.get('records', []):
            if c['id'] in conf: c.setdefault('confidence', {})['agent'] = conf[c['id']]; n += 1
        for e in doc.get('episodes', []):
            if e['id'] in conf: e['agent_confidence'] = conf[e['id']]
        dump(f, doc)
    d = O / 'video_audit/contact_decisions.json'; dec = jl(d)
    for e in dec['contact_episodes']:
        if e['id'] in conf: e['agent_confidence'] = conf[e['id']]
    dump(d, dec); print('CONFIDENCE_ANNOTATED', n, 'records;', {k: sum(v == k for v in conf.values()) for k in ('high', 'medium', 'low')}, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['base', 'inputs', 'review', 'confidence']); ap.add_argument('chain', type=Path)
    ap.add_argument('--assets', type=Path); ap.add_argument('--replan', type=Path); ap.add_argument('--align', type=Path)
    a = ap.parse_args()
    if a.stage == 'base': base(a.chain, a.assets)
    elif a.stage == 'review': review(a.replan or a.chain / 'contact_replan')
    elif a.stage == 'confidence': annotate_confidence(a.chain, a.replan)
    else: inputs(a.chain, a.replan, a.align)


if __name__ == '__main__': main()
