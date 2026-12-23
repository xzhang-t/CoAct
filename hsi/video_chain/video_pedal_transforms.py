"""Video-frame poses of moving scene assets (bike pedals) and their contact targets.
    python -m hsi.video_chain.video_pedal_transforms <chain dir> (agent or gvhmr env: numpy + torch + smplx, CPU)
A/B/C refuses a moving asset without an explicit video-frame matrix, and the draft's crank phase does not match the generated video.
1. Draft-pose check: every draft pedal CENTRE lies on the crank circle (manifest axis/pivot, the rest pose's axial offset and radius,
     2 mm). Accepts level orbit-translation drafts and the old rigid-rotation drafts (controller rotation, h1 exports); recorded as draft_pose_mode.
  2. Crank angle = the SAME estimator as the refine (hsi/moving_contacts.crank_for_motion: per-frame least squares of
     both soles on one crank, IRLS, monotone + Gaussian 1.5 frames; episodes = video_audit/contact_decisions.json contact_episodes,
     patches = anatomical_patch_definitions.json, clearance = the draft bindings' median), applied to the whole aligned GVHMR motion.
     No full fitted motion exists at this point of run_chain.sh (only aligned_inputs/vf_*), so the motion is the GVHMR motion of
     every video frame placed exactly as fit_motion_keyframes.py (base, unsmoothed): at the keyframes it
     equals aligned_inputs/vf_*/aligned_input.npz verts_world. theta at keyframe vf = theta(vf).
     Pose = moving_contacts.pose (the manifest's motion type 'orbit_translation': centre orbits, tread kept level), as refine/scorer.
  3. Targets: every rich contact on a moving part (draft-retained or agent-inferred) gets target = the draft binding's tread point
     (surface_point_local + surface_clearance_m of the draft's binding of that contact/part, contact_surface_assets.contact_world
     convention) on the pedal posed at its keyframe. Old target + reason kept in pedal_motion. (Before: moved by
     T_video @ inv(T_draft_k), which carried agent-picked video points 27-34 cm off the pedal.)
  4. Writes <chain>/video_asset_transforms.json (scene_asset_frame_transforms_v1, frame_domain video; extra keys: crank, fit) and
     patches rich_contacts/vf_*/contacts.json in place (fresh copy kept as rich_contacts_pre_pedal; reruns start from that copy)."""
import hsi_paths
import json, shutil, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'hsi'))
import moving_contacts as mc

CIRCLE_TOL_M = 2e-3


def gvhmr_scene_verts(cfg):
    """SMPL-X NEUTRAL verts (n,10475,3) of every GVHMR video frame in the scene: render camera + keyframe-calib translation
    interpolated in video time, mean hands -- the placement of fit_motion_keyframes.py (base_verts_world)."""
    import torch, smplx
    from scipy.spatial.transform import Rotation as Rot
    G = Path(cfg['gvhmr_dir']); md = np.load(G / 'scene/motion_decoded.npz', allow_pickle=True); cal = np.load(G / 'calib/keyframe_calib.npz')
    n = len(md['body_pose']); T = md['T_cam2world'].astype(float); R, t = T[:3, :3], T[:3, 3]
    kw = dict(gender='neutral', ext='npz', use_pca=False, num_betas=10, num_expression_coeffs=10, use_face_contour=False, batch_size=n)
    path = str(Path(hsi_paths.smplx('neutral')))
    model = smplx.SMPLX(path, flat_hand_mean=True, **kw).eval(); mean = smplx.SMPLX(path, flat_hand_mean=False, **kw).eval()
    betas = torch.from_numpy(md['betas'].astype(np.float32))
    with torch.no_grad():
        J0 = model(betas=betas).joints[:, 0].numpy().astype(float)
        delta = np.stack([np.interp(np.arange(n), cal['video_frames'], cal['translation'][:, j]) for j in range(3)], 1)
        go = (Rot.from_matrix(R) * Rot.from_rotvec(md['global_orient'])).as_rotvec(); tr = (R @ (J0 + md['transl']).T).T + t - J0 + delta
        f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
        V = model(betas=betas, global_orient=f32(go), body_pose=f32(md['body_pose'].reshape(n, 63)), transl=f32(tr),
                  left_hand_pose=mean.left_hand_mean.detach()[None].repeat(n, 1), right_hand_pose=mean.right_hand_mean.detach()[None].repeat(n, 1)).vertices.numpy()
    return V.astype(float)


def check_draft_poses(draft, moving, a, piv):
    """1. every draft pedal centre on the crank circle of its rest pose; returns 'level' | 'rigid' | 'static' and the max error (m)."""
    err, rot = 0., 0.
    for f, e in draft['frames'].items():
        for p in moving:
            T = np.array(e[p['id']]['matrix_world']); r0 = np.asarray(p['center_world'], float) - piv; r = T[:3, 3] - piv
            ax0, ax = r0 @ a, r @ a; rad0, rad = np.linalg.norm(r0 - ax0 * a), np.linalg.norm(r - ax * a)
            e_ = max(abs(ax - ax0), abs(rad - rad0)); err = max(err, e_)
            assert e_ < CIRCLE_TOL_M, f'draft frame {f} {p["id"]}: centre off the crank circle by {e_ * 100:.1f} cm (axial {ax:.4f} vs {ax0:.4f}, radius {rad:.4f} vs {rad0:.4f})'
            rot = max(rot, float(np.abs(T[:3, :3] - np.asarray(p['basis_columns_world'], float)).max()))
    moved = max(float(np.linalg.norm(np.array(e[p['id']]['matrix_world'])[:3, 3] - np.asarray(p['center_world'], float)))
                for e in draft['frames'].values() for p in moving)
    return ('rigid' if rot > 1e-3 else 'level' if moved > CIRCLE_TOL_M else 'static'), err


def bindings(C, man_dir):
    """draft bindings on moving parts: {(frame, contact id): (part, surface_point_local, clearance)} from the exported frame specs."""
    for p in [C / 'exported_frame_specs.json', man_dir / 'frame_specs.json']:
        if p.exists(): fs = json.loads(p.read_text()); break
    else: return {}, None
    out = {}
    for s in fs:
        for c in s.get('contacts', []):
            if 'surface_asset_id' in c: out[(int(s['frame']), c['id'])] = (c['surface_asset_id'], c.get('surface_point_local'), float(c.get('surface_clearance_m', 0)))
    return out, str(p)


def main(O):
    cfg = json.loads((O / 'audit_config.json').read_text()); C = Path(cfg['contacts_dir']); cc = json.loads((C / 'config.json').read_text())
    # assets from the chain (moving_assets_from_spec.py, audit_config) when the contacts config has none
    if not cc.get('scene_assets') and cfg.get('scene_assets'): cc = dict(cc, scene_assets=cfg['scene_assets'], scene_asset_transforms=cfg.get('scene_asset_transforms'))
    man_path = Path(cc['scene_assets']); man = json.loads(man_path.read_text()); MP = mc.moving_parts(man); moving = list(MP.values())
    if not moving: print('NO_MOVING_ASSETS'); return
    draft = json.loads(Path(cc['scene_asset_transforms']).read_text())
    # any number of controllers / motion types (moving_contacts.MOTION_TYPES); the crank-circle check applies to the orbiting (pedal) parts
    # only -- the converter already checked every other part against the draft
    CTRL = {p['id']: p['motion'].get('controller_id') or p['id'] for p in moving}
    orb = [p for p in moving if p['motion'].get('type', 'orbit_translation') == 'orbit_translation']
    g0 = CTRL[(orb or moving)[0]['id']]; a = np.array((orb or moving)[0]['motion'].get('axis_world', [0, 0, 1.]), float); a /= np.linalg.norm(a)   # carried: no axis
    piv = np.array((orb or moving)[0]['motion'].get('pivot_world', [0, 0, 0]), float)
    if orb:
        mode, circle_err = check_draft_poses(dict(frames={f: {k: v for k, v in e.items() if k in {p['id'] for p in orb}} for f, e in draft['frames'].items()}), orb, a, piv)
    else: mode, circle_err = 'generic', 0.
    print('DRAFT_POSES', mode, f'max centre off-circle {circle_err * 1e3:.2f} mm', flush=True)
    rich = O / 'rich_contacts'; bak = O / 'rich_contacts_pre_pedal'
    if not any('pedal_motion' in f.read_text() for f in rich.glob('vf_*/contacts.json')):  # fresh rich contacts: keep them; reruns start from the copy
        if bak.exists(): shutil.rmtree(bak)
        shutil.copytree(rich, bak)
    # 2. crank angle theta(t) from the whole aligned GVHMR motion, the refine's estimator and inputs
    dec = json.loads((O / 'video_audit/contact_decisions.json').read_text())
    reg = json.loads((Path(cfg['hypothesis_dir']) / 'anatomical_patch_definitions.json').read_text())
    eps = [e for e in dec.get('contact_episodes', []) if mc.part_for_surface(man, e.get('surface_id'))
           or any(mc.part_for_contact(man, c) for c in (e.get('old_contact_ids') or []) + [e.get('replan_contact_id')])]
    clr = mc.clearance_of(man_path.parent, list(MP))
    V = gvhmr_scene_verts(cfg) if eps else None
    if V is not None and (O / 'align_B/motion_B.npz').exists():   # re-plan route: the A/B/C inputs carry the B shift
        V = V + np.load(O / 'align_B/motion_B.npz')['delta_m'].astype(float)[:, None]; print('PEDAL motion = GVHMR base + align_B shift', flush=True)
    crank = mc.crank_for_motion(man, eps, reg, V, clr) if eps else {}
    x = crank.get(g0); theta = x['theta_deg'] if x else None
    q_at = lambda pid, vf: float(crank[CTRL[pid]]['theta_deg'][vf]) if CTRL[pid] in crank else None   # per controller
    print('CRANK', {g: dict(direction=r['direction'], rpm=round(r['rpm'], 1), active_frames=int(r['active'].sum()),
                           residual_cm={k: round(float(np.nanmedian(v)), 2) for k, v in r['residual_cm'].items()}) for g, r in crank.items()},
          'clearance', clr, 'episodes', [(e['id'], e.get('feature'), e['active_interval']) for e in eps], flush=True)
    bind, bind_src = bindings(C, man_path.parent)
    out = dict(version='scene_asset_frame_transforms_v1', frame_domain='video', units='metres', coordinate_system='world_z_up',
               source_draft_transforms=cc['scene_asset_transforms'], draft_pose_mode=mode, draft_centre_max_off_circle_m=circle_err,
               crank_axis_world=a.tolist(), crank_pivot_world=piv.tolist(), pose_convention='moving_contacts.pose: theta (deg) about crank_axis_world through '
               'crank_pivot_world from the manifest rest pose; orbit_translation = level tread', frames={}, fit={},
               crank={g: dict(theta_deg=np.round(r['theta_deg'], 2).tolist(), direction=r['direction'], rpm=round(r['rpm'], 1), clearance_m=clr,
                              motion='aligned GVHMR (all video frames)', estimator='moving_contacts.crank_for_motion')
                      for g, r in crank.items()})
    for w in sorted(rich.glob('vf_*')):
        vf = int(w.name[3:]); doc = json.loads((bak / w.name / 'contacts.json').read_text())
        Vk = np.load(O / 'aligned_inputs' / w.name / 'aligned_input.npz', allow_pickle=True)['verts_world'][0]
        if V is not None: kf_dev = float(np.abs(V[vf] - Vk).max())
        ped = [(c, mc.part_for_surface(man, c.get('surface_id'))) for c in doc['contacts']]; ped = [(c, pid) for c, pid in ped if pid]
        if theta is not None:
            th = float(theta[vf]); ev = (f'theta(vf) of moving_contacts.crank_for_motion over the aligned GVHMR motion ({len(eps)} pedal episodes); '
                                         f'{"inside" if x["active"][vf] else "outside (held)"} the pedal episodes')
        elif ped:  # no pedal episode in the review but a pedal contact at this keyframe: the same estimator on this keyframe alone
            feet = [(pid, reg[c['body_part']]['vertices'] if c['body_part'] in reg else c['body_patch']['vertices'], np.ones(1, bool)) for c, pid in ped]
            th = float(mc.estimate_crank(man, Vk[None], feet, clr)['theta_deg'][0]); ev = 'no pedal episode: moving_contacts.estimate_crank on this keyframe alone'
        else: th = 0.; ev = 'no pedal episode or contact: manifest rest pose'
        poses = {pid: (crank[CTRL[pid]]['poses'][pid][vf] if p['motion'].get('type') in ('carried', 'assembly') and CTRL[pid] in crank and pid in crank[CTRL[pid]]['poses']
                       else mc.pose(p, th if CTRL[pid] == g0 or q_at(pid, vf) is None else q_at(pid, vf))[0]) for pid, p in MP.items()}   # carried: the estimator's pose
        out['frames'][str(vf)] = {pid: dict(matrix_world=T.tolist(), evidence=f'{ev}; theta {th:.1f} deg, level tread (orbit_translation)') for pid, T in poses.items()}
        fit = dict(angle_deg=round(th, 1), feet=len(ped), theta_source=ev, gvhmr_vs_aligned_input_max_m=round(kf_dev, 6) if V is not None else None,
                   residual_cm={k: (None if np.isnan(v[vf]) else round(float(v[vf]), 2)) for k, v in x['residual_cm'].items()} if x else None, targets=[])
        for c, pid in ped:  # 3. target = the draft binding's tread point on the pedal posed at this keyframe
            k = (c.get('provenance', {}).get('source_point') or {}).get('source_old_keyframe'); oid = (c.get('provenance', {}).get('source_point') or {}).get('source_old_contact_id')
            b = bind.get((int(k), oid)) if k is not None and oid else None
            if b is None or b[0] != pid:
                cands = [v for v in bind.values() if v[0] == pid]; b = cands[0] if cands else (pid, None, clr); bsrc = 'first draft binding on this part' if cands else 'face centre, refine clearance'
            else: bsrc = f'draft binding of {oid} at draft frame {k}'
            old = c.get('target_position_world', c.get('target_world'))
            sole = Vk[np.asarray(c['body_patch']['vertices'])].mean(0) if c.get('body_patch', {}).get('vertices') else None
            if not MP[pid].get('contact_face') and b[1] is None and sole is not None:   # grasped part (iron, handle): nearest point of the posed box
                tgt = mc.grip_target(MP[pid], poses[pid][None], c.get('body_part'), sole[None])[0]
                bsrc = 'grasped part: draft grip point of this hand on the posed part' if (MP[pid].get('grip_points') or {}).get(c.get('body_part')) else 'grasped part: nearest point of the posed part to the limb'
            else: tgt = mc.tread_point(MP[pid], poses[pid][None], b[1], b[2])[0]
            for key in ['target_world', 'target_position_world']:
                if c.get(key) is not None: c[key] = tgt.tolist()
            moved = float(np.linalg.norm(tgt - np.asarray(old))) if old is not None else None
            c['pedal_motion'] = dict(video_frame=vf, part=pid, theta_deg=round(th, 2), old_target_world=old, old_target_source=c.get('confidence', {}).get('position'),
                                     binding=dict(surface_point_local=b[1], clearance_m=b[2], source=bsrc, frame_specs=bind_src),
                                     reason='target = draft binding tread point on the pedal posed at the crank angle of this video frame (moving_contacts, '
                                            'same estimator as the refine); a scan/agent point is not on the moving pedal', moved_cm=round(moved * 100, 1) if moved is not None else None,
                                     sole_to_target_cm=round(float(np.linalg.norm(sole - tgt)) * 100, 1) if sole is not None else None,
                                     source='video_pedal_transforms')
            fit['targets'].append([c['id'], f'{pid} theta {th:.1f}: target moved {c["pedal_motion"]["moved_cm"]} cm, sole->target {c["pedal_motion"]["sole_to_target_cm"]} cm'])
        fit['mean_dist_cm'] = round(float(np.mean([v for v in (fit['residual_cm'] or {}).values() if v is not None])), 1) if fit['residual_cm'] and any(v is not None for v in fit['residual_cm'].values()) else None
        out['fit'][str(vf)] = fit
        (w / 'contacts.json').write_text(json.dumps(doc, indent=2))
        print('PEDAL', vf, {k: v for k, v in fit.items() if k != 'theta_source'}, flush=True)
    (O / 'video_asset_transforms.json').write_text(json.dumps(out, indent=2)); print('VIDEO_ASSET_TRANSFORMS', O / 'video_asset_transforms.json')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
