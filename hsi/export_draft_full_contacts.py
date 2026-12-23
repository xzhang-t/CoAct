#!/usr/bin/env python3
"""Export authored contact intent and measured draft body geometry without fitting.

Run on a Slurm compute node. The explicit config maps plan contacts to types and
surface normal rules; geometry that is not known remains null or inferred.
"""
import hsi_paths
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

ROOT = Path(__file__).resolve().parents[1]

def read(p):
    return json.loads(Path(p).read_text())

def dump(p, value):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def skin_points(V, ids, feature, registry):
    """metadata only -- the patch's skin
    anchor(s) (align3d/contact_points.py; [] = palm / sole, centroid kept) and their draft-pose world points. center_world stays the patch
    mean; consumers use these only with optimize_frame_pose --contact_point surface / metric.contact_point 'surface'."""
    import sys
    if str(ROOT / 'align3d') not in sys.path: sys.path.append(str(ROOT / 'align3d'))
    import contact_points
    anc = contact_points.anchors(feature, ids, registry)
    return dict(surface_points=anc, surface_points_world=contact_points.points(np.asarray(V, float), np.asarray(ids), anc).tolist() if anc else None)

def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)

def tangent(v, n):
    v = np.asarray(v, float) - np.dot(v, n) * n
    return unit(v) if np.linalg.norm(v) > 1e-8 else None

def arr(v):
    return None if v is None else np.asarray(v).tolist()

def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))

def frame_matrix(n, t):
    if n is None or t is None:
        return None
    u = tangent(t, n)
    return None if u is None else np.column_stack([u, np.cross(n, u), n]).tolist()

def patch_geometry(vertices, faces, ids):
    triangles = vertices[faces]
    fn = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    # Area-weighted incident face normals, with multiplicity at patch vertices.
    weights = np.isin(faces, ids).sum(axis=1)
    vector = (fn * weights[:, None]).sum(axis=0)
    coherence = float(np.linalg.norm(vector) / max((np.linalg.norm(fn, axis=1) * weights).sum(), 1e-12))
    return unit(vector), coherence

def main(config_file):
    assert hsi_paths.on_compute(), 'Run through scripts/exec.sh'
    cfg = read(config_file)
    path = lambda key: (ROOT / cfg[key]).resolve()
    out, branch, draft = path('output_dir'), path('branch'), path('draft')
    out.mkdir(parents=True, exist_ok=True)
    specs = read(draft/'frame_specs.json')
    import moving_objects as _MO; carried = _MO.carriers(draft)   # contacts riding a moving scan fragment (the iron)
    # Carry same-draft surface assets and actual authored transforms downstream.
    # Never adopt the apparatus-only preview clock for human pose optimization.
    assets=draft/'contact_surface_assets.json'
    if assets.exists():
        from contact_surface_assets import validate,matrix_at
        assetdoc=validate(read(assets));frame_matrices={}
        for spec in specs:
            entries={}
            for part in assetdoc['parts']:
                if not part.get('motion'):continue
                controller=part['motion']['controller_id']
                if controller not in spec.get('object_transforms',{}):
                    raise ValueError(f'Missing authored transform for asset {part["id"]}, draft frame {spec["frame"]}')
                entries[part['id']]=dict(matrix_world=matrix_at(part,spec['frame'],spec['object_transforms']).tolist(),
                                        evidence=f'Actual same-draft frame_specs object transform: {controller}, frame {spec["frame"]}')
            frame_matrices[str(spec['frame'])]=entries
        transform_path=out/'scene_asset_transforms.json'
        dump(transform_path,dict(version='scene_asset_frame_transforms_v1',frame_domain='draft',units='metres',
                                 coordinate_system='world_z_up',frames=frame_matrices,
                                 source_frame_specs=str(draft/'frame_specs.json'),source_frame_specs_sha256=sha(draft/'frame_specs.json')))
        cfg['scene_assets']=str(assets.resolve());cfg['scene_asset_transforms']=str(transform_path.resolve())
    registry = read(branch/'anatomical_patch_definitions.json')
    selection = read(branch/'draft_review_selection.json')
    data = np.load(draft/'planned_motion.npz')
    assert sha(draft/'planned_motion.npz') == selection['draft_sha256']
    # A replacement has its own complete planner source; the original example
    # plan remains immutable and must not supply its old contact assignment.
    source_plan = branch/'planner/source_plan.json'
    if source_plan.exists():cfg['plan']=str(source_plan.resolve())
    full_plan = read(path('plan'))
    mode = next(m for m in full_plan['interaction_modes'] if m['id'] == cfg['mode_id'])
    assignment = next(a for a in mode['contact_assignments'] if a['id'] == cfg['assignment_id'])
    plan = mode['plan']; plan_contacts = {c['id']: c for c in plan['contacts']}
    surfaces = {s['id']: s for s in plan['surfaces']}
    choices = {cid: next(h for h in c['hypotheses'] if h['id'] == assignment['choices'][cid])
               for cid, c in plan_contacts.items()}
    vertices, faces, joints = data['vertices_world'], data['faces'], data['world_joints']
    fps = int(data['fps']); assert len(specs) == len(vertices)
    inputs = [Path(config_file).resolve(), draft/'planned_motion.npz', draft/'frame_specs.json',
              draft/'motion_report.json', branch/'anatomical_patch_definitions.json',
              branch/'draft_review_selection.json', path('plan'), path('camera'), path('scene')]
    hashes = {str(p): sha(p) for p in inputs}
    report = read(draft/'motion_report.json')
    checks = {(c['frame'], c['contact_id']): c for c in report['anatomical_contact_errors']}
    from draft_contact_coverage import complete_contact_coverage
    authored_specs=specs
    specs,coverage=complete_contact_coverage(specs,vertices,registry,choices,cfg,fps)
    dump(out/'contact_coverage.json',coverage)
    dump(out/'exported_frame_specs.json',specs)
    records, episodes, previous = [], [], {}
    max_saved_error = 0.
    for spec in specs:
        fid = spec['frame']; V = vertices[fid-1]; J = joints[fid-1]
        constraints = {c['body_point']: c for c in spec['constraints']}
        active = {}
        for c in spec['contacts']:
            cid, feature = c['id'], c['feature']; pc = plan_contacts[cid]
            hyp = choices[cid]; surface = surfaces[hyp['surface_id']]
            ids = registry[feature]['vertices']; body_center = V[ids].mean(0)
            target = np.asarray(c['target_world'], float)
            if 'contact_completion' not in c:
                check = checks[(fid, cid)]
                # the IK report's predicted_world is limb_contacts.feature_point (the skin point under CONTACT_POINT=surface / ABC_CONFIG,
                # else the patch mean); compare the same point (the patch mean failed the 1e-5 check).
                from guided_motion.limb_contacts import feature_point as _fp
                # back / gluteal are region contacts since the shared surface query (any skin point on the native triangles, the one nearest
                # the target); runtime.py computes predicted_world with target=, so the same target is passed here, else the fixed anchor is
                # compared with the nearest-skin point. (sonnet ablation sofa h0 f112 back: 0.107 mm): planned_motion.npz stores float32
                # vertices while the IK report's predicted_world came from float64; the nearest-skin region query amplified the float32
                # rounding -> recompute in float64 (gap 0.0007 mm).
                max_saved_error = max(max_saved_error, float(np.linalg.norm(np.asarray(_fp(np.asarray(V, np.float64), registry, feature, target=check['target_world']))-check['predicted_world'])))
                # Self-contacts (target on the person's own body, 'target_body_feature') are re-derived from the moving partner limb in the
                # IK report; keep the frame_specs target as a fixed point.
                assert 'target_body_feature' in c or np.allclose(target, check['target_world'], atol=1e-7, rtol=0)
            actual_n, coherence = patch_geometry(V, faces, ids)
            ctl = constraints.get(feature, {}); side = 0 if feature.startswith('left') else 1
            desired_n = desired_direction = actual_direction = None
            orientation_source = 'unknown'
            if 'palm_normal' in ctl:
                desired_n = unit(ctl['palm_normal']); desired_direction = unit(ctl['finger_direction'])
                actual_direction = unit(J[28 if side == 0 else 43] - J[20+side])
                orientation_source = 'frame_specs constraints: palm_normal and finger_direction'
            elif 'foot_rotation_world' in ctl:
                R = np.asarray(ctl['foot_rotation_world'])
                desired_n = unit(R @ np.asarray(registry[feature]['template_normal']))
                desired_direction = unit(R[:, 2]); actual_direction = unit(J[10+side] - J[7+side])
                orientation_source = 'authored foot rotation applied to the fixed anatomical template patch normal; forward column is foot heading'
            elif 'distal_direction' in c:
                desired_direction = unit(c['distal_direction']); actual_direction = unit(J[7+side] - J[4+side])
                orientation_source = 'authored knee-to-ankle distal direction; patch-facing intent inferred from support surface'
            rule = cfg['surface_normal_rules'].get(hyp['surface_id'], {})
            surface_n = None
            if rule.get('rule') == 'world_up': surface_n = np.array([0., 0., 1.])
            elif rule.get('rule') == 'world_down': surface_n = np.array([0., 0., -1.])  # support from below (instep under a roller)
            elif rule.get('rule') == 'opposite_authored_palm_normal' and desired_n is not None: surface_n = -desired_n
            elif rule.get('rule') == 'opposite_authored_patch_normal' and desired_n is not None: surface_n = -desired_n
            if c.get('surface_normal') is not None:   # author region contact (author_lib.region_support): measured sample normal
                surface_n = unit(c['surface_normal']); rule = dict(rule, evidence=(rule.get('evidence') or '')+' | measured sample normal from the author region contact')
            if desired_n is None and surface_n is not None: desired_n = -surface_n
            normal_intent = None if surface_n is None else -surface_n
            type_info = cfg['contact_types'].get(cid, {'type': 'unknown', 'evidence': 'Not specified'})
            old = previous.get(cid)
            # Contact IDs are reused across regrips/steps; preserve separate intervals.
            motion_rule=cfg.get('surface_motion_rules',{}).get(hyp['surface_id'])
            if old is None or old['last_frame'] != fid-1 or (motion_rule is None and np.linalg.norm(target-old['last_target']) > cfg['episode_split_target_jump_m']):
                episode = dict(id=f'{cid}__episode_{sum(e["contact_id"]==cid for e in episodes)+1:02d}',
                    contact_id=cid, feature=feature, surface_id=hyp['surface_id'], contact_type=type_info['type'],
                    frame_start=fid, frame_end=fid, frame_index_base=1, fps=fps,
                    time_start_s=(fid-1)/fps, time_end_exclusive_s=fid/fps,
                    source='dense draft contacts including explicitly tagged boundary-support completions; not video contact detection',
                    authored_fixed=bool(c.get('fixed')), target_positions_world=[], phases=[])
                episodes.append(episode)
            else: episode = old['episode']
            episode['frame_end'] = fid; episode['time_end_exclusive_s'] = fid/fps
            if not episode['target_positions_world'] or np.linalg.norm(target-episode['target_positions_world'][-1]) > 1e-6:
                episode['target_positions_world'].append(target.tolist())
            if spec['phase_id'] not in episode['phases']: episode['phases'].append(spec['phase_id'])
            active[cid] = dict(last_frame=fid, last_target=target, episode=episode)
            region = dict(kind='unknown_surface_extent', polygon_world=None, constraint_eligible=False)
            if surface_n is not None:
                u = tangent(desired_direction if desired_direction is not None else [1,0,0], surface_n)
                if u is None: u = tangent([0,1,0], surface_n)
                v = np.cross(surface_n, u)
                xy = np.column_stack([(V[ids]-body_center)@u, (V[ids]-body_center)@v])
                if np.linalg.matrix_rank(xy-xy.mean(0)) == 2:
                    hull = xy[ConvexHull(xy).vertices]
                    polygon = target+hull[:, 0, None]*u+hull[:, 1, None]*v
                    region = dict(kind='projected_body_patch_footprint', polygon_world=polygon.tolist(),
                        center_world=target.tolist(), normal_world=surface_n.tolist(),
                        constraint_eligible=False, verified_surface_extent=False,
                        source='actual draft body patch projected onto the inferred contact plane at the authored target',
                        limitation='Display footprint only. This is not a measured support boundary or an allowed target-motion region.')
            record = dict(id=cid, episode_id=episode['id'], draft_frame=fid, phase_id=spec['phase_id'],
                body_part=feature, body_patch=dict(vertices=ids, definition=registry[feature].get('definition'),
                    model='SMPL-X', center_world=body_center.tolist(), outward_normal_world=actual_n.tolist(),
                    normal_coherence=coherence, source='saved draft vertices and oriented incident mesh triangles',
                    **skin_points(V, ids, feature, registry)),
                object_id=surface['object_id'], surface_id=hyp['surface_id'], surface_side=hyp.get('surface_side'),
                contact_type=type_info['type'], contact_role=pc['function'], type_evidence=type_info['evidence'],
                target_position_world=target.tolist(), contact_region=region,
                # an author region contact becomes a tangent disk on its support plane, so A/B/C only closes the normal gap within
                # region_radius_m (contact_target_region.ContactTargetRegion; scoring uses the same radius)
                allowed_surface_region=dict(kind='tangent_disk_v1', center_world=target.tolist(), normal_world=surface_n.tolist(),
                    radius_m=float(c.get('region_radius_m', .15)), normal_position_tolerance_m=0., geometry_status='author_region_contact',
                    surface_extent_verified=False, original_target_preserved=True,
                    limitation='Back / buttock region contact: any point of the support plane within the radius; not a measured surface extent.')
                    if c.get('surface_normal') is not None and c.get('region_radius_m') and surface_n is not None and not c.get('target_body_feature') else None,
                **({'moving_object_id': c.get('moving_object_id') or carried[c['id']]} if c.get('moving_object_id') or c.get('id') in carried else {}),   # target carried by a moving scan object (frame_specs id, else moving_objects.carriers)
                **({'target_body_feature': c['target_body_feature'],   # self contact + its partner patch (pose_metric.partner_patch)
                    'target_body_patch': dict(vertices=list(registry[c['target_body_feature']]['vertices']), source='body contact registry')}
                   if c.get('target_body_feature') and c['target_body_feature'] in registry else
                   {'target_body_feature': c['target_body_feature']} if c.get('target_body_feature') else {}),
                surface_normal=dict(world=arr(surface_n), status='inferred' if surface_n is not None else 'unknown',
                    source=rule.get('evidence'), independently_measured=False, angular_uncertainty_deg=None),
                body_orientation=dict(actual_patch_normal_world=actual_n.tolist(),
                    authored_patch_normal_world=arr(desired_n), desired_contact_patch_normal_world=arr(normal_intent),
                    authored_direction_world=arr(desired_direction), actual_direction_world=arr(actual_direction),
                    desired_frame_world=frame_matrix(normal_intent, desired_direction),
                    actual_frame_world=frame_matrix(actual_n, actual_direction),
                    matrix_columns=['tangent_u','tangent_v','outward_body_patch_normal'], source=orientation_source,
                    twist_constraint='authored tangent reference' if desired_direction is not None else 'unconstrained',
                    distal_direction_world=c.get('distal_direction')),
                grasp=dict(authored_finger_curl_deg=spec.get('finger_curl',[None,None])[side],
                    actual_finger_wrap_verified=False, object_axis_world=None,
                    note='Finger direction is not an independently measured rail axis.') if type_info['type']=='grasp' else None,
                motion_relation=dict(authored=motion_rule.get('relation') if motion_rule else 'fixed' if c.get('fixed') else 'unspecified', coordinate_frame='world',
                    object_motion=motion_rule if motion_rule else 'static in this draft', sliding_verified=False, episode_id=episode['id']),
                confidence=dict(contact_existence='authored intent, not independently verified',
                    contact_type='plan and draft supported', position=c.get('geometry_status','unknown'),
                    surface_normal='inferred' if surface_n is not None else 'unknown',
                    body_orientation='measured from saved mesh', surface_region='unknown',
                    anatomical_identity='explicit authored patch; not independently confirmed'),
                uncertainty=[pc.get('uncertainty',''),hyp.get('approximate_contact_location',{}).get('uncertainty',''),
                    'Region extent, friction, forces and load capacity are not verified.'],
                diagnostics=dict(position_error_m=float(np.linalg.norm(body_center-target)),
                    normal_misalignment_deg=angle(actual_n,normal_intent) if normal_intent is not None else None,
                    authored_normal_error_deg=angle(actual_n,desired_n) if desired_n is not None else None,
                    note='Normal-angle diagnostics are relative to inferred contact intent, not a measured scene normal.'),
                solver=dict(consumed_by_existing_stage_ab=False, constraint_strength='not_assigned',
                    supported_intent_terms=['position','surface_normal','orientation',type_info['type']],
                    reason='Export and visualization only; current point-target solver has not been migrated.'),
                provenance=dict(source_kind='motion_draft', source_frame=fid, plan_contact_id=cid,
                    plan_hypothesis_id=hyp['id'], evidence=c.get('evidence',''), source_files_sha256='provenance.json'))
            records.append(record)
            for name in ['surface_asset_id','surface_point_local','surface_clearance_m']:
                if name in c:record[name]=c[name]
            if c.get('surface_grounding_history'):
                record['provenance']['surface_grounding_history']=c['surface_grounding_history']
            if c.get('surface_distance_exception'):
                record['provenance']['surface_distance_exception']=c['surface_distance_exception']
                record['confidence']['surface_geometry']='unverified: insufficient scene evidence for reliable completion'
                record['uncertainty'].append('Off-surface target explicitly allowed; preserve the target, do not fabricate support geometry. Body-to-target constraints remain active.')
            if 'contact_completion' in c:
                record['provenance']['contact_completion']=c['contact_completion']
                record['confidence']['contact_existence']='inferred boundary support; not independently verified'
                record['uncertainty'].append('Small nonzero body-to-plane gap retained; this export does not move the body.')
        previous = active
    by_episode = {e['id']: e for e in episodes}
    for r in records:
        e = by_episode[r['episode_id']]
        r['active_interval'] = {k:e[k] for k in ['frame_start','frame_end','frame_index_base','fps','time_start_s','time_end_exclusive_s']}
    for e in episodes:
        e['target_spread_m'] = float(np.linalg.norm(np.asarray(e['target_positions_world'])-e['target_positions_world'][0],axis=1).max())
        e['fixed_position_consistent'] = e['target_spread_m'] <= 1e-5
    # region contacts (back / gluteal) re-run the nearest- skin query, which is float-noisy at ~1e-5 m; 1e-4 m (0.1 mm, the bake_video
    # skinning tolerance) still catches a real mismatch.
    assert max_saved_error < 1e-4, max_saved_error
    dense_frames=[]
    for spec,row in zip(specs,coverage['frames']):
        fid=spec['frame'];entry=dict(draft_frame=fid,phase_id=spec['phase_id'],action=spec['action'],
            contact_status=row['status'],no_contact_reason=row['no_contact_reason'],contacts=[r for r in records if r['draft_frame']==fid])
        dump(out/'frames'/f'frame_{fid:04d}.json',entry);dense_frames.append(entry)
    selected_frames=[]
    for fid in selection['selected_frames']:
        contacts=[r for r in records if r['draft_frame']==fid]
        name=f'frame_{fid:04d}'
        trimesh.Trimesh(vertices[fid-1],faces,process=False).export(out/f'{name}.ply')
        entry=dict(draft_frame=fid,phase_id=specs[fid-1]['phase_id'],action=specs[fid-1]['action'],
                   mesh=f'{name}.ply',contact_status=coverage['frames'][fid-1]['status'],contacts=contacts)
        dump(out/f'{name}.json',entry);selected_frames.append(entry)
    result=dict(schema_version='full_contact_v1',source_kind='motion_draft',example=cfg['example'],
        hypothesis=cfg['hypothesis'],world_units='metres',world_up=[0,0,1],fps=fps,frame_index_base=1,
        frame_count=len(specs),representative_frames=selection['selected_frames'],episodes=episodes,
        records=records,frames=dense_frames,contact_coverage_summary={k:v for k,v in coverage.items() if k!='frames'},
        scope='Dense per-frame contacts, conservative boundary-support completion and explicit unresolved/intentional no-contact states',
        limitations=['Surface normals in this adapter are inferred from semantic support assumptions or authored hand orientation.',
            'Patch footprints do not establish actual surface boundaries or allowable target regions.',
            'Neither contact forces nor grasp wrapping is verified. No pose generation or optimization was performed.'])
    for key in ['scene_assets','scene_asset_transforms']:
        if cfg.get(key):result[key]=cfg[key]
    dump(out/'full_contacts.json',result)
    # Adapter consumed by verify_video_contact_reuse; dense original intervals
    # remain available, including inferred boundary records with provenance.
    audit_frames=[]
    for entry in dense_frames:
        audit_frames.append(dict(frame=entry['draft_frame'],phase=entry['phase_id'],action=entry['action'],contact_status=entry['contact_status'],
            contacts=[dict(contact_id=r['id'],feature=r['body_part'],target_world=r['target_position_world'],
                geometry_status=r['confidence']['position'],evidence=r['provenance']['evidence'],
                completion=r['provenance'].get('contact_completion')) for r in entry['contacts']]))
    dump(out/'contacts_source.json',dict(example=cfg['example'],hypothesis=cfg['hypothesis'],source_draft=str(draft),
        exported_frame_specs=str(out/'exported_frame_specs.json'),selection=selection['selected_frames'],frames=audit_frames,
        contact_coverage_complete=coverage['complete'],coverage_report=str(out/'contact_coverage.json'),
        scope='Dense draft contacts with explicit boundary inference, suitable as hypotheses for video verification'))
    dump(out/'viewer_data.json',dict(frames=selected_frames,episodes=episodes,summary=dict(
        draft_frames=len(specs),representatives=len(selected_frames),episodes=len(episodes),contact_records=len(records))))
    shutil.copy2(path('camera'),out/'camera.json');shutil.copy2(path('scene'),out/'scene.ply')
    dump(out/'config.json',cfg)
    dump(out/'provenance.json',dict(inputs_sha256=hashes,source_draft=str(draft),export_script=str(Path(__file__).resolve()),
        export_script_sha256=sha(__file__),command=['python',str(Path(__file__).resolve()),'--config',str(Path(config_file).resolve())],
        normal_convention='Scene outward normal points into free space. A contacting outward skin normal should oppose it.',
        output_is_export_of_existing_draft=True,new_target_generation=bool(coverage['completed_frames']),new_pose_optimization=False,
        contact_completion_source='Current-frame body geometry and neighboring same-phase authored planes; historical input files unchanged',
        contact_coverage_module_sha256=sha(Path(__file__).with_name('draft_contact_coverage.py'))))
    assert all(sha(p)==h for p,h in hashes.items()),'Input changed during export'
    validation=dict(frame_count=len(specs),selected_frames=selection['selected_frames'],episodes=len(episodes),
        contact_records=len(records),max_saved_patch_center_difference_m=max_saved_error,source_hashes_unchanged=True,
        authored_contact_count=sum(len(s['contacts']) for s in authored_specs),
        completed_contact_count=sum(len(s['contacts']) for s in specs)-sum(len(s['contacts']) for s in authored_specs),
        input_contact_count_matches=sum(len(s['contacts']) for s in authored_specs)==len(records),
        exported_contact_count_matches=sum(len(s['contacts']) for s in specs)==len(records),
        every_frame_has_explicit_contact_state=True,contact_coverage_complete=coverage['complete'],
        unresolved_keyframes=[f for f in coverage['unresolved_frames'] if f in selection['selected_frames']],
        unresolved_non_keyframes=[f for f in coverage['unresolved_frames'] if f not in selection['selected_frames']],
        all_contact_types_present=all(r['contact_type']!='unknown' for r in records),
        no_independently_measured_surface_normals_claimed=True,
        max_position_error_m=max((r['diagnostics']['position_error_m'] for r in records),default=0.),
        max_normal_misalignment_deg=max((r['diagnostics']['normal_misalignment_deg'] or 0 for r in records),default=0.))
    dump(out/'validation.json',validation)
    print(json.dumps(validation,indent=2),flush=True)
    # Only keyframes (what fitting and A/B/C use) block; unresolved non-keyframes stay recorded in contact_coverage.json and
    # validation.json.
    if validation['unresolved_keyframes'] and not cfg.get('allow_unresolved_contact_frames',False):
        raise RuntimeError('Unresolved contact coverage on keyframes '+str(validation['unresolved_keyframes'])+'; inspect contact_coverage.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    main(p.parse_args().config)
