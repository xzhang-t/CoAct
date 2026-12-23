"""Numerical draft -> five-target-fit regressions; hints, never rejection gates.

Uses the common contact and effective-penetration metrics on the same scene and
unchanged contacts. No rendering, VLM, optimizer, or implicit joint restoration.
"""
import json
import math
from pathlib import Path

from hsi import abc_config


def compare(before, after, config=None):
    cfg = config or abc_config.load(abc_config.path() or abc_config.DEFAULT)
    policy = cfg['fit_regression']; metric = cfg['metric']
    relative = float(policy['min_relative_increase'])
    absolute = float(policy['min_increase_in_tolerances'])
    if not math.isfinite(relative) or not math.isfinite(absolute) or relative <= 0 or absolute <= 0:
        raise ValueError('Fit regression thresholds must be finite and positive')
    old, new = before.get('unified', before), after.get('unified', after)
    rows = []

    def add(kind, identity, measure, a, b, tolerance):
        a, b, tolerance = float(a), float(b), float(tolerance)
        if not all(math.isfinite(x) for x in (a, b, tolerance)) or min(a, b) < 0 or tolerance <= 0:
            raise ValueError(f'Invalid {kind} metric for {identity}')
        delta = b - a
        substantial = (b > tolerance or not policy.get('require_after_above_tolerance', True)) and delta >= absolute * tolerance and delta >= relative * a
        rows.append(dict(kind=kind, id=identity, measure=measure, before_cm=a, after_cm=b,
            delta_cm=round(delta, 6), tolerance_cm=tolerance,
            delta_in_tolerances=round(delta/tolerance, 6),
            relative_increase=None if a == 0 else round(delta/a, 6),
            from_zero=a == 0, substantial=substantial))

    def index_contacts(items):
        indexed = {}
        for c in items:
            key = c.get('id') or c.get('feature') or c.get('body_part')
            if not key or key in indexed: raise ValueError('Contact comparison requires unique stable identities')
            indexed[key] = c
        return indexed

    left, right = index_contacts(old['contacts']), index_contacts(new['contacts'])
    if left.keys() != right.keys(): raise ValueError('Compare fits against the same contact set')
    for key, b in right.items():
        a = left[key]
        if bool(a.get('surface_distance_exception')) != bool(b.get('surface_distance_exception')):
            raise ValueError('Surface exception changed between compared poses')
        exception = bool(b.get('surface_distance_exception'))
        field, tol = ('position_error_cm', 'body_target_tol_cm') if exception else ('normal_gap_cm', 'normal_tol_cm')
        for value, tolerance in [(field, tol), ('tangential_cm', 'tangential_tol_cm')]:
            if a[tolerance] != b[tolerance]: raise ValueError('Contact tolerance changed between compared poses')
            add('contact', key, value, a[value], b[value], b[tolerance])
    # Effective depth includes the same support/contact allowances as A/B/C.
    for part in sorted(set(old.get('parts_depth_cm', {})) | set(new.get('parts_depth_cm', {}))):
        add('penetration', part, 'effective_depth_cm', old.get('parts_depth_cm', {}).get(part, 0),
            new.get('parts_depth_cm', {}).get(part, 0), metric['scene_cm'])
    for limb in sorted(set(old['limbs']) | set(new['limbs'])):
        if limb not in old['limbs'] or limb not in new['limbs']: raise ValueError('Limb inventory changed')
        add('limb_penetration', limb, 'effective_depth_cm', old['limbs'][limb]['depth_cm'],
            new['limbs'][limb]['depth_cm'], metric['scene_cm'])
    for part in sorted(set(old.get('feet_below_floor_cm', {})) | set(new.get('feet_below_floor_cm', {}))):
        add('floor_penetration', part, 'depth_cm', old.get('feet_below_floor_cm', {}).get(part, 0),
            new.get('feet_below_floor_cm', {}).get(part, 0), metric['feet_below_floor_cm'])
    substantial = sorted([r for r in rows if r['substantial']], key=lambda r: -r['delta_in_tolerances'])
    return dict(version=policy['version'], status='completed', policy=policy, metrics=rows,
        substantial_regressions=substantial, consider_fixed_joints=bool(substantial),
        next_action='director_consider_minimal_fixed_joints' if substantial else 'continue_pure_fit',
        automatic_keep_joints=[], whole_draft_retry_allowed=False, vlm_calls=0,
        note='Numerical regression is a hint, not proof that an input rotation is valid. Small changes are accepted.')


def inspect(source, fitted, model, scene_mesh, scene_sdf, contacts, out, *, floor_z=None):
    """Write a same-frame comparison using the existing shared metric implementation."""
    import numpy as np
    import torch
    import trimesh
    import pose_metric
    from scene_sdf import SceneSDF
    from hsi.keyframe_repair.common import JOINTS, realize
    from scipy.spatial.transform import Rotation

    source, fitted, out = Path(source), Path(fitted), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    original, fit = dict(np.load(source, allow_pickle=True)), dict(np.load(fitted, allow_pickle=True))
    doc = json.loads(Path(contacts).read_text())
    if 'scene_bundle_path' in fit:
        bundle = json.loads(Path(str(fit['scene_bundle_path'].item())).read_text())
        scene_mesh = bundle['collision_mesh_path']
    elif 'scene_mesh_path' in fit:
        scene_mesh = str(fit['scene_mesh_path'].item())
    cfg = abc_config.load(abc_config.path() or abc_config.DEFAULT); metric = cfg['metric']
    mesh = trimesh.load(scene_mesh, process=False); scene = pose_metric.Scene.from_mesh(mesh)
    # A scan-only SDF must never masquerade as the completed frame scene's SDF.
    use_sdf = scene_sdf
    if 'scene_bundle_path' in fit: use_sdf = None
    sdf = SceneSDF(use_sdf, device='cuda' if torch.cuda.is_available() else 'cpu') if use_sdf else None   # GPU
    labels = JOINTS + ['jaw', 'left_eye', 'right_eye'] + ['left_hand']*15 + ['right_hand']*15
    lbs = model.lbs_weights.detach().cpu().numpy()
    part = np.asarray([labels[i] for i in lbs.argmax(1)])
    results = []
    for z in (original, fit):
        vertices, _ = realize(model, z)
        signed = sdf.query(torch.as_tensor(vertices, dtype=torch.float32, device=sdf.origin.device)).cpu().numpy() if sdf else None
        results.append(pose_metric.evaluate(vertices, model.faces, scene, signed, doc['contacts'],
            metric, part_labels=part, floor_z=floor_z))
    report = compare(*results, cfg)
    parents = model.parents.detach().cpu().numpy()
    def chain(index):
        names = []
        while index > 0:
            if index < len(JOINTS): names.append(JOINTS[index])
            index = int(parents[index])
        return names
    influences = {}
    for c in doc['contacts']:
        vertices = c.get('vertices', (c.get('body_patch') or {}).get('vertices', []))
        if vertices:
            influence = lbs[np.asarray(vertices, dtype=int)].mean(0)
            index = int(influence.argmax())
            influences[c.get('id') or c.get('body_part')] = dict(
                dominant_body_joint=labels[index], ancestor_chain=chain(index))
    rotation = np.degrees((Rotation.from_rotvec(np.asarray(fit['body_pose']).reshape(21, 3)) *
                          Rotation.from_rotvec(np.asarray(original['body_pose']).reshape(21, 3)).inv()).magnitude())
    report.update(source=str(source), fitted_pose=str(fitted), contacts=str(contacts),
        scene_mesh=str(scene_mesh), scene_sdf=str(use_sdf) if use_sdf else None,
        sdf_note='Frame bundle uses its actual collision mesh; scan-only SDF omitted' if use_sdf is None else None,
        before=results[0], after=results[1], contact_joint_context=influences,
        joint_rotation_change_deg=dict(zip(JOINTS[1:], map(float, rotation))),
        root_translation_change_cm=float(np.linalg.norm(np.asarray(fit['transl'])-np.asarray(original['transl'])))*100,
        root_rotation_change_deg=float(np.degrees((Rotation.from_rotvec(np.asarray(fit['global_orient']).reshape(3)) *
            Rotation.from_rotvec(np.asarray(original['global_orient']).reshape(3)).inv()).magnitude())),
        protected_from_automatic_restore=['neck', 'head', 'left_wrist', 'right_wrist'],
        attribution_note='Affected patches and ancestors are context, not a causal or mandatory keep list.')
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def summary(report):
    return {k: report[k] for k in ('status', 'consider_fixed_joints', 'next_action', 'substantial_regressions',
        'contact_joint_context', 'source', 'fitted_pose', 'contacts', 'root_translation_change_cm', 'root_rotation_change_deg', 'error') if k in report}
