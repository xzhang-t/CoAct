"""Complete -> ground -> check, with one bounded local pass per draft attempt.

Only selected contact realizations and their procedural poses may change. No
motion author is called, no contact identity/phase is replaced, and no body target
is passed to the geometry predictor. Insufficient scene evidence may explicitly
retain an off-surface target; other unresolved cases retain a failed verdict.
"""
import hsi_paths
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hsi.canonical_motion.model_stages import dump, invoke
from hsi.contact_surface_assets import matrix_at, query_surface, contact_world, validate as validate_assets, export_assets
from hsi.guided_motion import surface_repair_policy as policy
from hsi.guided_motion.review_scope import select_review
from hsi.guided_motion.target_surface import keyframe_target_gaps, surface_meshes
from hsi import context_views


def read(path):
    return json.loads(path.read_text())

class SkipCompletion(Exception):
    pass


SEVERE_RADIUS_M = float(os.environ.get('SEVERE_GAP_RADIUS_M', 0.10))
SEVERE_MIN_COVER = float(os.environ.get('SEVERE_GAP_MIN_COVER', 0.25))


def severity(scene, points):
    """a failing target is a SEVERE gap when the real scan covers less than SEVERE_MIN_COVER of a disc of radius
    SEVERE_RADIUS_M around it (scan triangle area with centres within the radius / pi r^2). Otherwise the surface is locally present
    (a small hole or an offset target) and grounding on the existing scan suffices -- no completion call."""
    inputs = read(Path(scene)/'inputs.json'); scan = trimesh.load(inputs['mesh_source'], process=False)
    if isinstance(scan, trimesh.Scene): scan = scan.to_geometry()
    C, A = scan.triangles_center, scan.area_faces; disc = np.pi*SEVERE_RADIUS_M**2; out = []
    for q in points:
        cover = float(A[np.linalg.norm(C-np.asarray(q, float), axis=1) <= SEVERE_RADIUS_M].sum()/disc)
        out.append(dict(target_world=[round(float(x), 4) for x in q], scan_cover=round(cover, 3), severe=cover < SEVERE_MIN_COVER))
    return out



def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene_fingerprint(scene):
    return {name: sha(scene/name) if (scene/name).exists() else None
            for name in ['frame_specs.json', 'motion_spec.json', 'contact_surface_assets.json']}


def merge_assets(old, predicted, frames):
    """Add only new IDs; never replace existing geometry or invent motion timing."""
    merged = copy.deepcopy(old or dict(predicted, parts=[]))
    existing = {p['id'] for p in merged['parts']}; skipped = []
    for part in predicted['parts']:
        reason = None
        if part['id'] in existing:
            reason = 'Existing same-run asset retained; ID collision is not authority to replace geometry.'
        elif part.get('motion') and any(not {part['id'], part['motion']['controller_id']} & set(f.get('object_transforms', {})) for f in frames):
            reason = 'No actual draft transform for this moving part; preview motion is not usable.'
        if reason:
            skipped.append(dict(id=part['id'], reason=reason)); continue
        merged['parts'].append(copy.deepcopy(part)); existing.add(part['id'])
    validate_assets(merged)
    return merged, skipped


# besides the nearest band, each scan part offers up to OPEN_MAX "open_surface" candidates -- flat (neighbour normals within OPEN_FLAT_DEG
# inside OPEN_FLAT_R) and unobstructed (nothing within OPEN_CLEAR_M along the normal), OPEN_SPREAD_M apart, nearest first. Geometry only;
# the model still decides.
OPEN_MAX, OPEN_SPREAD_M, OPEN_FLAT_R, OPEN_FLAT_DEG, OPEN_CLEAR_M, OPEN_RAYS, OPEN_PLANE_W = 6, .12, .08, 15., .15, 300, 2.


def open_surface_points(mesh, ii, near, distances, target):
    tri = mesh.triangles[ii]; nrm = mesh.face_normals[ii]; cen = tri.mean(1); area = mesh.area_faces[ii]
    tree = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(cen); cos = np.cos(np.radians(OPEN_FLAT_DEG))
    lo, hi = cen.min(0) - OPEN_CLEAR_M, cen.max(0) + OPEN_CLEAR_M; t = mesh.triangles
    keep = np.flatnonzero(((t.max(1) >= lo) & (t.min(1) <= hi)).all(1)); ray = mesh.submesh([keep], append=True).ray
    # Rank by distance + OPEN_PLANE_W x the target's offset from the candidate's plane: the authored height/plane is usually right
    # when only the xy is blocked, so same-plane patches (open floor) come before the blocking object's own flat faces.
    off = np.abs(np.einsum('ij,ij->i', nrm, target - near)); out = []; rays = 0
    for j in np.argsort(distances + OPEN_PLANE_W * off):
        if distances[j] > .6: continue
        if any(np.linalg.norm(near[j] - near[k]) < OPEN_SPREAD_M for k in out): continue
        nb = tree.query_ball_point(cen[j], OPEN_FLAT_R)
        if len(nb) < 3 or area[nb][(nrm[nb] @ nrm[j]) >= cos].sum() < .8 * area[nb].sum(): continue
        rays += 1
        if rays > OPEN_RAYS: break
        hit, _, _ = ray.intersects_location([near[j] + .005 * nrm[j]], [nrm[j]], multiple_hits=False)
        if len(hit) and np.linalg.norm(hit[0] - near[j]) < OPEN_CLEAR_M: continue
        out.append(j)
        if len(out) == OPEN_MAX: break
    return out


def candidates(scene, spec, frames, gaps, assets, all_contacts=False):
    """Finite actual geometry candidates; nearest union point is never a decision.

    The model selects a supported intended surface using the original image and
    plan. Each candidate point is computed on an actual triangle or designated
    asset face. It cannot author a free-space point to satisfy the check.
    """
    rows = [r for r in gaps['contacts'] if all_contacts or r['gap_m'] >= policy.HARD_M or not np.isfinite(r['gap_m'])]
    keyed = {p['frame']: p for p in frames}; result = []
    for f, parts in surface_meshes(scene, spec, frames, sorted({r['frame'] for r in rows}), assets):
        for row in [r for r in rows if r['frame'] == f]:
            p = np.asarray(row['target_world'], float); opts = []
            for part in parts:
                common = dict(source_id=part['id'], geometry_status=part['kind'], evidence=part['evidence'])
                if 'asset' in part:
                    a = part['asset']; transforms = keyed[f].get('object_transforms', {})
                    q = query_surface(a, p[None], f, transforms)['projection_world'][0]
                    T = matrix_at(a, f, transforms); local = (q-T[:3, 3]) @ T[:3, :3]
                    if np.linalg.norm(q-p) <= .6:
                        opts.append(dict(common, target_world=q.tolist(), surface_asset_id=a['id'], surface_point_local=local.tolist(), designated_face=a['contact_face']))
                else:
                    tri = part['mesh'].triangles
                    ii = np.flatnonzero(((tri.max(1) >= p-.6) & (tri.min(1) <= p+.6)).all(1))
                    if not len(ii): continue
                    near = trimesh.triangles.closest_point(tri[ii], np.broadcast_to(p, (len(ii), 3)))
                    distances = np.linalg.norm(near-p, axis=1); chosen = []
                    for j in np.argsort(distances):
                        if distances[j] > .6: break
                        # Spatial diversity avoids showing twelve tessellations of the same point.
                        if any(np.linalg.norm(near[j]-near[k]) < .015 for k in chosen): continue
                        chosen.append(j)
                        opts.append(dict(common, target_world=near[j].tolist(), triangle_world=tri[ii[j]].tolist(), triangle_index=int(ii[j])))
                        if len(chosen) == 12: break
                    if part['kind'] == 'measured':
                        for j in open_surface_points(part['mesh'], ii, near, distances, p):
                            if j in chosen: continue
                            opts.append(dict(common, band='open_surface', target_world=near[j].tolist(), triangle_world=tri[ii[j]].tolist(),
                                             triangle_index=int(ii[j]), surface_normal_world=np.round(part['mesh'].face_normals[ii[j]], 3).tolist()))
            for i, opt in enumerate(opts): opt['id'] = f"f{f}:{row['contact_id']}:{i}"
            result.append(dict(frame=f, contact_id=row['contact_id'], original_target_world=row['target_world'], candidates=opts))
    return result


# every grounding request lists the other same-frame scene contacts (feature, target, fixed) and each candidate's distances to them;
# CONFLICT_M = closer than any legitimate same-frame pair seen in earlier drafts (feet together 7.7 cm, palm next to knee 5.4 cm only
# when it was already authored that way).
CONFLICT_M = .06
CONDITION_NOTE = ('Each failed contact also lists same_frame_contacts (the other scene contacts of that frame, their current targets, fixed flags) and every '
                  'candidate gives distance_to_same_frame_contacts_m. Treat them as conditions: the chosen target must form a physically plausible configuration '
                  'with them (two contact patches cannot occupy the same spot, e.g. both soles on one point), consistent with the plan.\n')


def frame_scene_contacts(frames, f):
    p = next(x for x in frames if x['frame'] == f)
    return [c for c in p.get('contacts', []) if not c.get('target_body_feature') and c.get('target_world') is not None]


def add_conditions(choices, frames, requested=None):
    keys = requested or {(r['frame'], r['contact_id']) for r in choices}
    for r in choices:
        others = [c for c in frame_scene_contacts(frames, r['frame']) if c['id'] != r['contact_id']]
        r['same_frame_contacts'] = [dict(contact_id=c['id'], feature=c['feature'], target_world=[round(float(x), 4) for x in c['target_world']], fixed=bool(c.get('fixed')),
                                         also_requested=(r['frame'], c['id']) in keys) for c in others]
        for c in r['candidates']:
            d = sorted((float(np.linalg.norm(np.subtract(c['target_world'], o['target_world']))), o['id']) for o in others)
            c['distance_to_same_frame_contacts_m'] = {i: round(x, 3) for x, i in d[:3]}
    return choices


def pair_conflicts(before_frames, after_frames, keys):
    """Pairs (moved contact, other same-frame contact) closer than CONFLICT_M after grounding that were not that close before."""
    out = []; seen = set()
    for f, cid in sorted(keys):
        a = {c['id']: c for c in frame_scene_contacts(after_frames, f)}; b = {c['id']: c for c in frame_scene_contacts(before_frames, f)}
        if cid not in a: continue
        for oid, o in a.items():
            if oid == cid or (f, tuple(sorted((cid, oid)))) in seen: continue
            d = float(np.linalg.norm(np.subtract(a[cid]['target_world'], o['target_world'])))
            d0 = float(np.linalg.norm(np.subtract(b[cid]['target_world'], b[oid]['target_world']))) if cid in b and oid in b else np.inf
            if d < CONFLICT_M and d0 >= CONFLICT_M:
                seen.add((f, tuple(sorted((cid, oid))))); out.append(dict(frame=f, contact_ids=sorted([cid, oid]), distance_m=round(d, 4), original_distance_m=round(d0, 4)))
    return out


def validate_grounding(proposal, choices, plan):
    requests = {(r['frame'], r['contact_id']): r for r in choices}; seen = set()
    planned = {c['id']: c for c in plan['contacts']}
    for r in proposal['contacts']:
        key = (r['frame'], r['contact_id'])
        assert key in requests and key not in seen, 'Cover each failed frame/contact once; do not change other contacts'
        seen.add(key)
        assert r['evidence'].strip(), 'Explain intended object/surface side or why grounding is unresolved'
        exception = r.get('unresolved_reason') == 'insufficient_scene_evidence'
        if r.get('candidate_id') is None and not exception: continue
        surfaces = {h['surface_id'] for h in planned[r['contact_id']].get('hypotheses', []) if h.get('surface_id')}
        if planned[r['contact_id']].get('surface_id'): surfaces.add(planned[r['contact_id']]['surface_id'])
        assert surfaces and r.get('intended_surface_id') in surfaces, 'Preserve the planned contact surface'
        if exception:
            assert r.get('candidate_id') is None, 'Missing-evidence exception retains the original target'
            assert all(isinstance(r.get(k), str) and r[k].strip() for k in ['missing_evidence', 'why_completion_unreliable']), 'Explain missing scene evidence and why reliable completion is unavailable'
            assert r.get('known_surface_contradiction') is False, 'Known contradictory geometry cannot use a missing-evidence exception'
            continue
        assert r['candidate_id'] in {c['id'] for c in requests[key]['candidates']}, 'Select a supplied geometry point'
        assert r.get('same_object_and_side') is True, 'A nearby different object/side is not a repair'
    assert seen == set(requests), 'Record unresolved contacts explicitly'


def apply_grounding(frames, choices, proposal):
    """Narrow patch: coordinates/binding only, preserving directions and identity."""
    out = copy.deepcopy(frames); keyed = {p['frame']: p for p in out}
    options = {c['id']: c for r in choices for c in r['candidates']}; revisions = []
    for r in proposal['contacts']:
        if r.get('candidate_id') is None: continue
        q = options[r['candidate_id']]; p = keyed[r['frame']]
        c = next(c for c in p['contacts'] if c['id'] == r['contact_id']); old = copy.deepcopy(c)
        # Remove stale bindings (they would otherwise silently undo a scan correction).
        for k in ['surface_asset_id', 'surface_point_local', 'surface_clearance_m']: c.pop(k, None)
        c.update(target_world=q['target_world'], geometry_status=q['geometry_status'])
        if q.get('surface_asset_id'):
            c.update(surface_asset_id=q['surface_asset_id'], surface_point_local=q['surface_point_local'], surface_clearance_m=0.)
        provenance = dict(frame=p['frame'], contact_id=c['id'], phase_id=p['phase_id'], original_contact=old,
                          revised_target_world=q['target_world'], geometry_candidate=q, evidence=r['evidence'],
                          intended_surface_id=r['intended_surface_id'], target_changed=not np.allclose(old['target_world'],q['target_world'],atol=1e-9,rtol=0),
                          reason='Same-run surface grounding correction; not a body-fit target revision')
        c.setdefault('surface_grounding_history', []).append(copy.deepcopy(provenance))
        # Keep the four-limb author controls consistent with a directly targeted feature.
        # Other features are handled by the existing anatomical IK feedback.
        for control in p.get('constraints', []):
            if control.get('body_point') == c['feature']:
                control['target_world'] = copy.deepcopy(c['target_world'])
        revisions.append(provenance)
    return out, revisions


def apply_evidence_exceptions(frames, proposal, completion, grounding_source):
    """Only a completed evidence inspection can authorize this narrow exception.

    Invocation errors or absent candidates by themselves establish no evidence
    exception. Coordinates, directions, identity and plan lock are unchanged.
    """
    exceptions = []
    if completion.get('inspected') is not True: return exceptions
    keyed = {p['frame']: p for p in frames}
    for r in proposal['contacts']:
        if r.get('candidate_id') is not None or r.get('unresolved_reason') != 'insufficient_scene_evidence': continue
        frame = keyed[r['frame']]; contact = next(c for c in frame['contacts'] if c['id'] == r['contact_id'])
        e = dict(version=policy.EXCEPTION_VERSION, reason='insufficient_scene_evidence',
                 frame=frame['frame'], phase_id=frame['phase_id'], contact_id=contact['id'], feature=contact['feature'],
                 target_world=copy.deepcopy(contact['target_world']), intended_surface_id=r['intended_surface_id'],
                 evidence=r['evidence'], missing_evidence=r['missing_evidence'], why_completion_unreliable=r['why_completion_unreliable'],
                 known_surface_contradiction=r['known_surface_contradiction'], completion_inspected=True,
                 completion_source=completion['source'], grounding_source=str(grounding_source), surface_verified=False)
        if not policy.valid_exception(e, frame, contact): raise ValueError('Invalid missing-scene-evidence exception')
        contact['surface_distance_exception'] = copy.deepcopy(e); exceptions.append(e)
    return exceptions


def realize(scene, frames, revisions, registry, destination):
    """Run the original FK/IK on affected frames, copying every other saved pose."""
    from hsi.guided_motion.runtime import solve_pose
    with np.load(Path(hsi_paths.smplx('male')), allow_pickle=True) as archive:
        model = {k: archive[k] for k in ['v_template', 'f', 'J_regressor', 'kintree_table', 'posedirs', 'weights']}
    with np.load(scene/'planned_motion.npz') as source: arrays = {k: source[k].copy() for k in source.files}
    motion = read(scene/'motion_report.json'); changed = {r['frame'] for r in revisions}
    for key in ['all_constraint_errors', 'anatomical_contact_errors']:
        motion[key] = [r for r in motion[key] if r['frame'] not in changed]
    for p in frames:
        if p['frame'] not in changed: continue
        r = solve_pose(model, p, registry); i = p['frame']-1
        for key, value in dict(local_rotations=r['local'], global_rotations=r['global_rotations'][0], world_joints=r['joints'], vertices_world=r['vertices'], corrected_template=r['corrected_template'], pelvis_world=r['joints'][0]).items():
            arrays[key][i] = value
        motion['all_constraint_errors'].extend(dict(frame=p['frame'], **e) for e in r['constraint_errors'])
        motion['anatomical_contact_errors'].extend(dict(frame=p['frame'], **e) for e in r['anatomical_contact_errors'])
    motion['max_target_error_m'] = max([r['error_m'] for r in motion['all_constraint_errors']] or [0.])
    motion['contact_max_error_m'] = max([r['error_m'] for r in motion['anatomical_contact_errors']] or [0.])
    motion['surface_repair_frames'] = sorted(changed)
    np.savez_compressed(destination/'planned_motion.npz', **arrays)
    dump(destination/'motion_report.json', motion)
    return arrays


GROUNDING_PROMPT = '''Repair only the listed representative contact targets, using the original scene image, calibration, current semantic plan and supplied geometry candidates.
Completion has already been attempted from independent scene evidence. Choose a candidate on the SAME planned object and contact-surface SIDE. Distances only propose candidates; the closest point may be a wrong rung, opposite face or background. Check image, metric triangle/face and semantic evidence. Do not choose it merely because it is closest, or move a fixed target to accommodate a body pose. Preserve contact ID, anatomical feature, phase, mechanism, normals and directions. Fixed and adjustable contacts both require correct surface grounding. Original targets will remain in the revision history.
Candidates with band="open_surface" are farther points on flat, unobstructed patches of the same scan (offered because the nearest triangles can be the base or skirt of an object standing on the intended surface); choose one when the original target lies inside or under another object and the patch is on the intended surface, keeping the move as small as the plan allows.
Candidate points lie on actual original scan triangles, completed designated faces or explicitly inferred authored proxies at the actual frame transform. They are not all semantically valid. If no candidate represents the intended surface, return candidate_id=null with a reason; never fabricate geometry or choose a different contact. No whole motion rewrite.
EXCEPTION allowed: if original image/scan evidence is insufficient to reliably complete the intended surface, a contact may remain OFF the available surface at its original target. This applies to fixed and adjustable contacts. For that case return candidate_id=null, unresolved_reason="insufficient_scene_evidence", intended_surface_id, missing_evidence (specify what the image/scan cannot establish), why_completion_unreliable, known_surface_contradiction=false and evidence. Inspect the supplied completion_inspection and original_scan_samples as well as the image. An empty candidate list, a limited 60 cm search radius, occlusion alone, model/IO errors, unsupported motion transforms, or an explicitly present surface with a misplaced target do NOT by themselves justify this exception. If the geometry is known and contradicts the target, keep it unresolved. No fabricated support or target movement is needed for this exception.
For other unresolved cases give unresolved_reason="candidate_search_incomplete"|"target_grounding_error"|"technical_error"|"other". A legacy unspecified reason remains unresolved. Return English JSON {"contacts":[{"frame":int,"contact_id":str,"candidate_id":str|null,"intended_surface_id":str,"same_object_and_side":bool,"evidence":str,"unresolved_reason":str|null,"missing_evidence":str,"why_completion_unreliable":str,"known_surface_contradiction":bool}]}. Cover every requested frame/contact exactly once.\n'''


# the local pass's tools changed (focus-local slab coverage, open_surface grounding candidates, real DSLR context photos). A saved
# UNRESOLVED pass made by an older tool version gets ONE new pass on resume (the old folder is kept as <attempt>_superseded_<TOOL_VERSION>);
# resolved/accepted passes and same-version passes are replayed. SURFACE_REPAIR_SUPERSEDE=0 restores plain replay.
TOOL_VERSION = 'tools_20261105b'   # b: same-frame contact conditions + pair re-selection


def supersede_old_tool_pass(dest):
    if os.environ.get('SURFACE_REPAIR_SUPERSEDE', '1').lower() in ('0', 'off', 'false') or not (dest/'summary.json').exists(): return False
    r = read(dest/'summary.json'); old = dest.parent/f'{dest.name}_superseded_{TOOL_VERSION}'
    if r.get('status') in policy.CONTINUABLE or r.get('tool_version') == TOOL_VERSION or old.exists(): return False
    dest.rename(old); dump(old/'superseded.json', dict(by_tool_version=TOOL_VERSION, previous_tool_version=r.get('tool_version'), previous_status=r.get('status')))
    return True


def retry_failed_pass(dest, current_hash):
    """a saved pass was replayed forever, so ONE transient failure (crash/kill before summary.json, an
    exception, a failed completion call, a model 'technical_error', the .opus_stop switch) left the hypothesis
    draft_surface_repair_pending for good. One retry of the same pass, like local_content_repair.propose: the failed folder is kept as
    <attempt>_failed_execution1. Never when the pass already published files into the scene (dest/after) or the draft changed since,
    and never for a semantic verdict (wrong surface, target_grounding_error, ...)."""
    if list(dest.parent.glob(dest.name+'_failed_execution*')) or (dest/'after').exists(): return False
    if (dest/'summary.json').exists():
        r = read(dest/'summary.json')
        if r.get('input_draft_sha256') != current_hash or r.get('changed'): return False
        technical = any(c.get('unresolved_reason') == 'technical_error' for c in r.get('unresolved_contacts') or [])
        if not (r.get('error') or (r.get('status') not in policy.CONTINUABLE and (r.get('completion_error') or technical))): return False
    dest.rename(dest.parent/(dest.name+'_failed_execution1'))
    return True


def current_frames(b, cfg, scene, spec, frames):
    with np.load(scene/'planned_motion.npz') as data:
        selected, _ = select_review(spec['events'], cfg.get('keyframe_count', 5), joints=data['world_joints'], frame_contacts=[{c['id'] for c in p.get('contacts', [])} for p in frames], frame_specs=frames, plan=read(b/'planner/interaction_plan.json') if (b/'planner/interaction_plan.json').exists() else None)
    return sorted(e['frame'] for e in selected)


def supersede_reselected_pass(dest, b, cfg, scene, spec, frames):
    """a saved pass covers only the
    keyframes of ITS selection. When the current rule selects keyframes that pass never checked, it is not replayed: the folder is kept as
    <attempt>_superseded_reselect and a new pass runs on the current draft (which keeps everything the old pass published).
    washing_hand h0: new kf87/97/120 left sole 12 cm off the floor scan, the replayed pass (kf1/21/38/58/109) left them unresolved."""
    # Only for a draft explicitly marked as re-selected (<hyp>/keyframe_reselect.json, written by the re-selection step): a normal resume
    # never re-runs selection here (a surface pass edits poses, which may shift a look-alike merge by a frame and would supersede a valid pass).
    marker = b/'keyframe_reselect.json'
    if os.environ.get('SURFACE_REPAIR_SUPERSEDE', '1').lower() in ('0', 'off', 'false') or not (dest/'summary.json').exists() or not marker.exists(): return False
    if read(dest/'summary.json').get('reselect_marker') == read(marker).get('id'): return False
    old = set(read(dest/'summary.json').get('frames') or []); new = current_frames(b, cfg, scene, spec, frames); keep = dest.parent/f'{dest.name}_superseded_reselect'
    if not old or set(new) <= old or keep.exists(): return False
    dest.rename(keep); dump(keep/'superseded.json', dict(reason='keyframes re-selected', pass_frames=sorted(old), current_frames=new, uncovered=sorted(set(new) - old)))
    return True


def main(b, attempt):
    cfg = read(b/'run_config.json'); scene = b/'draft'/cfg['example']; spec = read(scene/'motion_spec.json'); frames = read(scene/'frame_specs.json')
    current_hash = sha(scene/'planned_motion.npz'); dest = b/'local_surface_repair'/f'attempt_{attempt:02d}'
    if dest.exists() and supersede_old_tool_pass(dest):
        print('LOCAL_SURFACE_REPAIR_SUPERSEDED', dest, TOOL_VERSION, flush=True)
    if dest.exists() and supersede_reselected_pass(dest, b, cfg, scene, spec, frames):
        print('LOCAL_SURFACE_REPAIR_RESELECTED', dest, flush=True)
    if dest.exists() and retry_failed_pass(dest, current_hash):
        print('LOCAL_SURFACE_REPAIR_RETRY', dest, flush=True)
    if dest.exists():
        report = read(dest/'summary.json') if (dest/'summary.json').exists() else dict(status='unresolved', error='Previous local pass interrupted; inspect its artifacts before resuming.')
        if report.get('draft_sha256') != current_hash: report = dict(report, status='unresolved', error='Draft hash differs from the recorded local pass.')
        if report.get('scene_fingerprint') != scene_fingerprint(scene): report = dict(report, status='unresolved', error='Contact controls or geometry differ from the recorded local pass.')
        dump(b/'surface_repair_status.json', report)
        if report['status'] not in policy.CONTINUABLE: dump(b/'validation.json', policy.blocked(report, report.get('frames', [])))
        return report
    dest.mkdir(parents=True)
    local = read(b/'draft_content_repair.json') if (b/'draft_content_repair.json').exists() else {}
    if local.get('status')=='resolved' and local.get('attempt')==attempt and local.get('draft_sha256')==current_hash and (b/'draft_review_selection.json').exists():
        selection=read(b/'draft_review_selection.json');selected=selection['events']
    else:
        with np.load(scene/'planned_motion.npz') as data:
            selected, selection = select_review(spec['events'], cfg.get('keyframe_count', 5), joints=data['world_joints'], frame_contacts=[{c['id'] for c in p.get('contacts', [])} for p in frames], frame_specs=frames, plan=read(b/'planner/interaction_plan.json') if (b/'planner/interaction_plan.json').exists() else None)
    ids = [e['frame'] for e in selected]
    selection.update(events=selected, draft_sha256=current_hash, surface_repair_policy=policy.VERSION, surface_repair_attempt=attempt)
    dump(b/'draft_review_selection.json', selection)
    report = dict(policy=policy.VERSION, tool_version=TOOL_VERSION, attempt=attempt, status='unresolved', frames=ids, **({'reselect_marker': read(b/'keyframe_reselect.json').get('id')} if (b/'keyframe_reselect.json').exists() else {}), input_draft_sha256=current_hash, draft_sha256=current_hash, attempted=False, author_attempts_added=0, changed=False)
    try:
        before = keyframe_target_gaps(scene, spec, frames, ids); dump(dest/'before_distances.json', before)
        if not policy.needs_repair(before):
            report.update(status='not_needed', after=before)
        else:
            report['attempted'] = True
            # Snapshot before any active-file mutation, including original authored coordinates.
            backup = dest/'before'; backup.mkdir()
            for name in ['frame_specs.json', 'planned_motion.npz', 'motion_report.json', 'motion_spec.json', 'compiled_controls.json', 'contact_surface_assets.json', 'surface_contact_bindings.json']:
                if (scene/name).exists(): shutil.copy2(scene/name, backup/name)
            shutil.copy2(b/'draft_review_selection.json', backup/'draft_review_selection.json')
            plan = read(b/'planner/interaction_plan.json'); manifest = read(scene/'contact_surface_assets.json') if (scene/'contact_surface_assets.json').exists() else None
            old_parts = copy.deepcopy((manifest or {}).get('parts', []))
            # No coordinates, gaps, body renders, fitted poses or previous proxies enter this request.
            failed_ids = sorted({r['contact_id'] for r in before['contacts'] if r['gap_m'] >= policy.HARD_M or not np.isfinite(r['gap_m'])})
            completion = dict(inspected=False, source=str(dest/'completion/contact_surface_assets.json'))
            if cfg.get('complete_contact_surfaces', True):
                try:
                    from hsi.predict_contact_surfaces import complete
                    # local -- scan samples only around the failing contacts (complete(focus=...)), not the whole view. Later the same day:
                    # only SEVERE gaps go to completion; a target with enough real scan around it is a small local miss and goes straight to
                    # grounding on the existing scan.
                    failing = [r for r in before['contacts'] if (r['gap_m'] >= policy.HARD_M or not np.isfinite(r['gap_m'])) and r.get('target_world') is not None]
                    sev = severity(scene, [r['target_world'] for r in failing]); completion['severity'] = sev
                    focus = [r['target_world'] for r, v in zip(failing, sev) if v['severe']]
                    severe_ids = sorted({r['contact_id'] for r, v in zip(failing, sev) if v['severe']})
                    if not focus: raise SkipCompletion('no severe gap: the scan covers every failing target locally; grounding only')
                    # real DSLR context photos of the focus regions (context_views.py; unmarked -- no target reaches the model).
                    try: ctx = [v['path'] for v in context_views.pick(ROOT/cfg['original_image'], focus, dest/'context_completion')]
                    except Exception as e: ctx = []; completion['context_views_error'] = str(e)
                    completion['context_photos'] = ctx
                    predicted = complete(scene, 'Reinspect only the intended surfaces of these semantic plan contact IDs: '+', '.join(severe_ids)+'. Add geometry only when original image/scan evidence independently supports a missing or fragmented surface. Never fabricate a support to fit targets. Never add seat or saddle slabs.', b/'planner/interaction_plan.json', dest/'completion', focus=focus, context_images=ctx)
                    manifest, report['skipped_assets'] = merge_assets(manifest, predicted, frames)
                    completion.update(inspected=True, inspection=predicted.get('inspection'), unresolved=predicted.get('unresolved', []),
                                      skipped_assets=report['skipped_assets'], dropped_visual_check=predicted.get('dropped_visual_check', []))
                except SkipCompletion as e:
                    report['completion_skipped'] = str(e)
                except Exception as e:
                    report['completion_error'] = str(e)  # Existing scan/assets can still support grounding.
            parts = (manifest or {}).get('parts', [])
            after_completion = keyframe_target_gaps(scene, spec, frames, ids, assets_override=parts); dump(dest/'after_completion_distances.json', after_completion)
            report['added_assets'] = [p['id'] for p in parts if p['id'] not in {q['id'] for q in old_parts}]
            # Even when completion reduces the union distance to zero, confirm that
            # the added face is the intended surface. A new nearby slab is not proof.
            choices = candidates(scene, spec, frames, before, parts); dump(dest/'grounding_candidates.json', choices)
            report['completion_inspection'] = completion
            measurement = read(scene/'scene_measurements.json') if (scene/'scene_measurements.json').exists() else {}
            samples = measurement.get('uniform_view_samples', [])
            add_conditions(choices, frames)
            def ground(folder, req, frames_now, extra=None):
                """One grounding call: candidates + same-frame contacts as condition + context photos."""
                labels = {}; marks = []
                for k, r in enumerate(req):
                    L = chr(65 + k % 26) + ('' if k < 26 else str(k // 26)); marks.append((r['original_target_world'], L + '*', (0, 0, 0)))
                    for c in r['candidates']:
                        labels[L + c['id'].rsplit(':', 1)[1]] = c['id']; marks.append((c['target_world'], L + c['id'].rsplit(':', 1)[1], (60, 255, 60) if c.get('band') == 'open_surface' else (255, 60, 60)))
                    marks += [(o['target_world'], o['feature'], (150, 150, 150)) for o in r['same_frame_contacts'] if not o['also_requested']]
                try: ctx = context_views.pick(ROOT/cfg['original_image'], [r['original_target_world'] for r in req], folder.parent/('context_'+folder.name), marks)
                except Exception as e: ctx = []; report.setdefault('context_views_errors', []).append(str(e))
                report.setdefault('grounding_context_photos', []).extend(v['path'] for v in ctx)
                note = ('Images 2-%d are other real DSLR photos of the failing contact regions (different viewpoints). Drawn on them: <letter>* = the original target of '
                        'failed_contacts[letter index], <letter><n> = its candidate whose id ends in :<n> (green = open_surface band, red = nearest band), grey = the other '
                        'same-frame contact targets (feature names). Projections ignore occlusion: a mark drawn on an object can lie behind or under it.' % (1+len(ctx))) if ctx else None
                prompt = GROUNDING_PROMPT+CONDITION_NOTE+(extra or '')+json.dumps(dict(plan=plan, camera=read(scene/'reference_camera.json'), failed_contacts=req,
                                                         completion_inspection=completion, original_scan_samples=samples[::max(1,len(samples)//300)],
                                                         **(dict(context_photos=note, context_photo_labels=labels) if ctx else {})))
                keys = {(r['frame'], r['contact_id']) for r in req}
                def validate(d):
                    validate_grounding(d, req, plan)
                    if extra:
                        trial, _ = apply_grounding(frames_now, req, d)
                        bad = [c for c in pair_conflicts(frames, trial, keys)]
                        assert not bad, 'Chosen targets still overlap another same-frame contact (< %.0f cm): %s' % (CONFLICT_M*100, json.dumps(bad))
                return invoke(folder, prompt, [ROOT/cfg['original_image']]+[Path(v['path']) for v in ctx], validate)
            proposal = ground(dest/'grounding', choices, frames)
            updated, revisions = apply_grounding(frames, choices, proposal)
            # a grounding choice that puts a target within CONFLICT_M of another same-frame scene contact (and they were not that close
            # before) re-selects BOTH (a fixed, unmoved partner stays as a condition) in one more call; a still-conflicting pair stays
            # unresolved with its original targets.
            moved = {(r['frame'], r['contact_id']) for r in revisions if r['target_changed']}
            conflict = pair_conflicts(frames, updated, moved)
            if conflict:
                report['pair_conflicts'] = conflict
                original = {(p['frame'], c['id']): c for p in frames for c in p.get('contacts', [])}
                redo = set()
                for x in conflict:
                    for cid in x['contact_ids']:
                        k = (x['frame'], cid)
                        if k in moved or not original[k].get('fixed'): redo.add(k)
                base = copy.deepcopy(updated)
                for p in base:
                    p['contacts'] = [copy.deepcopy(original[(p['frame'], c['id'])]) if (p['frame'], c['id']) in redo else c for c in p.get('contacts', [])]
                rows = [r for r in before['contacts'] if (r['frame'], r['contact_id']) in redo]
                req2 = add_conditions(candidates(scene, spec, base, dict(contacts=rows), parts, all_contacts=True), base, redo); dump(dest/'grounding_pair_candidates.json', req2)
                extra = ('\nPAIR RE-SELECTION: the previous choice put these same-frame contacts on (almost) the same point: %s. Choose the listed contacts TOGETHER so every two '
                         'contact patches keep a physically plausible separation (>= %.0f cm between targets), consistent with the plan, the photos and the other same-frame contacts.\n') % (json.dumps(conflict), CONFLICT_M*100)
                try:
                    p2 = ground(dest/'grounding_pair', req2, base, extra)
                    updated, rev2 = apply_grounding(base, req2, p2)
                    revisions = [r for r in revisions if (r['frame'], r['contact_id']) not in redo] + rev2
                    proposal = dict(proposal, contacts=[r for r in proposal['contacts'] if (r['frame'], r['contact_id']) not in redo] + p2['contacts'])
                except Exception as e:
                    updated = base; revisions = [r for r in revisions if (r['frame'], r['contact_id']) not in redo]
                    proposal = dict(proposal, contacts=[r for r in proposal['contacts'] if (r['frame'], r['contact_id']) not in redo] +
                                    [dict(frame=f, contact_id=c, candidate_id=None, intended_surface_id='', same_object_and_side=False, unresolved_reason='other',
                                          evidence='Pair re-selection could not separate the contacts: '+str(e)[-500:]) for f, c in sorted(redo)])
            exceptions = apply_evidence_exceptions(updated, proposal, completion, dest/'grounding/output.json')
            waived = {(e['frame'], e['contact_id']) for e in exceptions}
            unresolved = [r for r in proposal['contacts'] if r.get('candidate_id') is None and (r['frame'],r['contact_id']) not in waived]
            pose_revisions = [r for r in revisions if r['target_changed']]
            dump(dest/'target_revisions.json', revisions)
            dump(dest/'surface_distance_exceptions.json', exceptions)
            after = keyframe_target_gaps(scene, spec, updated, ids, assets_override=parts)
            gate = policy.distance_gate(after, updated, exceptions)
            report.update(status='unresolved' if unresolved or not gate['passed'] else 'accepted_with_unverified_contacts' if exceptions else 'resolved',
                          after=after, distance_gate=gate, surface_distance_exceptions=exceptions, unresolved_contacts=unresolved,
                          repaired_frames=sorted({r['frame'] for r in pose_revisions}), changed=bool(revisions or report['added_assets'] or exceptions))
            if report['changed']:
                publish = dest/'after'; publish.mkdir()
                arrays = realize(scene, updated, pose_revisions, read(b/'anatomical_patch_definitions.json'), publish) if pose_revisions else None
                dump(publish/'frame_specs.json', updated)
                if manifest is not None:
                    dump(publish/'contact_surface_assets.json', manifest)
                    spec.setdefault('metadata', {})['contact_surface_assets_file'] = 'contact_surface_assets.json'
                    export_assets(manifest, publish/'contact_surface_assets', updated)
                    part_map = {p['id']: p for p in manifest['parts']}; bindings = []
                    for frame in updated:
                        for c in frame.get('contacts', []):
                            if not c.get('surface_asset_id'): continue
                            part = part_map[c['surface_asset_id']]
                            q, normal = contact_world(part,c['surface_point_local'],frame['frame'],frame.get('object_transforms',{}))
                            bindings.append(dict(frame=frame['frame'],contact_id=c['id'],feature=c['feature'],surface_asset_id=part['id'],surface_point_local=c['surface_point_local'],surface_world=q.tolist(),target_world=c['target_world'],normal_world=normal.tolist()))
                    dump(publish/'surface_contact_bindings.json', bindings)
                spec.setdefault('metadata', {})['surface_grounding_revisions'] = str(dest/'target_revisions.json')
                dump(publish/'motion_spec.json', spec)
                # Old renders cannot be silently reused after geometry/pose changes.
                old_render = dest/'before_render'; old_render.mkdir()
                for name in ['frames', 'preview', 'output.mp4', 'output.blend', 'baked_motion.npz', 'validation.json', 'contact_surface_assets', 'surface_contact_bindings.json']:
                    if (scene/name).exists(): shutil.move(str(scene/name), old_render/name)
                for p in publish.iterdir():
                    if p.is_dir(): shutil.copytree(p, scene/p.name)
                    else: shutil.copy2(p, scene/p.name)
                if arrays is not None:
                    for f in report['repaired_frames']:
                        p = b/'draft_preview_poses'/f'frame_{f:04d}.npz'
                        if p.exists():
                            shutil.copy2(p, backup/p.name)
                            np.savez_compressed(p, vertices=arrays['vertices_world'][f-1:f], faces=arrays['faces'])
                report['draft_sha256'] = sha(scene/'planned_motion.npz')
                selection['draft_sha256'] = report['draft_sha256']; dump(b/'draft_review_selection.json', selection)
    except Exception as e:
        report.update(status='unresolved', error=str(e), traceback=traceback.format_exc())
    report['scene_fingerprint'] = scene_fingerprint(scene)
    dump(dest/'summary.json', report); dump(b/'surface_repair_status.json', report)
    if report['status'] not in policy.CONTINUABLE: dump(b/'validation.json', policy.blocked(report, ids, report.get('error')))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--folder', type=Path, required=True); parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args(); assert hsi_paths.on_compute()
    result = main(args.folder.resolve(), args.attempt)
    print('LOCAL_SURFACE_REPAIR', result['status'], flush=True)
