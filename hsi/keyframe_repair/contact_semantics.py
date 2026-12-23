"""Plan-preserving adjustable target revisions for new draft pose-repair queues.

The original-target candidate always survives. A proposed revision needs both a
surface check and a separate semantic review; neither body proximity nor a small
nearest-surface distance establishes the intended contact relationship.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
from hsi.guided_motion import fixed_pose_policy as policy

VERSION = 'adjustable_target_revision_v1'
IDENTITY = ('id', 'body_part', 'draft_frame', 'phase_id', 'object_id', 'surface_id',
            'surface_side', 'contact_role', 'contact_type', 'episode_id')


def read(p): return json.loads(Path(p).read_text())
def digest(d): return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
def target(c): return c.get('target_position_world', c.get('target_world'))


def context(case):
    from .common import VideoCase
    if isinstance(case, VideoCase): return None
    p = Path(case.hypothesis) / 'validation.json'
    if not p.exists(): return None
    v = read(p)
    if v.get('policy') != policy.CONTACT_VERSION: return None
    q = policy.repair_queue(v)
    selection = read(Path(case.hypothesis) / 'draft_review_selection.json')
    if q['draft_sha256'] != selection['draft_sha256']:
        raise ValueError('Contact repair belongs to a different draft selection')
    return q


def instruction(case):
    q = context(case)
    if q is None: return ''
    return '''\nCONTACT POSE REPAIR: first fix the coordinated pose against the original
targets. Fixed targets cannot move. An adjustable position may move only with
scene evidence and the SAME selected-plan contact identity, anatomical feature,
phase, object, surface/side, role and hypothesis. Do not drop contacts or switch
strategies. For each optional contact_revisions entry also supply contact_id,
scene_evidence and semantic_evidence (nonempty strings), and intended_surface_id.
Explain why the pose fix alone is insufficient and how this location preserves
the planned functional relationship. Original and revised targets are compared
as separate candidates. Unverified off-surface targets retain their original
exception; moving one requires either surface evidence or a fresh review that
the inspected completion evidence also covers the new point, not a copied exemption.
SELECTED PLAN:\n''' + json.dumps(q['semantic_plan']) + '\nORIGINAL RICH CONTACTS:\n' + Path(case.contacts_path).read_text()


def validate(case, proposal):
    q = context(case)
    if q is None: return
    contacts = read(case.contacts_path)['contacts']
    planned = {c['id']: c for c in q['semantic_plan']['contacts']}
    seen = set()
    for r in proposal.get('contact_revisions', []):
        cid = r.get('contact_id')
        if cid in seen: raise ValueError('Duplicate target revision')
        seen.add(cid)
        matches = [c for c in contacts if c['id'] == cid]
        if len(matches) != 1 or cid not in planned: raise ValueError('Revision must identify one active plan contact')
        c, pc = matches[0], planned[cid]
        if pc.get('lock', 'adjustable') != 'adjustable': raise ValueError('Fixed targets cannot move during pose repair')
        if r['body_part'] != c['body_part']: raise ValueError('Anatomical identity cannot change')
        if r.get('intended_surface_id') != c['surface_id']: raise ValueError('Planned contact surface cannot change')
        if 'plan_hypothesis_id' in r and r['plan_hypothesis_id'] != (c.get('provenance') or {}).get('plan_hypothesis_id'):
            raise ValueError('Selected contact hypothesis cannot change')
        for k in IDENTITY:
            if k in r and r[k] != c.get(k): raise ValueError('Contact semantics cannot change: ' + k)
        xyz = r['new_target_world']
        if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz): raise ValueError('Target must be finite xyz')
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ('reason', 'scene_evidence', 'semantic_evidence')):
            raise ValueError('Target revisions need pose-repair reason, scene evidence and plan-semantic evidence')


def review(case, folder, proposal):
    from hsi.canonical_motion.model_stages import invoke
    from hsi.guided_motion.target_surface import keyframe_target_gaps
    from hsi.guided_motion.surface_repair import candidates, scene_fingerprint
    from hsi.guided_motion.surface_repair_policy import exported_exception, distance_gate
    q = context(case); validate(case, proposal)
    scene = Path(case.scene_dir)
    frames = read(scene / 'frame_specs.json'); spec = read(scene / 'motion_spec.json')
    frame = copy.deepcopy(next(p for p in frames if p['frame'] == case.draft_frame))
    revisions = {r['contact_id']: r for r in proposal['contact_revisions']}
    frame['contacts'] = [c for c in frame['contacts'] if c['id'] in revisions]
    if {c['id'] for c in frame['contacts']} != set(revisions): raise ValueError('Revision missing from draft frame')
    for c in frame['contacts']:
        if c.get('target_body_feature'): raise ValueError('Self-contact relation must be repaired through pose, not a world target revision')
        c['target_world'] = revisions[c['id']]['new_target_world']
    gaps = keyframe_target_gaps(scene, spec, [frame], [case.draft_frame])
    originals = {c['id']: c for c in read(case.contacts_path)['contacts']}
    # A prior inspection may cover the same missing face, but its point-bound
    # exemption must be independently reassessed for the proposed new position.
    if any(math.isnan(r['gap_m']) or ((not math.isfinite(r['gap_m']) or r['gap_m'] >= .05) and not exported_exception(originals[r['contact_id']])) for r in gaps['contacts']):
        raise ValueError('Revised targets fail the 5 cm surface check without an inspected missing-evidence exception')
    assets = read(scene / 'contact_surface_assets.json')['parts'] if (scene / 'contact_surface_assets.json').exists() else []
    geometry = candidates(scene, spec, [frame], gaps, assets, all_contacts=True)
    prompt = '''Review proposed adjustable-contact target revisions independently.
Judge from the original scene, selected plan and actual frame geometry. A nearby
surface or lower body error alone does not establish semantic correctness. Approve
only the same anatomical contact, selected hypothesis, object, surface/side, phase
and functional relationship. Fixed targets cannot move. Reject unsupported moves,
unknown semantics, wrong surfaces and shifts made only to hide an incorrect pose.
Return JSON {"contacts": [{"contact_id": str, "approved": bool,
"same_plan_semantics": bool, "scene_supported": bool, "evidence": str}]}.
Cover every proposed contact exactly once. Do not modify the proposal.
For an off-surface proposed point, approval additionally requires an existing
inspected missing-evidence exception for this contact AND a fresh determination
that its inspection covers the proposed point on the SAME intended surface.
Return insufficient_scene_evidence=true, same_completion_scope=true,
known_surface_contradiction=false, missing_evidence and why_completion_unreliable.
Scene_supported means the approximate location and relationship are supported;
it must not claim that absent surface geometry is verified. Otherwise reject.
''' + instruction(case) + '\nPROPOSAL:\n' + json.dumps(proposal) + '\nFRAME:\n' + json.dumps(frame) + '\nGEOMETRY:\n' + json.dumps(geometry) + '\nDISTANCES:\n' + json.dumps(gaps)
    if (scene / 'reference_camera.json').exists(): prompt += '\nCAMERA:\n' + (scene / 'reference_camera.json').read_text()
    def check(d):
        rows = d['contacts']
        assert len(rows) == len(revisions) and {r['contact_id'] for r in rows} == set(revisions)
        for r in rows:
            assert all(type(r[k]) is bool for k in ('approved', 'same_plan_semantics', 'scene_supported'))
            assert isinstance(r['evidence'], str) and r['evidence'].strip()
    verdict = invoke(Path(folder) / 'semantic_review', prompt, [case.original_image], check)
    exceptions = []
    for row in verdict['contacts']:
        old = exported_exception(originals[row['contact_id']])
        if not old or row.get('insufficient_scene_evidence') is not True: continue
        if not all(row.get(k) is True for k in ('approved', 'same_plan_semantics', 'scene_supported', 'same_completion_scope')) or row.get('known_surface_contradiction') is not False: continue
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ('missing_evidence', 'why_completion_unreliable')): continue
        exceptions.append(dict(old, target_world=revisions[row['contact_id']]['new_target_world'],
            evidence=row['evidence'], missing_evidence=row['missing_evidence'], why_completion_unreliable=row['why_completion_unreliable'],
            grounding_source=str(Path(folder) / 'semantic_review'), previous_exception=old,
            revision_policy=VERSION, surface_verified=False))
    surface_gate = distance_gate(gaps, [frame], exceptions)
    if not surface_gate['passed']: raise ValueError('Revised target surface remains unresolved after semantic review')
    return dict(policy=VERSION, verdict=verdict, surface=gaps, scene_fingerprint=scene_fingerprint(scene),
                draft_sha256=q['draft_sha256'], plan_sha256=digest(q['semantic_plan']), surface_distance_exceptions=surface_gate['exceptions'])


def apply(case, proposal, report):
    """Return a new document; preserve all semantic fields and originals."""
    validate(case, proposal)
    q = context(case)
    if report['draft_sha256'] != q['draft_sha256'] or report['plan_sha256'] != digest(q['semantic_plan']):
        raise ValueError('Stale semantic review')
    from hsi.guided_motion.surface_repair import scene_fingerprint
    if report['scene_fingerprint'] != scene_fingerprint(Path(case.scene_dir)): raise ValueError('Scene changed after semantic review')
    verdicts = {r['contact_id']: r for r in report['verdict']['contacts']}
    doc = read(case.contacts_path)
    for r in proposal['contact_revisions']:
        gaps = [g for g in report['surface']['contacts'] if g['contact_id'] == r['contact_id']]
        fresh_exception = next((e for e in report.get('surface_distance_exceptions', []) if e['contact_id'] == r['contact_id']), None)
        if len(gaps) != 1 or gaps[0]['target_world'] != r['new_target_world'] or math.isnan(gaps[0]['gap_m']) or ((not math.isfinite(gaps[0]['gap_m']) or gaps[0]['gap_m'] >= .05) and not fresh_exception):
            raise ValueError('Target differs from the surface-checked proposal')
        v = verdicts[r['contact_id']]
        if not all(v.get(k) is True for k in ('approved', 'same_plan_semantics', 'scene_supported')):
            raise ValueError('Target revision rejected by semantic review: ' + r['contact_id'])
        c = next(c for c in doc['contacts'] if c['id'] == r['contact_id']); original = copy.deepcopy(c)
        xyz = list(map(float, r['new_target_world']))
        # A local world-position correction must not leave a stale moving binding.
        if c.get('surface_asset_id'):
            from hsi.contact_surface_assets import matrix_at, query_surface
            import numpy as np
            scene = Path(case.scene_dir)
            a = next(a for a in read(scene / 'contact_surface_assets.json')['parts'] if a['id'] == c['surface_asset_id'])
            frame = next(p for p in read(scene / 'frame_specs.json') if p['frame'] == case.draft_frame)
            tf = frame.get('object_transforms', {})
            if a.get('motion') and not {a['id'], a['motion']['controller_id']} & set(tf): raise ValueError('Missing actual object transform')
            projected = query_surface(a, np.asarray([xyz]), case.draft_frame, tf)['projection_world'][0]
            if np.linalg.norm(projected - xyz) >= .02: raise ValueError('Revision leaves its bound contact face')
            T = matrix_at(a, case.draft_frame, tf)
            c['surface_point_local'] = ((np.asarray(xyz) - T[:3, 3]) @ T[:3, :3]).tolist()
            c['surface_clearance_m'] = 0.
        c['original_target_position_world'] = target(original)
        c['target_position_world'] = xyz
        if 'target_world' in c: c['target_world'] = xyz
        if c.get('allowed_surface_region'): c['allowed_surface_region']['center_world'] = xyz
        prov = c.setdefault('provenance', {})
        # Old exception remains in the immutable original record, never on the new point.
        prov.pop('surface_distance_exception', None)
        if fresh_exception:
            from hsi.guided_motion.surface_repair_policy import exported_exception
            prov['surface_distance_exception'] = copy.deepcopy(fresh_exception)
            if not exported_exception(c): raise ValueError('Fresh exception does not match the revised point')
        c['revision'] = dict(source=VERSION, reason=r['reason'])
        prov['adjustable_target_revision'] = dict(policy=VERSION, original_contact=original,
            original_sha256=digest(original), revised_target_world=xyz, proposal=r, review=report)
    return doc


def approved_target(case, original, current):
    """Revalidate saved target provenance when scoring every repaired pose."""
    if any(current.get(k) != original.get(k) for k in IDENTITY): return False
    if (current.get('provenance') or {}).get('plan_hypothesis_id') != (original.get('provenance') or {}).get('plan_hypothesis_id'): return False
    if target(current) == target(original): return True
    q = context(case); record = (current.get('provenance') or {}).get('adjustable_target_revision') or {}
    if record.get('policy') != VERSION or record.get('original_sha256') != digest(original): return False
    if record.get('revised_target_world') != target(current): return False
    report = record.get('review') or {}
    if report.get('draft_sha256') != q['draft_sha256'] or report.get('plan_sha256') != digest(q['semantic_plan']): return False
    from hsi.guided_motion.surface_repair import scene_fingerprint
    if report.get('scene_fingerprint') != scene_fingerprint(Path(case.scene_dir)): return False
    rows = [r for r in (report.get('verdict') or {}).get('contacts', []) if r['contact_id'] == original['id']]
    gaps = [r for r in (report.get('surface') or {}).get('contacts', []) if r['contact_id'] == original['id']]
    from hsi.guided_motion.surface_repair_policy import exported_exception
    e = exported_exception(current)
    surface_ok = (len(gaps) == 1 and not math.isnan(gaps[0]['gap_m']) and
                  ((math.isfinite(gaps[0]['gap_m']) and gaps[0]['gap_m'] < .05) or (e is not None and e in report.get('surface_distance_exceptions', []))))
    return (len(rows) == len(gaps) == 1 and all(rows[0].get(k) is True for k in ('approved', 'same_plan_semantics', 'scene_supported'))
            and gaps[0]['target_world'] == target(current) and surface_ok)
