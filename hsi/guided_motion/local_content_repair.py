"""One bounded patch of same-run frame/control data; never regenerate motion source.

New contacts are grounded from current scene evidence. Existing targets remain
immutable here; adjustable target revisions belong to the reviewed pose-repair
path, and fixed grounding corrections belong to surface_repair.
"""
import hsi_paths
import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hsi.canonical_motion.model_stages import dump, invoke
from hsi.guided_motion import fixed_contacts as coverage
from hsi.guided_motion.author_lint import lint


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def inspect(authored, context, registry, model=None):
    from hsi.guided_motion.author import normalize_controls
    problems = []
    try: normalize_controls(authored, context, registry)
    except (ValueError, KeyError, AssertionError, TypeError) as e: problems.append(str(e))
    try: problems += lint(authored['frames'], context.get('contact_surface_assets'), context['plan'], model, registry, geometry=False)
    except (ValueError, KeyError, AssertionError, TypeError) as e: problems.append(str(e))
    phases = coverage.phase_coverage(context['plan'], authored['frames'])
    contacts = coverage.coverage(context['plan'], authored['frames'], all_contacts=True)
    if not phases['passed']: problems.append('Phase coverage/order: ' + json.dumps(phases))
    if contacts: problems.append('Required plan contacts missing: ' + json.dumps(contacts))
    return problems


def apply_patch(authored, proposal, plan, allowed_frames=None):
    """Apply explicit frame/field deltas; retain every unaffected frame and target."""
    assert proposal['status'] in ('proposed', 'unresolved')
    assert isinstance(proposal.get('reason'), str) and proposal['reason'].strip()
    out = copy.deepcopy(authored); keyed = {f['frame']: f for f in out['frames']}
    contacts = {c['id']: c for c in plan.get('contacts', [])}
    changed = set()
    if proposal['status'] == 'unresolved':
        assert not proposal.get('patches') and not proposal.get('metadata_patch')
        return out, []
    allowed = {'phase_id','action','pelvis_world','pelvis_pitch','facing_xy','spine_angles','finger_curl','constraints','object_transforms'}
    for patch in proposal.get('patches', []):
        assert patch.get('evidence'), 'Every local patch needs scene/plan evidence'
        assert patch.get('frames') and set(patch.get('set', {})) <= allowed
        for fid in patch['frames']:
            assert fid in keyed and (allowed_frames is None or fid in allowed_frames), 'Patch escaped the diagnosed frame scope'
            f = keyed[fid]; f.update(copy.deepcopy(patch.get('set', {})))
            for c in patch.get('contacts_upsert', []):
                assert c['id'] in contacts and c.get('evidence'), 'New or corrected contact needs plan identity and current scene evidence'
                matches = [x for x in f.get('contacts', []) if x['id'] == c['id']]
                assert len(matches) <= 1, 'Duplicate contact identity'
                if matches:
                    old = matches[0]
                    for k in ('target_world','normal_world','direction_world','target_body_feature','offset_world'):
                        assert c.get(k) == old.get(k), f'Local content patch cannot change existing {k}; use surface/pose target repair'
                    if old.get('surface_asset_id'):
                        for k in ('surface_asset_id','surface_point_local','surface_clearance_m'):
                            assert c.get(k) == old.get(k), 'Preserve an existing moving-surface binding'
                    f['contacts'][f['contacts'].index(old)] = copy.deepcopy(c)
                else: f.setdefault('contacts', []).append(copy.deepcopy(c))
            changed.add(fid)
    if proposal.get('metadata_patch'):
        assert allowed_frames is None, 'Representative pose repair cannot replace global metadata'
        assert set(proposal['metadata_patch']) <= {'moving_objects','proxy_parts'}
        out.setdefault('metadata', {}).update(copy.deepcopy(proposal['metadata_patch']))
    # Relabel existing milestones only when the corresponding authored frame changes phase.
    for e in out.get('events', []):
        if e['frame'] in changed: e['phase_id'] = keyed[e['frame']]['phase_id']
    return out, sorted(changed)


PROMPT = '''Repair only diagnosed portions of THIS already authored draft. Return English JSON:
{"status":"proposed|unresolved","reason":"...","patches":[{"frames":[1],"set":{},"contacts_upsert":[],"evidence":"..."}],"metadata_patch":{}}.
Each patch may set existing frame fields (phase_id, action, pelvis_world, pelvis_pitch,
facing_xy, spine_angles, finger_curl, constraints, object_transforms) and upsert complete
contact records. It cannot remove contacts or change existing target coordinates,
normals/directions or existing moving-surface bindings. Retain unaffected fields and
frames. Use only listed allowed_frames if supplied. New contacts must follow the
plan's identity, anatomical feature, phase, selected object/surface side and functional
role, and be grounded from the current original scene evidence. Never copy an old run.
Correct missing phases only in the smallest appropriate existing frame interval;
preserve the total frame count and planned phase order. A metadata_patch may correct
moving_objects/proxy_parts only for diagnosed declaration errors, with original-scene
evidence, never fabricate a support. Do not move a fixed target to fit the body.
Use unresolved with an explicit reason when this local patch cannot suffice. A failure
or uncertain geometry never itself proves a strategy conflict. No whole motion source.
Only when the MEASURED scene geometry and body dimensions make the diagnosed plan
requirement impossible under ANY local patch (e.g. contacts the plan holds together are
out of reach of one body), add to the unresolved response
"plan_conflict":{"contact_ids":["diagnosed plan contact ids"],"phase_ids":["plan phase ids"],
"evidence":"the measured numbers"}; the plan is then rejected and replanned once.
'''


def check_conflict(p, plan, issues):
    """a plan_conflict names diagnosed plan contacts (corroborated by the coverage issues) and plan phases."""
    c = p['plan_conflict']; contacts = {x['id'] for x in plan.get('contacts', [])}; phases = {x['id'] for x in plan.get('phases', [])}
    assert p['status'] == 'unresolved', 'plan_conflict only with status unresolved'
    assert isinstance(c, dict) and c.get('contact_ids') and set(c['contact_ids']) <= contacts, 'plan_conflict.contact_ids must be plan contact ids'
    assert c.get('phase_ids') and set(c['phase_ids']) <= phases, 'plan_conflict.phase_ids must be plan phase ids'
    assert isinstance(c.get('evidence'), str) and c['evidence'].strip(), 'plan_conflict needs measured evidence'
    diagnosed = ' '.join(issues)
    assert any(f'"{x}"' in diagnosed for x in c['contact_ids']), 'plan_conflict must name at least one diagnosed contact'


def propose(b, dest, authored, context, registry, model, issues, allowed_frames=None):
    before = digest(authored); summary = dest / 'summary.json'
    execution=1; feedback=None
    if summary.exists():
        saved = json.loads(summary.read_text())
        if saved.get('input_sha256') != before: raise ValueError('Local patch belongs to different authored data')
        if saved['status'] == 'resolved': return json.loads((dest/'after.json').read_text()), saved
        execution=saved.get('execution',1)+1
        # a REJECTED patch also gets the one retry, and the new proposal sees the reviewer's evidence.
        rejected = not saved.get('error') and isinstance(saved.get('semantic_review'), dict) and saved['semantic_review'].get('approved') is not True
        if not (saved.get('error') or rejected) or execution>2:return authored,saved
        if rejected: feedback = dict(rejected_reason=saved.get('reason'), reviewer_evidence=saved['semantic_review'].get('evidence'))
        tag = 'rejected' if rejected else 'failed'
        # One transport/validation (or review-rejection) retry of this same local patch, preserving the earlier artifacts.
        for name in ('proposal','semantic_review'):
            if (dest/name).exists(): (dest/name).rename(dest/f'{name}_{tag}_execution1')
        shutil.copy2(summary,dest/f'summary_{tag}_execution1.json')
    dest.mkdir(parents=True, exist_ok=True); dump(dest/'before.json', authored)
    report = dict(attempted=True, status='unresolved', input_sha256=before, author_attempts_added=0, issues=issues,execution=execution)
    try:
        cfg = json.loads((b/'run_config.json').read_text()); images = [ROOT/cfg['original_image']]
        from hsi.guided_motion.author_lib import prompt_context   # compact sample table, prompt only
        request = dict(context=prompt_context(context), current=authored, issues=issues, allowed_frames=sorted(allowed_frames) if allowed_frames is not None else None)
        if feedback: request['previous_patch_rejected_by_reviewer'] = feedback   # fix what the reviewer named
        def validate(p):
            candidate, _ = apply_patch(authored, p, context['plan'], allowed_frames)
            if p.get('plan_conflict') is not None: check_conflict(p, context['plan'], issues)
            if p['status'] == 'proposed':
                errors = inspect(candidate, context, registry, model)
                if errors: raise ValueError('Local patch still violates controls/plan: ' + ' | '.join(errors))
        p = invoke(dest/'proposal', PROMPT+json.dumps(request), images, validate, resume=True)
        after, frames = apply_patch(authored, p, context['plan'], allowed_frames)
        report.update(reason=p['reason'], frames=frames)
        if p.get('plan_conflict'): report['plan_conflict'] = p['plan_conflict']
        if p['status'] == 'proposed':
            def check_review(r):
                assert type(r['approved']) is bool and r.get('evidence')
                assert type(r['plan_semantics_preserved']) is bool and type(r['changes_are_local']) is bool
            review = invoke(dest/'semantic_review', 'Independently review this local draft patch against the original scene and selected plan. Check contact anatomy, object/surface side, functional role, phase order, original-target preservation, and whether changes are restricted to the diagnosed issues. Missing phases must be restored, not merely renamed without their contact/posture actions. New moving bindings must denote the intended real part. No fabricated geometry. Return English JSON {"approved":bool,"plan_semantics_preserved":bool,"changes_are_local":bool,"evidence":str}.\n'+json.dumps(dict(request=request, proposal=p)), images, check_review, resume=True)
            report['semantic_review'] = review
            if not all(review[k] is True for k in ('approved','plan_semantics_preserved','changes_are_local')):
                report['reason'] = 'Independent semantic review rejected the local patch.'
                after = authored
                if execution == 1:   # one more proposal with the reviewer's evidence, in the same run
                    dump(summary, report); return propose(b, dest, authored, context, registry, model, issues, allowed_frames)
            else:
                inspect(after, context, registry, model)
                report.update(status='resolved', output_sha256=digest(after)); dump(dest/'after.json', after)
        dump(summary, report)
        return after, report
    except Exception as e:
        report['error'] = str(e); dump(summary, report)
        return authored, report


def repair_authored(b, attempt, authored, context, registry, model):
    """Author self-check repairs controls/coverage locally; geometry is diagnostic."""
    issues = inspect(authored, context, registry, model)
    try:diagnostics = lint(authored['frames'], context.get('contact_surface_assets'), context['plan'], model, registry)
    except (ValueError,KeyError,AssertionError,TypeError):diagnostics=[]  # invalid controls are already in issues
    dest = b/'local_author_repair'/f'attempt_{attempt:02d}'
    dump(dest/'diagnostics.json', dict(issues=issues, geometry_diagnostics=[x for x in diagnostics if x not in issues], geometry_is_gate=False))
    if not issues: return authored
    after, report = propose(b, dest, authored, context, registry, model, issues)
    if report['status'] != 'resolved': raise ValueError('Local author control/coverage repair unresolved: '+report.get('error',report.get('reason','')))
    return after


def main(b, attempt):
    from hsi.guided_motion.surface_repair import read, realize, sha
    cfg=read(b/'run_config.json');scene=b/'draft'/cfg['example'];spec=read(scene/'motion_spec.json');frames=read(scene/'frame_specs.json')
    authored=dict(frames=frames,events=spec['events'],metadata=spec.get('metadata',{}))
    registry=read(b/'anatomical_patch_definitions.json');plan=read(b/'planner/interaction_plan.json');v=read(b/'validation.json')
    context=dict(plan=plan,frames=len(frames),measurements=read(scene/'scene_measurements.json'))
    if (scene/'contact_surface_assets.json').exists():context['contact_surface_assets']=read(scene/'contact_surface_assets.json')
    structural=inspect(copy.deepcopy(authored),context,registry)
    binding = not (v.get('numerical',{}).get('moving_asset_contacts') or {}).get('binding_passed',True)
    ids=None if structural or binding else set(v.get('evaluated_frames',[]))
    dest=b/'local_content_repair'/f'attempt_{attempt:02d}'
    after,report=propose(b,dest,authored,context,registry,None,structural+[json.dumps(v.get('visual',{})),json.dumps(v.get('blocking_checks',[]))],ids)
    report.update(attempt=attempt,input_draft_sha256=sha(scene/'planned_motion.npz'))
    if report['status']=='resolved':
        candidate=dest/'realized';candidate.mkdir(exist_ok=True)
        for name in ('planned_motion.npz','motion_report.json','frame_specs.json','motion_spec.json','compiled_controls.json'):
            if not (dest/'before_files'/name).exists() and (scene/name).exists():
                (dest/'before_files').mkdir(exist_ok=True);shutil.copy2(scene/name,dest/'before_files'/name)
        if context.get('contact_surface_assets'):
            from hsi.contact_surface_assets import bind_frame_contacts
            original_targets={(f['frame'],c['id']):copy.deepcopy(c['target_world']) for f in after['frames'] for c in f['contacts']}
            bind_frame_contacts(context['contact_surface_assets'],[f for f in after['frames'] if binding or f['frame'] in report['frames']])
            report['binding_revisions']=[dict(frame=f['frame'],contact_id=c['id'],original_target_world=original_targets[(f['frame'],c['id'])],target_world=c['target_world'],source='same-run frame transform and semantically reviewed surface binding') for f in after['frames'] for c in f['contacts'] if c['target_world']!=original_targets[(f['frame'],c['id'])]]
        changed=[f['frame'] for f,old in zip(after['frames'],frames) if f!=old]
        realize(scene,after['frames'],[dict(frame=f) for f in changed],registry,candidate)
        metrics=read(candidate/'motion_report.json');metrics['local_content_repair_frames']=changed;dump(candidate/'motion_report.json',metrics)
        spec.update(events=after['events'],metadata=after['metadata'])
        for e in spec['events']:
            f=after['frames'][e['frame']-1]
            e.update(phase_id=f['phase_id'],action=f.get('action',e.get('action')),active_contact_ids=[c['id'] for c in f['contacts']],
                     body_contacts=[dict(feature=c['feature'],contact_id=c['id'],surface=c.get('surface','inferred_'+c['id'])) for c in f['contacts']])
        dump(candidate/'frame_specs.json',after['frames']);dump(candidate/'motion_spec.json',spec)
        if (scene/'compiled_controls.json').exists():
            controls=read(scene/'compiled_controls.json');controls['events']=spec['events'];dump(candidate/'compiled_controls.json',controls)
        for p in candidate.iterdir():shutil.copy2(p,scene/p.name)
        report.update(draft_sha256=sha(scene/'planned_motion.npz'),frames=changed)
        # Preserve the selected frame IDs, but refresh their phase/contact metadata.
        selection=read(b/'draft_review_selection.json')
        for e in selection['events']:
            f=after['frames'][e['frame']-1];e.update(phase_id=f['phase_id'],action=f.get('action',e.get('action')),
                active_contact_ids=[c['id'] for c in f['contacts']],
                body_contacts=[dict(feature=c['feature'],contact_id=c['id'],surface=c.get('surface','inferred_'+c['id'])) for c in f['contacts']])
        selection['draft_sha256']=report['draft_sha256'];dump(b/'draft_review_selection.json',selection)
        # The old surface pass refers to the original controls; retain it and allow one new check.
        old=b/'local_surface_repair'/f'attempt_{attempt:02d}'
        if old.exists():old.rename(dest/'surface_pass_before_patch')
    else:report['draft_sha256']=report['input_draft_sha256']
    dump(b/'draft_content_repair.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--attempt',type=int,required=True);a=p.parse_args()
    assert hsi_paths.on_compute();main(a.folder.resolve(),a.attempt)
