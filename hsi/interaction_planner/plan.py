"""Independent image -> phase/contact/posture planner; no old planner imports."""
import hsi_paths
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil   # prepare_output_dir
import socket
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def soft(condition, message, warnings):
    """a SOFT (semantic / plausibility) finding
    is appended to `warnings` (validation.json 'warnings', PLAN.md) and never raised. Structural checks (ids, references, enums, required
    fields, schema version) keep need = HARD -> ValueError -> planner retry."""
    if not condition:
        warnings.append(message)
    return bool(condition)


FORBIDDEN_FIELDS = {'bbox', 'region_bbox', 'object_bboxes', 'pelvis_bbox', 'hip_bbox', 'target_world', 'pixel', 'pixels', 'uv', 'vertices', 'joint_angles'}
SCOPE_FLAGS = ['numerical_targets_generated', 'geometry_verified', 'motion_generated']
GEOMETRY_STATUS = {'inferred', 'unresolved'}
MAX_MODES = 3   # the planner prompt asks for at most three hypotheses in total (modes + assignments); more are truncated, never rejected


def indexed(items, kind):
    need(isinstance(items, list), f'{kind} must be a list')
    need(all(isinstance(x, dict) for x in items), f'{kind}: every entry must be a JSON object with an "id"')   # readable instead of TypeError
    ids = [x['id'] for x in items]
    need(all(isinstance(x, str) and x for x in ids), f'{kind}: empty id')
    need(len(ids) == len(set(ids)), f'{kind}: duplicate ids')
    return dict(zip(ids, items))


def validate(plan, registry_ids=False, warnings=None):
    """Check references/lifecycle/scope; does NOT certify geometric feasibility.
    registry_ids: every contact body_region must be a registry id. Default False
    keeps historical free-text plans valid. a body_region the registry's compatibility map resolves is rewritten to the id
    (warning); only an unmappable one is an error.
    warnings: list collecting SOFT findings (lifecycle bookkeeping, repeat closure,
    acceptance checks, uncertainties list); None = a fresh list. Returned as result['warnings']; HARD findings raise ValueError."""
    W = [] if warnings is None else warnings
    if plan.get('version') == 'interaction_plan_v3':
        from hsi.interaction_planner.modes import validate_modes
        return validate_modes(plan, registry_ids, W)
    if registry_ids:
        from hsi import body_contact_registry as bcr
        bad = bcr.registry_errors(plan, W); need(not bad, bad[0] if bad else '')
    forbidden = FORBIDDEN_FIELDS
    def walk(x):
        if isinstance(x, dict):
            need(not forbidden.intersection(x), 'Numerical grounding/bbox fields are forbidden')
            for value in x.values():
                walk(value)
        elif isinstance(x, list):
            for value in x:
                walk(value)
    walk(plan)
    need(plan['version'] in {'interaction_plan_v1', 'interaction_plan_v2'}, 'Wrong schema version')
    need(plan['action_summary'], 'Missing action summary')
    objects = indexed(plan['objects'], 'objects')
    surfaces = indexed(plan['surfaces'], 'surfaces')
    contacts = indexed(plan['contacts'], 'contacts')
    phases = indexed(plan['phases'], 'phases')
    need(objects and surfaces and contacts and phases, 'Empty plan')
    for obj in objects.values():
        need(all(obj['axes'].get(k) for k in ['forward', 'lateral', 'up']), 'Missing object axes')
    for surface in surfaces.values():
        need(surface['object_id'] in objects, 'Unknown surface object')
        need(surface['grounding_required'] is True, 'A planner surface is not grounded')
        need(surface['visibility'] in {'visible', 'partial', 'inferred'}, 'Bad visibility')
        need(surface['description'] and surface['evidence'], 'Missing surface evidence')
    for contact in contacts.values():
        need(contact['body_region'], 'Missing body region')
        need(contact['target_kind'] in {'scene', 'self'}, 'Bad contact target kind')
        need(contact['function'] in {'support', 'restraint', 'balance', 'rest'}, 'Bad contact function')
        need(contact['motion'] in {'fixed', 'sliding', 'rolling', 'intermittent'}, 'Bad contact motion')
        need(contact['confidence'] in {'high', 'medium', 'low'}, 'Bad confidence')
        hypotheses = indexed(contact['hypotheses'], 'hypotheses')
        need(contact['preferred_hypothesis'] in hypotheses, 'Unknown preferred hypothesis')
        for h in hypotheses.values():
            need(h['surface_id'] in surfaces, 'Unknown hypothesis surface')
            need(h['surface_side'] and h['body_side'] and h['rationale'], 'Incomplete hypothesis')
            is_self = surfaces[h['surface_id']]['object_id'] == 'body'
            need(is_self == (contact['target_kind'] == 'self'), 'Self/scene contact mismatch')
            if plan['version'] == 'interaction_plan_v2':
                location = h.get('approximate_contact_location', {})
                need(location.get('location_description'), 'Missing approximate contact location')
                need(location.get('coordinate_frame') == 'object_relative', 'Image-only planner must use object-relative locations')
                need('approx_position' in location and location['approx_position'] is None, 'Image-only planner cannot invent metric coordinates')
                need(location.get('geometry_status') in {'inferred', 'unresolved'}, 'An image alone does not establish measured 3D contact geometry')
                need(location.get('evidence') and location.get('uncertainty'), 'Contact approximation needs evidence and uncertainty')
                need(location.get('surface_proxy_needed') is False, 'Do not complete surfaces during planning')
    active = set(plan['initial_contacts'])
    need(active <= contacts.keys(), 'Unknown initial contact')
    states = []
    for phase in phases.values():
        need(phase['name'] and phase['goal'], 'Missing phase description')
        need(all(phase['posture'].get(k) for k in ['orientation', 'torso', 'legs', 'arms']), 'Incomplete phase posture')
        soft(phase.get('acceptance_checks'), f'{phase["id"]}: phase lacks acceptance checks', W)   # SOFT (plausibility)
        need(isinstance(phase['transition_to_next'], str), 'Missing transition description')
        before = sorted(active)
        for event in phase['contact_events']:
            cid, op = event['contact_id'], event['operation']
            need(cid in contacts, f'Unknown contact {cid}')
            need(event['timing'] in {'start', 'during', 'end'}, 'Bad event timing')
            need(event['description'], 'Missing event description')
            need(op in {'establish', 'maintain', 'release'}, 'Bad contact operation')
            if op == 'establish':
                need(cid not in active, f'{phase["id"]}: re-establishing active {cid}')
                active.add(cid)
            else:
                need(cid in active, f'{phase["id"]}: {op} inactive {cid}')
                if op == 'release':
                    active.remove(cid)
        end = phase['active_contacts_at_end']
        need(len(end) == len(set(end)), 'Duplicate end contact')
        need(set(end) <= contacts.keys(), f'{phase["id"]}: unknown end contact {sorted(set(end) - contacts.keys())}')   # HARD (reference)
        # SOFT: the event bookkeeping (`active`) stays the lifecycle of record; a disagreeing active_contacts_at_end is a warning
        soft(active == set(end), f'{phase["id"]}: events/end contacts disagree (events give {sorted(active)}, active_contacts_at_end {sorted(end)})', W)
        need(len({c['id'] for c in phase['constraints']}) == len(phase['constraints']), 'Duplicate phase constraint')
        for c in phase['constraints']:
            need(c['primitive'] in {'align_direction', 'opposite_sides', 'relative_position', 'posture_preference', 'clearance', 'support_condition'}, 'Unknown primitive')
            need(c['priority'] in {'required', 'preferred'}, 'Bad priority')
            need(c['reference'] in set(objects) | set(surfaces) | {'body', 'world'}, 'Unknown constraint reference')
            need(c['subjects'] and c['relation'], 'Incomplete constraint')
        soft(isinstance(phase.get('uncertainties'), list), f'{phase["id"]}: uncertainties is not a list', W)   # SOFT
        states.append({'phase_id': phase['id'], 'entry_contacts': before, 'end_contacts': sorted(active)})
    phase_ids = list(phases)
    for block in plan['repeat_blocks']:
        ids = block['phase_ids']
        need(ids and all(x in phases for x in ids), 'Unknown repeated phases')
        start = phase_ids.index(ids[0])
        need(phase_ids[start:start + len(ids)] == ids, 'Repeat phases must be consecutive')
        need(type(block['count']) is int and block['count'] >= 1, 'Invalid repeat count')
        soft(states[start]['entry_contacts'] == states[start+len(ids)-1]['end_contacts'], f'repeat block {ids}: repeat does not close contact state', W)   # SOFT
    need(all(plan['scope'].get(k) is False for k in SCOPE_FLAGS), 'Incorrect scope claim')
    need(isinstance(plan['assumptions'], list) and isinstance(plan['unresolved_questions'], list), 'Missing uncertainty fields')
    return {'passed': True, 'phases': len(phases), 'contacts': len(contacts),
            'surfaces': len(surfaces), 'contact_lifecycle': states,
            'checks': ['reference_integrity', 'phase_posture_present', 'contact_lifecycle', 'repeat_contact_closure', 'semantic_only_scope'],
            'geometry_verified': False, 'posture_feasibility_verified': False, 'warnings': W}


# ---------------------------------------------------------------- planner path: repair -> normalize -> validate ----------
def parse_json(raw):
    """The model's text -> JSON. Code fences / prose around the object are stripped (the outermost {...} block is parsed); only text
    without a parseable object is a format error (-> retry)."""
    text = raw.strip()
    for candidate in [text, text.split('\n', 1)[1].rsplit('```', 1)[0] if text.startswith('```') and '\n' in text else None]:
        if candidate is None: continue
        try: return json.loads(candidate)
        except ValueError: pass
    a, b = raw.find('{'), raw.rfind('}')
    need(0 <= a < b, 'Response contains no JSON object; return exactly one interaction_plan_v3 JSON object')
    try: return json.loads(raw[a:b + 1])
    except ValueError as exc: raise ValueError(f'Response is not valid JSON ({exc}); return exactly one interaction_plan_v3 JSON object, no prose') from None


def _nested_plans(plan):
    """[(warning prefix, nested v2 plan)] of a v3 plan (its modes) or a v2 plan (itself)."""
    if plan.get('version') == 'interaction_plan_v3':
        return [(f'mode {m.get("id")}: ', m.get('plan')) for m in plan.get('interaction_modes', []) if isinstance(m, dict)] if isinstance(plan.get('interaction_modes'), list) else []
    return [('', plan)]


def _fix_scope(x, where, W):
    if not isinstance(x.get('scope'), dict): W.append(f'{where}scope block missing -> all flags False'); x['scope'] = {}
    for k in SCOPE_FLAGS:
        if x['scope'].get(k) is not False: W.append(f'{where}scope.{k} was {x["scope"].get(k)!r} -> False (the planner generates no targets / geometry / motion)'); x['scope'][k] = False


def normalize(plan, warnings):
    """Auto-fixable format slips are corrected IN PLACE before validation and recorded as warnings: forbidden numerical fields dropped;
    scope flags False; hypothesis approximate_contact_location coordinate_frame 'object_relative', approx_position None, geometry_status
    'inferred' (unless 'unresolved'), surface_proxy_needed False; more than MAX_MODES modes / total assignments -> the first ones kept
    (at least one assignment per mode). Unknown shapes are left to validate (HARD)."""
    W = warnings
    def strip(x, path):
        if isinstance(x, dict):
            for k in sorted(FORBIDDEN_FIELDS & set(x)): W.append(f'{path}: forbidden numerical field {k!r} dropped'); del x[k]
            for k, v in x.items(): strip(v, f'{path}.{k}')
        elif isinstance(x, list):
            for i, v in enumerate(x): strip(v, f'{path}[{i}]')
    strip(plan, 'plan')
    if plan.get('version') == 'interaction_plan_v3' and isinstance(plan.get('interaction_modes'), list):
        modes = plan['interaction_modes']
        if len(modes) > MAX_MODES:
            W.append(f'{len(modes)} interaction modes: only the first {MAX_MODES} kept, dropped {[m.get("id") if isinstance(m, dict) else m for m in modes[MAX_MODES:]]}'); del modes[MAX_MODES:]
        budget = MAX_MODES
        for i, m in enumerate(modes):   # "first three" in mode order, leaving one assignment for every later mode
            rows = m.get('contact_assignments') if isinstance(m, dict) else None
            if not isinstance(rows, list): continue
            allow = max(1, budget - (len(modes) - i - 1))
            if len(rows) > allow:
                W.append(f'mode {m.get("id")}: more than {MAX_MODES} contact assignments in total; dropped {[r.get("id") if isinstance(r, dict) else r for r in rows[allow:]]} (first {allow} kept)'); del rows[allow:]
            budget -= len(rows)
        _fix_scope(plan, '', W)
    for where, nested in _nested_plans(plan):
        if not isinstance(nested, dict): continue
        _fix_scope(nested, where, W)
        for c in nested.get('contacts') if isinstance(nested.get('contacts'), list) else []:
            if not isinstance(c, dict): continue
            for h in c.get('hypotheses') if isinstance(c.get('hypotheses'), list) else []:
                if not isinstance(h, dict) or not isinstance(h.get('approximate_contact_location'), dict): continue
                L = h['approximate_contact_location']; tag = f'{where}contact {c.get("id")} hypothesis {h.get("id")}'
                if L.get('coordinate_frame') != 'object_relative': W.append(f'{tag}: coordinate_frame {L.get("coordinate_frame")!r} -> object_relative'); L['coordinate_frame'] = 'object_relative'
                if L.get('approx_position', 0) is not None: W.append(f'{tag}: approx_position {L.get("approx_position")!r} -> null (image-only planning invents no metric coordinates)'); L['approx_position'] = None
                if L.get('geometry_status') not in GEOMETRY_STATUS: W.append(f'{tag}: geometry_status {L.get("geometry_status")!r} -> inferred'); L['geometry_status'] = 'inferred'
                if L.get('surface_proxy_needed') is not False: W.append(f'{tag}: surface_proxy_needed {L.get("surface_proxy_needed")!r} -> False (no surface completion during planning)'); L['surface_proxy_needed'] = False
    return plan


def check_plan(plan, registry_ids=True, warnings=None):
    """The planner's validation of one parsed plan: normalize (format slips, mode cap) -> validate (HARD raise / SOFT warn) -> contact lock
    labels (plan_locks: missing lock -> adjustable, malformed forbidden entry dropped, cross-mode rule a warning; unknown ids HARD).
    Returns the checks dict with 'warnings'."""
    W = [] if warnings is None else warnings
    need(isinstance(plan, dict), 'Top-level JSON must be an object')
    normalize(plan, W)
    checks = validate(plan, registry_ids=registry_ids, warnings=W)
    from hsi import plan_locks
    if plan_locks.enabled():   # contact lock labels (live planner only; saved plans stay valid without them)
        bad = plan_locks.validate_locks(plan, registry_ids=registry_ids, warnings=W); need(not bad, 'CONTACT LOCK LABELS: ' + '; '.join(bad[:12])); checks['contact_locks'] = 'validated'
    checks['warnings'] = W
    return checks


def plan_from_response(raw, registry_ids=True):
    """One attempt without the model call: (plan, checks) of the model's text, or the exception whose text is fed back on the retry."""
    plan = parse_json(raw)
    need(isinstance(plan, dict) and plan.get('version') == 'interaction_plan_v3', 'Fresh planner must return interaction_plan_v3 with interaction modes')
    return plan, check_plan(plan, registry_ids=registry_ids)


def retry_message(exc):
    """Feedback text of a failed attempt. Non-ValueError = a wrong JSON type / shape (a list where an object is expected: AttributeError /
    IndexError / TypeError / KeyError), formerly an uncaught crash of the whole case."""
    return str(exc) if isinstance(exc, ValueError) else f'{type(exc).__name__}: {exc} (a field has the wrong JSON type or shape; follow the schema exactly)'


def control_manifest(plan):
    """Explicit scope for a future compiler, NOT executable solver constraints."""
    if plan.get('version') == 'interaction_plan_v3':
        return {'version':'semantic_control_manifest_v2', 'executable':False,
                'interaction_modes':[{'id':m['id'], 'mechanism':m['mechanism'],
                    'compatibility_rules':m['compatibility_rules'],
                    'contact_assignments':m['contact_assignments'],
                    'controls':control_manifest(m['plan'])} for m in plan['interaction_modes']],
                'common_requirements':plan['common_requirements'],
                'selection_policy':'Evaluate every explicitly compatible assignment; do not mix modes'}
    return {'version': 'semantic_control_manifest_v1',
            'executable': False, 'requires': ['3D realization of measured or inferred contact locations', 'body-patch mapping', 'constraint compiler', 'feasibility fitting'],
            'contact_location_hypotheses': plan['contacts'],
            'missing_surface_blocks_draft': False,
            'implicit_posture_defaults': False,
            'phases': [{'id': p['id'], 'contact_events': p['contact_events'],
                        'active_contacts_at_end': p['active_contacts_at_end'],
                        'posture': p['posture'], 'constraints': p['constraints'],
                        'transition_to_next': p['transition_to_next']} for p in plan['phases']]}


def prepare_output_dir(out):
    """a planner folder of a failed earlier call (no interaction_plan.json) is moved to
    <out>_before_rerun_<MMDD_HHMMSS> and the call continues; a folder holding a plan is still refused (a new plan needs a new key)."""
    if out.exists():
        if (out / 'interaction_plan.json').exists(): raise FileExistsError(f'{out} already holds interaction_plan.json; use a new key')
        to = out.with_name(out.name + '_before_rerun_' + time.strftime('%m%d_%H%M%S')); shutil.move(str(out), str(to))
        print('PLANNER_DIR_MOVED_ASIDE', out, '->', to, flush=True)
    out.mkdir(parents=True, exist_ok=False)


SCENE_POINTS_MAX = 650   # the author's view-grid budget (author.py)


def scene_points_block(measurements):
    """Compact prompt table of the scan's camera-ray grid (same rounding as author_lib.prompt_context): ~650 rows, ~30 KB."""
    rows = measurements['uniform_view_samples']; rows = rows[::max(1, len(rows) // SCENE_POINTS_MAX)]
    r = lambda v, n: [round(float(x), n) for x in v]
    table = [[i, r(s['uv'], 3), r(s['world'], 3), r(s['normal'], 2)] for i, s in enumerate(rows)]
    return ('\nMEASURED SCENE POINTS (camera rays from the image onto the scan; world metres, z up; floor_z '
            f"{round(float(measurements['floor_z']), 3)}; camera_world {r(measurements['camera_world'], 3)}). Rows [id, uv (0-1, "
            'image x right / y down), world (m), normal]. Coarse evidence for heights, gaps, free space and reach -- never copy them as '
            'targets:\n' + json.dumps(table, separators=(',', ':')) + '\n')


def planning_prompt(action):
    """Shared planning contract for fresh plans and the single rejection feedback turn."""
    template = Path(__file__).with_name('prompt.md').read_text()
    template += '\nNESTED SEMANTIC PLAN CONTRACT:\n' + Path(__file__).with_name('semantic_plan_schema_v2.md').read_text()
    from hsi import body_contact_registry as bcr
    template += '\n' + bcr.planner_block()
    from hsi import plan_locks
    if plan_locks.enabled(): template += '\n' + Path(__file__).with_name('prompt_locks.md').read_text()
    return template, template + '\nUSER ACTION:\n' + action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--action-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    # the plan-independent camera-ray grid of the scan (prepare_direct_pose_scene.py scene_measurements.json), so heights / gaps / reach are
    # planned from measurements instead of the image alone
    parser.add_argument('--scene-measurements', type=Path)
    parser.add_argument('--max-attempts', type=int, default=3)   # 3 attempts (was 2); SOFT findings never consume one
    args = parser.parse_args()
    need(bool(hsi_paths.on_compute()), 'Run through scripts/exec.sh')
    need(1 <= args.max_attempts <= 3, 'max-attempts must be 1..3')
    out = args.output_dir.resolve()
    prepare_output_dir(out)
    image = args.image.resolve()
    action = args.action_file.read_text().strip()
    template, prompt = planning_prompt(action)
    if args.scene_measurements: prompt += scene_points_block(json.loads(args.scene_measurements.read_text()))
    from hsi import plan_locks
    (out / 'request.txt').write_text(prompt)
    t0 = time.monotonic()
    provenance = {'image': str(image), 'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
                  'action': action, 'action_file': str(args.action_file.resolve()),
                  'action_sha256': hashlib.sha256(args.action_file.read_bytes()).hexdigest(),
                  'prompt_sha256': hashlib.sha256(template.encode()).hexdigest(),
                  'planner_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'started_at': datetime.now(timezone.utc).isoformat(), 'host': socket.gethostname(),
                  'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'previous_plans_used': False,
                  'previous_contacts_used': False, 'previous_targets_used': False,
                  'model_inputs': ['original scene image', 'user action text', 'generic schema and planning instructions', 'body contact registry ids + descriptions'] + (['contact lock rules (prompt_locks.md)'] if plan_locks.enabled() else []) + (['measured scene points (camera-ray grid of the scan)'] if args.scene_measurements else [])}
    sys.path.insert(0, str(ROOT))
    from hsi.agent_backend import build_agent_client, agent_record
    from llm.image_utils import load_image, image_to_b64
    client = build_agent_client(out / 'model_calls')
    provenance.update(agent_record(client))
    write_json(out / 'inputs.json', provenance)
    images = [image_to_b64(load_image(image))]
    errors = []
    try:
        for attempt in range(1, args.max_attempts + 1):
            request = prompt if not errors else prompt + '\nThe previous response failed structural validation. Generate a complete replacement; fix this error:\n' + errors[-1]
            raw = client.planner_generate(system='Plan distinct interaction modes from the attached scene, the user action and the measured scene points given in the prompt only. Return interaction_plan_v3 JSON. No tools, file access, prior outputs or numerical targets.', prompt=request, images_b64=images, max_new_tokens=24000)
            (out / f'response_{attempt}.txt').write_text(raw)
            try:
                # JSON repair (fences / prose stripped) -> normalize (format slips, >3 modes / assignments truncated) -> HARD structural
                # checks only; SOFT findings -> checks['warnings'], never a retry
                plan, checks = plan_from_response(raw, registry_ids=True)
                break
            except Exception as exc:   # ANY parse / validation failure is a retry (was ValueError/KeyError/TypeError: a list where a dict is expected crashed the case)
                errors.append(retry_message(exc))
                if attempt == args.max_attempts:
                    raise
        write_json(out / 'interaction_plan.json', plan)
        write_json(out / 'validation.json', checks)
        write_json(out / 'control_manifest.json', control_manifest(plan))
        from hsi.interaction_planner.modes import write_mode_review
        write_mode_review(out, plan, checks.get('warnings'))
        write_json(out / 'status.json', {'state': 'complete', 'attempts': attempt, 'validation_errors': errors, 'warnings': len(checks.get('warnings', [])),
                   'elapsed_seconds': round(time.monotonic() - t0, 2), 'geometry_verified': False})
        print('PLANNER_COMPLETE', len(plan['interaction_modes']), 'interaction modes;', checks['assignments'], 'compatible assignments;', len(checks.get('warnings', [])), 'warnings', flush=True)
    except Exception as exc:
        write_json(out / 'status.json', {'state': 'failed', 'error': str(exc), 'elapsed_seconds': round(time.monotonic()-t0, 2)})
        raise


if __name__ == '__main__':
    main()
