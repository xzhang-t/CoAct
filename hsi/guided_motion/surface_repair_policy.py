"""A failed target/surface check is a local dependency, never a redraft signal."""
import math

VERSION = 'contact_surface_local_repair_v1'
EXCEPTION_VERSION = 'insufficient_scene_evidence_v1'
CONTINUABLE = ('resolved', 'not_needed', 'accepted_with_unverified_contacts')
SOFT_M, HARD_M = .02, .05


def pending(validation):
    return validation.get('surface_repair_policy') == VERSION and validation.get('next_action') == 'repair_contact_surfaces'


def needs_repair(report):
    return not math.isfinite(report['max_target_surface_gap_m']) or report['max_target_surface_gap_m'] >= HARD_M


def valid_exception(exception, frame, contact):
    """Exception is specific to the unchanged frame/contact target, not a gate waiver."""
    e = exception
    try:
        return (e.get('version') == EXCEPTION_VERSION and e.get('reason') == 'insufficient_scene_evidence'
                and e.get('completion_inspected') is True and e.get('known_surface_contradiction') is False
                and all(isinstance(e.get(k), str) and e[k].strip() for k in
                        ('evidence', 'missing_evidence', 'why_completion_unreliable', 'completion_source', 'grounding_source', 'intended_surface_id'))
                and e.get('frame') == frame['frame'] and e.get('phase_id') == frame['phase_id']
                and e.get('contact_id') == contact['id'] and e.get('feature') == contact['feature']
                and not contact.get('target_body_feature')
                and len(e['target_world']) == len(contact['target_world']) == 3
                and all(math.isfinite(v) for v in contact['target_world'])
                and math.dist(e['target_world'], contact['target_world']) <= 1e-7)
    except (KeyError, TypeError, ValueError):
        return False


def distance_gate(distances, frames, exceptions=()):
    """Keep raw distances and failures; apply only recorded missing-evidence exceptions."""
    keyed = {(f['frame'], c['id']): (f, c) for f in frames for c in f.get('contacts', [])}
    approved = {}
    for e in exceptions:
        pair = keyed.get((e.get('frame'), e.get('contact_id')))
        if pair and valid_exception(e, *pair): approved[(e['frame'], e['contact_id'])] = e
    waived, blocking = [], []
    for row in distances.get('contacts', []):
        if math.isnan(row['gap_m']) or row['gap_m'] < 0:
            blocking.append(row); continue  # Invalid computation is not missing geometry.
        bad = not math.isfinite(row['gap_m']) or row['gap_m'] >= HARD_M
        e = approved.get((row['frame'], row['contact_id']))
        if e:
            waived.append(dict(e, gap_m=row['gap_m'], raw_distance_passed=not bad, surface_verified=False))
        elif bad:
            blocking.append(row)
    raw_passed = not needs_repair(distances)
    # A summary-only failure cannot silently acquire permission without contact rows.
    passed = not blocking and (raw_passed or bool(waived))
    return dict(passed=passed, raw_passed=raw_passed, exceptions=waived, blocking_contacts=blocking,
                status='unresolved' if not passed else 'accepted_with_unverified_contacts' if waived else 'verified',
                surface_verified=raw_passed and not waived, hard_m=HARD_M)


def exported_exception(contact):
    """Same exception after rich-contact export; a revised target invalidates it."""
    e = (contact.get('provenance') or {}).get('surface_distance_exception')
    if not isinstance(e, dict): return None
    frame = dict(frame=contact.get('draft_frame'), phase_id=contact.get('phase_id'))
    c = dict(id=contact.get('id'), feature=contact.get('body_part', contact.get('feature')),
             target_world=contact.get('target_position_world', contact.get('target_world')),
             target_body_feature=contact.get('target_body_feature'))
    return e if valid_exception(e, frame, c) else None


POSE_REVIEW_INSTRUCTION = '''
MISSING-SCENE-EVIDENCE EXCEPTION: contacts explicitly carrying a valid
surface_distance_exception may retain their ORIGINAL targets off the available
scan/proxies because reliable surface completion lacks scene evidence. A visible
gap to that missing surface alone is not a defect or a reason to move its target,
reject the pose, or fabricate support. Keep it unverified in the report. Evaluate
body-to-original-target agreement, anatomy, posture and collision as usual. Other
contacts and any known contradictory scene geometry retain their normal checks.
'''


REVIEW_INSTRUCTION = '''
TARGET/SURFACE EVIDENCE EXCEPTION:
numerical.target_surface_policy.exceptions lists specific frame/contact pairs whose
intended surface cannot be reliably completed because scene evidence is insufficient.
Their ORIGINAL targets may remain off the available scan/completed surfaces. Keep
the measured gap visible and describe these contacts as unverified, not as measured
supports or successful surface completion. That off-surface gap or missing support
geometry ALONE is not a failure and must not trigger redrafting. All other contacts
retain their normal surface checks. Body-to-target errors (including fixed contacts),
contact presence, posture, collision and actual moving-object transforms still apply.
Do not extend this exception to known wrong targets, contradictory scene evidence,
limited candidate search, or technical failures.
'''


def blocked(report, frames, error=None):
    return dict(surface_repair_policy=VERSION, passed=False, continuation_allowed=False,
                next_action='repair_contact_surfaces', whole_draft_retry_allowed=False,
                evaluated_frames=frames, surface_repairs=report,
                surface_repair_error=error,
                reason='Retain the draft. Complete missing geometry from scene evidence, ground the affected contacts, then recheck distance. Unresolved surface errors cannot be bypassed by best-effort fitting.')


def require_fit_allowed(validation):
    from hsi.guided_motion.fixed_pose_policy import require_not_rejected
    require_not_rejected(validation)
    from hsi.guided_motion.execution_repair import pending as execution_pending
    if execution_pending(validation):
        raise ValueError('Draft execution/content repair is unresolved; resume that stage before fitting.')
    from hsi.guided_motion.scene_in_body_check import require_ready
    require_ready(validation)
    if pending(validation):
        raise ValueError('Contact surface repair is unresolved; retain the draft and resolve its geometry/targets before fitting.')


def require_redraft_allowed(validation):
    if pending(validation):
        raise ValueError('Target-to-surface errors require local geometry/target repair, not a whole-motion draft attempt.')
