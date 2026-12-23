"""Select the same representative draft frames for quality review and VPoser."""
from hsi.canonical_motion.select_keyframes import select_keyframes

POLICY = 'representative_frames_only_v1'

import os

def select_review(events, preferred=5, joints=None, frame_contacts=None, frame_specs=None, plan=None):
    # draft keyframes = phase coverage + contact changes, no 8-keyframe cap (canonical_motion/select_keyframes_contact.py);
    # DRAFT_KEYFRAME_RULE=phase restores select_keyframes.py.
    if frame_specs is not None and plan is not None and os.environ.get('DRAFT_KEYFRAME_RULE', 'contact') == 'contact':
        from hsi.canonical_motion.select_keyframes_contact import select_contact_keyframes, as_events
        frames, report = select_contact_keyframes(events, frame_specs, plan, joints)
        selected = as_events(events, frame_specs, frames, report['reasons'])
        return selected, dict(report, keyframe_rule='contact', selected_count=len(selected), quality_scope=POLICY,
                              intermediate_frame_quality_blocks_fitting=False)
    selected, report = select_keyframes(events, preferred, joints=joints, frame_contacts=frame_contacts)
    return selected, dict(report, keyframe_rule='phase', quality_scope=POLICY,
                         intermediate_frame_quality_blocks_fitting=False)

def contact_metrics(records, selected_ids):
    selected = [c for c in records if c['frame'] in set(selected_ids)]
    return dict(evaluated_frames=list(selected_ids),
                max_anatomical_contact_error_m=max([c['error_m'] for c in selected] or [0.]),
                worst_contacts=sorted(selected, key=lambda c: -c['error_m'])[:12],
                contact_metric_note='Selected-frame agreement with intended measured/inferred positions, not proof of unseen physical support')
