"""Select about five draft events, never more than eight, without new targets."""
import numpy as np

HARD_MAX_KEYFRAMES = 8
# Keyframes closer than this are near-duplicates of one motion stage (0.4 s at 30 fps). User rule keep representative, non-repetitive frames
# (e.g. shelf 82/85, 110/120).
MIN_KEYFRAME_GAP_FRAMES = 12
# With the draft's joint positions, keyframes must also look different: two frames whose body joints all lie within this distance of each
# other (max over the 22 body joints) are near-duplicates, however far apart in time.
MIN_KEYFRAME_POSE_CHANGE_M = 0.15
# Above the preferred count a keyframe is added only if blending its neighbours would miss some
# event by more than this (max joint error, m), e.g. the dead hang between crouch and pull-up top.
MAX_KEYFRAME_INTERP_ERROR_M = 0.60
# Keyframes need at least one contact: events with contacts are preferred, and a selected keyframe without any contact moves to the nearest
# draft frame with a contact within this many frames (needs per-frame contacts).
MAX_AIRBORNE_SHIFT_FRAMES = 6


def select_keyframes(events, preferred=5, min_gap=MIN_KEYFRAME_GAP_FRAMES, joints=None,
                     min_pose_change=MIN_KEYFRAME_POSE_CHANGE_M, max_interp_error=MAX_KEYFRAME_INTERP_ERROR_M,
                     frame_contacts=None, max_airborne_shift=MAX_AIRBORNE_SHIFT_FRAMES):
    """joints: optional (frames, >=22, 3) draft world joints, row i = frame i+1.
    frame_contacts: optional per-frame active contact ids (row i = frame i+1), used to move an
    airborne keyframe onto the nearest frame with a contact."""
    if not isinstance(preferred, int) or not 1 <= preferred <= HARD_MAX_KEYFRAMES:
        raise ValueError('keyframe_count must be an integer from 1 to 8 (default 5)')
    if not events:
        raise ValueError('No draft events to select')
    ids = [e['frame'] for e in events]
    if ids != sorted(set(ids)):
        raise ValueError('Draft event frames must be unique and increasing')
    phases = list(dict.fromkeys(e['phase_id'] for e in events))
    # Prefer five; permit six to eight when needed to represent distinct phases.
    budget = min(len(events), max(preferred, min(len(phases), HARD_MAX_KEYFRAMES)))
    selected = {ids[0]: 'Initial draft pose'}
    if budget > 1:
        selected[ids[-1]] = 'Final draft pose'
    # A phase whose contacts occur nowhere else (e.g. a fingertip on the start button) defines a prompt-required action: its representative
    # is the event where that contact is established, and it is REQUIRED - never merged, replaced or left out.
    phase_contacts = {ph: set().union(*[set(e.get('active_contact_ids', [])) for e in events if e['phase_id'] == ph]) for ph in phases}
    required = set()
    representatives = []
    for phase in phases:
        group = [e for e in events if e['phase_id'] == phase]
        first_occurrence = group[0].get('occurrence', 1)
        first = [e for e in group if e.get('occurrence', 1) == first_occurrence]
        # a contact is the phase's own when the neighbouring phases do not have it.
        i = phases.index(phase); nb = [phase_contacts[phases[j]] for j in (i - 1, i + 1) if 0 <= j < len(phases)]
        own = phase_contacts[phase] - set().union(*nb)
        doing = [e for e in first if own & set(e.get('active_contact_ids', []))]
        if doing:
            rep = max(doing, key=lambda e: (len(own & set(e.get('active_contact_ids', []))), -e['frame']))
            required.add(rep['frame'])
        else:
            rep = first[-1]
        representatives.append(rep)
    by_id = {e['frame']: e for e in events}
    span = max(1, ids[-1]-ids[0])

    def contacts(e):
        return frozenset(e.get('active_contact_ids', []))

    def pose_vector(e):
        # Scale degrees into a comparable rough displacement range. These are
        # current draft controls, not cached body targets from another run.
        return np.array([*e.get('pelvis_world', [0, 0, 0]),
                         e.get('pelvis_pitch', 0)/90,
                         *[x/90 for x in e.get('spine_angles', [0, 0, 0])]], dtype=float)

    J = None if joints is None else np.asarray(joints, float)[:, :22]

    def pose_change(a, b):
        return float(np.linalg.norm(J[a-1]-J[b-1], axis=1).max())

    def neighbours(f, frames):
        before = [g for g in frames if g < f];after = [g for g in frames if g > f]
        return ([max(before)] if before else []) + ([min(after)] if after else [])

    def duplicate(e, frames):
        # Time: too close to any keyframe. Pose: looks like a NEIGHBOURING keyframe only, so a pose may recur later in the motion.
        f = e['frame'];others = [g for g in frames if g != f]
        return any(abs(f-g) < min_gap for g in others) or \
            (J is not None and any(pose_change(f, g) < min_pose_change for g in neighbours(f, others)))

    def separation(e, others):
        if J is not None:
            return min([pose_change(e['frame'], o['frame']) for o in others] or [0.])
        return min([float(np.linalg.norm(pose_vector(e)-pose_vector(o))) for o in others] or [0.])

    def priority(e):
        chosen = [by_id[f] for f in selected]
        unseen_contact_state = int(contacts(e) not in {contacts(s) for s in chosen})
        motion_separation = separation(e, chosen)
        time_separation = min(abs(e['frame']-s['frame'])/span for s in chosen)
        return int(e['frame'] in required), int(bool(contacts(e))), unseen_contact_state, motion_separation, time_separation, -e['frame']

    # an initial/final pose within min_gap of a required frame of its own phase would merge into it later and free a slot that is never
    # refilled -> the required frame takes that slot from the start.
    for end in (ids[0], ids[-1]):
        near = [f for f in required if f != end and abs(f - end) < min_gap and by_id[f]['phase_id'] == by_id[end]['phase_id']]
        if end in selected and near and len(selected) > 1:
            r = min(near, key=lambda f: abs(f - end)); selected[r] = selected.pop(end) + f' -> required action frame {r} of the same phase'
    while len(selected) < budget:
        # a phase with a required action frame is covered only by that frame (washing hands: the final pose sat in p_turn_off_water, so the
        # lever-off frame was never picked)
        covered = {by_id[f]['phase_id'] for f in selected} - {by_id[f]['phase_id'] for f in required if f not in selected}
        remaining_phases = [e for e in representatives if e['phase_id'] not in covered]
        choices = remaining_phases or [e for e in events if e['frame'] not in selected]
        chosen = max(choices, key=priority)
        selected[chosen['frame']] = ('Representative endpoint of a distinct phase; repeated occurrences consolidated'
                                     if remaining_phases else 'Additional contact-state or posture-extremum coverage')
    # Merge near-duplicates: within min_gap frames keep the frame that adds a new contact
    # state, then the one whose pose differs most from its kept neighbours. Frame 1 stays.
    merged = {}
    while True:
        order = sorted(selected)
        pairs = [(a, b) for a, b in zip(order, order[1:]) if b-a < min_gap and not (a in required and b in required)]
        if J is not None:
            pairs += [(a, b) for a, b in zip(order, order[1:])
                      if b-a >= min_gap and pose_change(a, b) < min_pose_change and not (a in required and b in required)
                      and contacts(by_id[a]) == contacts(by_id[b])]  # a different contact state is never a look-alike (washing: rub vs lever-off)
        if not pairs or len(order) <= 2:
            break
        a, b = min(pairs, key=lambda x: (x[1]-x[0] >= min_gap, pose_change(*x) if J is not None else 0, x[1]-x[0]))
        def keep_score(f):
            others = [by_id[g] for g in order if g not in (a, b)]
            new_state = int(contacts(by_id[f]) not in {contacts(o) for o in others})
            return (f in required, f == ids[0], bool(contacts(by_id[f])), new_state, separation(by_id[f], others), f)
        drop = min((a, b), key=keep_score);keep = b if drop == a else a
        merged[drop] = dict(kept=keep, gap_frames=abs(keep-drop), phase_id=by_id[drop]['phase_id'],
                            **({} if J is None else dict(max_joint_change_m=round(pose_change(a, b), 3))))
        selected[keep] += f'; absorbs near-duplicate frame {drop}'
        del selected[drop]
    # Replace each look-alike frame instead of only deleting it: pick, from the same stretch of motion (between the kept neighbours of the
    # dropped frame), the event that best splits the pose jump there. Time-gap merges are not refilled.
    for drop in sorted(f for f, v in merged.items() if J is not None and v['gap_frames'] >= min_gap):
        lo = max([f for f in selected if f < drop] or [ids[0]]);hi = min([f for f in selected if f > drop] or [ids[-1]])
        spare = [e for e in events if lo < e['frame'] < hi and not duplicate(e, selected)]
        if not spare:
            continue
        chosen = max(spare, key=lambda e: min(pose_change(e['frame'], lo), pose_change(e['frame'], hi)))
        selected[chosen['frame']] = f'Replaces look-alike frame {drop}: splits the pose jump {lo}->{hi}'
        merged[drop]['replaced_by'] = chosen['frame']
    # Too few keyframes (e.g. repeated reps merged away): add the event that best splits the
    # largest remaining pose jump between neighbouring keyframes, up to the preferred count.
    # Beyond the preferred count, keep adding (up to the hard max) while some event is still
    # missed by more than MAX_KEYFRAME_INTERP_ERROR_M, i.e. a whole motion stage would be skipped.
    while J is not None and len(selected) < HARD_MAX_KEYFRAMES:
        spare = [e for e in events if e['frame'] not in selected and not duplicate(e, selected)
                 and len(neighbours(e['frame'], selected)) == 2]
        if not spare:
            break
        def missed(e):
            # Distinctness from BOTH neighbouring keyframes on the articulation (pelvis-relative
            # joints): walking translation must not outweigh a crouch or a hang.
            L = lambda f: J[f-1]-J[f-1, :1]
            return min(float(np.linalg.norm(L(e['frame'])-L(g), axis=1).max()) for g in neighbours(e['frame'], selected))
        chosen = max(spare, key=missed)
        if len(selected) >= preferred and missed(chosen) < max_interp_error:
            break  # above the preferred count only for a clearly skipped stage
        a, b = neighbours(chosen['frame'], selected)
        selected[chosen['frame']] = f'Fills the pose jump {a}->{b} (fewer than {preferred} keyframes)'
    # Airborne keyframes (no contact) move to the nearest frame with a contact within
    # max_airborne_shift frames that keeps the time gap to the other keyframes; else they stay.
    shifts, airborne_kept = {}, []
    for f in sorted(selected):
        if contacts(by_id[f]) or (frame_contacts is not None and frame_contacts[f-1]):
            continue
        others = [g for g in selected if g != f]
        cand = [] if frame_contacts is None else \
            [g for g in range(max(1, f-max_airborne_shift), min(len(frame_contacts), f+max_airborne_shift)+1)
             if frame_contacts[g-1] and g not in selected and all(abs(g-o) >= min(min_gap, abs(f-o)) for o in others)]
        if not cand:
            airborne_kept.append(f);continue
        g = min(cand, key=lambda g: (abs(g-f), -g))
        by_id[g] = dict(by_id[f], frame=g, active_contact_ids=sorted(frame_contacts[g-1]), shifted_from_frame=f)
        selected[g] = selected.pop(f) + f'; moved from airborne frame {f} to the nearest frame with a contact'
        if f in required:required.add(g)
        shifts[str(f)] = dict(to=g, contacts=sorted(frame_contacts[g-1]))
    result = [dict(by_id[f], selection_reason=selected[f]) for f in sorted(selected)]
    covered = {e['phase_id'] for e in result}
    report = dict(preferred_count=preferred, hard_max=HARD_MAX_KEYFRAMES, selected_count=len(result),
                  draft_event_count=len(events), selected_frames=[e['frame'] for e in result],
                  omitted_event_frames=[f for f in ids if f not in selected],
                  represented_phases=[p for p in phases if p in covered],
                  omitted_phases=[p for p in phases if p not in covered],
                  merged_near_duplicates={str(k): v for k, v in sorted(merged.items())},
                  required_action_frames=sorted(f for f in required if f in selected), min_keyframe_gap_frames=min_gap,
                  airborne_shifts=shifts, airborne_keyframes_kept=airborne_kept, max_airborne_shift_frames=max_airborne_shift,
                  min_keyframe_pose_change_m=None if J is None else min_pose_change,
                  policy='Initial/final poses, distinct phase representatives (events with a contact preferred), then contact-state and posture diversity; at most eight; frames closer than min_keyframe_gap_frames, or (with draft joints) whose body joints all move less than min_keyframe_pose_change_m, are merged; a keyframe without any contact moves to the nearest frame with a contact within max_airborne_shift_frames. Full draft controls remain unchanged.',
                  reasons={str(f): selected[f] for f in sorted(selected)})
    return result, report
