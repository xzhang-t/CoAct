"""Draft keyframes = phase coverage + contact changes.

    selected, report = select_contact_keyframes(events, frame_specs, plan, joints=None)

1. Anchors: the first and the last draft frame.
2. Required action frames: a phase whose contacts no neighbouring phase has (button
   press, lever) keeps the event where that contact is established.
3. Every phase gets at least one representative: its required frame, else the endpoint of its first occurrence (draft events).
4. Contact changes: every scene contact (soles, palms, fingertips, knees, gluteal, ...) that lands on another surface piece
   -- another plan surface, or the same plan surface LEVEL_STEP_M higher/lower (ladder treads) -- adds the landing frame + SETTLE.
   Re-landing on the same piece (walking on a floor / belt, sliding along a rail) adds nothing. A landing whose state (each
   contact's piece, limbs in the air ignored, the landing contact itself on the same piece) is already in a keyframe is skipped.
5. No swinging foot: a keyframe with a sole in a swing (off contact for <= SWING_MAX frames between two contacts) moves to the
   first frame where no sole swings and the landing contact still holds (+SETTLE); a contact that ends first keeps its frame.
6. Adjacent duplicates merge: keyframes closer than MERGE_FRAMES merge (into the later one first) when the kept frame holds every
   contact of the dropped one; the dropped frame's phase / required action is then represented by the kept frame (a phase endpoint
   and the next phase's first frame are one pose). Neighbouring keyframes with the same contact state merge as look-alikes the same way (a required / phase frame merges into a
   look-alike that holds its contacts): within one phase when the 22 body joints all move < MIN_POSE_CHANGE_M; across phases only
   into the directly preceding / following phase, with no contact landing in between and < CROSS_PHASE_POSE_CHANGE_M.
   The first and the last frame never merge away. Cross-phase look-alikes (next phase, no contact landing between, < 10 cm) are NOT
   merged (CROSS_PHASE_MERGE off); the frame that rule would drop is reported as redundant (duplicate_of = the other keyframe).
7. Coverage: every plan contact that occurs in the draft (scene and self contacts) is in at least one keyframe.
8. A keyframe without any contact moves to the nearest frame with a contact within MAX_AIRBORNE_SHIFT frames (old rule).
"""
import os
import re
import numpy as np

SETTLE, MERGE_FRAMES, SWING_MAX, LEVEL_STEP_M = 2, 6, 12, .10
MIN_POSE_CHANGE_M, MAX_AIRBORNE_SHIFT = .15, 6
CROSS_PHASE_POSE_CHANGE_M = .10   # a phase merges into the PREVIOUS phase only with no contact change between and < 10 cm
CROSS_PHASE_MERGE = False   # off for now; look-alikes merge only within one phase
ANCHOR = ('initial pose', 'final pose')


def _surfaces(plan):
    return {c['id']: (c.get('surface_id') or next((h.get('surface_id') for h in c.get('hypotheses', []) if h.get('surface_id')), None))
            for c in plan['contacts']}


def contact_features(fs):
    return sorted({c['feature'] for e in fs for c in e['contacts'] if not c.get('target_body_feature')})


def contact_walk(fs, plan, parts):
    """Per frame: ((feature, piece index) | None, ...) over parts; landing events [(frame, feature, reason)]."""
    surf = _surfaces(plan); cur = {p: None for p in parts}; k = {p: 0 for p in parts}; sig = {}; events = []
    for e in fs:
        on = {c['feature']: c for c in e['contacts'] if not c.get('target_body_feature')}; row = []
        for p in parts:
            c = on.get(p)
            if c is None: row.append(None); continue
            sid = surf.get(c['id'], c['id']); t = np.asarray(c['target_world'], float)
            if cur[p] is None or sid != cur[p][0] or abs(float(t[2] - cur[p][1][2])) >= LEVEL_STEP_M:
                k[p] += 1; cur[p] = (sid, t); events.append((e['frame'], p, f'{p} -> {sid} f{e["frame"]} (z {t[2]:.2f})'))
            row.append((p, k[p]))
        sig[e['frame']] = tuple(row)
    return sig, events


def swing_frames(fs, swing_max=None):
    swing_max = SWING_MAX if swing_max is None else swing_max
    out = set()
    for p in ('left_sole', 'right_sole'):
        on = [any(c['body_point'] == p and c.get('contact') for c in e['constraints']) for e in fs]; i = 0
        while i < len(on):
            if on[i]: i += 1; continue
            j = i
            while j < len(on) and not on[j]: j += 1
            if 0 < i and j < len(on) and j - i <= swing_max: out |= {fs[x]['frame'] for x in range(i, j)}
            i = j
    return out


def _same(x, y):
    return all(a == b for a, b in zip(x, y) if a is not None and b is not None)


def _landed(why, parts):
    return [parts.index(x) for x in re.findall(r'(\w+) -> ', why) if x in parts]


def select_contact_keyframes(events, fs, plan, joints=None, cross_phase_merge=None, swing_max=None, skip_covered_phase_reps=False, moving_ids=frozenset()):
    """swing_max / skip_covered_phase_reps:
    swing_max = the swing length in frames for THIS motion (a video steps slower than a draft: 14-18 frame transfers vs 7-9);
    skip_covered_phase_reps: a pure phase-representative keyframe whose contacts are all in a neighbouring keyframe is dropped
    (the 'state already in a keyframe' rule of the landings, applied to phase representatives)."""
    cross = CROSS_PHASE_MERGE if cross_phase_merge is None else cross_phase_merge
    first, last = fs[0]['frame'], fs[-1]['frame']; parts = contact_features(fs)
    sig, landings = contact_walk(fs, plan, parts); swing = swing_frames(fs, swing_max)
    phase_of = {e['frame']: e['phase_id'] for e in fs}
    ids = {e['frame'] for e in fs}
    kf = {first: 'initial pose (first frame)', last: 'final pose (last frame)'}; required = set(); reps = {}
    # 2-3. required action frames and one representative per phase (select_keyframes.py, from the draft events)
    phases = list(dict.fromkeys(e['phase_id'] for e in events))
    own_all = {ph: set().union(*[set(e.get('active_contact_ids', [])) for e in events if e['phase_id'] == ph]) for ph in phases}
    for i, ph in enumerate(phases):
        group = [e for e in events if e['phase_id'] == ph]; occ = group[0].get('occurrence', 1); firstrun = [e for e in group if e.get('occurrence', 1) == occ]
        own = own_all[ph] - set().union(*[own_all[phases[j]] for j in (i - 1, i + 1) if 0 <= j < len(phases)])
        doing = [e for e in firstrun if own & set(e.get('active_contact_ids', []))]
        if doing:
            f = max(doing, key=lambda e: (len(own & set(e.get('active_contact_ids', []))), -e['frame']))['frame']; required.add(f)
            kf[f] = kf.get(f, '') + (' + ' if f in kf else '') + f'required action frame of {ph}'
        else:
            f = firstrun[-1]['frame']
        reps[ph] = f
    for ph, f in reps.items():
        if not any(phase_of.get(g) == ph for g in kf): kf[f] = f'phase representative {ph}'
    # 4-5. contact changes, moved off swinging feet, skipped when their state is already in a keyframe
    def settle(f, why):
        i = parts.index(why.split(' ')[0])
        g = min(last, f + SETTLE)
        while g > f and sig[g][i] != sig[f][i]: g -= 1
        if g not in swing: return g
        h = g
        while h <= last and h in swing and sig[h][i] == sig[g][i]: h += 1
        if h <= last and h not in swing and sig[h][i] == sig[g][i]:
            e = min(last, h + SETTLE)
            return e if all(x not in swing and sig[x][i] == sig[g][i] for x in range(h, e + 1)) else h
        return g   # the contact ends before the feet settle: keep it (contact first)
    for f, p, why in landings:
        g = settle(f, why); i = parts.index(p)
        if sig[g][i] is None: continue
        if not any(_same(sig[g], sig[k]) and sig[k][i] == sig[g][i] for k in kf):
            kf[g] = kf.get(g, '') + (' + ' if g in kf else '') + why + (f' (moved from f{f + SETTLE}: foot in swing)' if g > f + SETTLE else '')
    # 7 (coverage map, also used to protect frames while merging)
    act = {}
    for e in fs:
        for c in e['contacts']: act.setdefault(c['id'], set()).add(e['frame'])
    def protected(f, out):
        w = out[f]; rest = [g for g in out if g != f]
        return (w.startswith(ANCHOR) or f in required or
                (phase_of.get(f) and not any(phase_of.get(g) == phase_of[f] for g in rest)) or
                any(f in fr and not any(g in fr for g in rest) for fr in act.values()))
    held = lambda f, why: all(sig[f][i] is not None for i in _landed(why, parts))
    # 6. adjacent duplicates: time (MERGE_FRAMES) then look-alike poses with the same contact state
    J = None if joints is None else np.asarray(joints, float)[:, :22]
    ids_at = {f: {cid for cid, fr in act.items() if f in fr} for f in ids}
    run_of, r = {}, -1   # phase run index per frame (a repeated phase gets a new run)
    for x, e in enumerate(fs):
        if x == 0 or e['phase_id'] != fs[x - 1]['phase_id']: r += 1
        run_of[e['frame']] = r
    landing_frames = {f for f, _, _ in landings}
    def look_alike(a, b):
        if J is None or sig[a] != sig[b]: return False
        d = float(np.linalg.norm(J[a - 1] - J[b - 1], axis=1).max())
        if phase_of.get(a) == phase_of.get(b): return d < MIN_POSE_CHANGE_M
        # next phase only, no contact landing in between, almost the same pose
        return cross and run_of[b] == run_of[a] + 1 and not any(a < f <= b for f in landing_frames) and d < CROSS_PHASE_POSE_CHANGE_M
    absorbed = {}   # kept frame -> phases / required frames it represents after a merge
    changed = True
    while changed:
        changed = False; order = sorted(kf)
        for a, b in zip(order, order[1:]):
            close = b - a < MERGE_FRAMES
            alike = not close and look_alike(a, b)
            if not (close or alike): continue
            for keep, drop in ((b, a), (a, b)):   # prefer the later frame (it holds the earlier landing)
                if kf[drop].startswith(ANCHOR): continue
                # close frames: the kept frame must hold every contact of the dropped one (its phase / required action / landing
                # is then represented there); look-alikes far apart in time keep the stricter protection
                # landing keyframes: the landed contacts must still hold there; phase / required frames: all their contacts must
                if close and not (held(keep, kf[drop]) if ' -> ' in kf[drop] and 'phase' not in kf[drop] else ids_at[drop] <= ids_at[keep]): continue
                # a look-alike with the same contacts merges too, also a required / phase frame (represented by the kept frame); otherwise
                # it keeps the stricter protection
                if alike and not ids_at[drop] <= ids_at[keep] and protected(drop, kf): continue
                absorbed.setdefault(keep, set()).update({phase_of.get(drop)} | absorbed.pop(drop, set()))
                if drop in required: required.add(keep)
                kf[keep] += ' + ' + kf.pop(drop) + (' [merged look-alike]' if alike else ''); changed = True; break
            if changed: break
    # 6b. cross-phase look-alikes are NOT merged; the frame that the cross-phase rule would drop is labelled redundant with the keyframe it
    # duplicates, so later optimization may reuse that keyframe's optimization settings.
    redundant = {}
    if J is not None:
        order = sorted(kf)
        for a, b in zip(order, order[1:]):
            if b - a < MERGE_FRAMES or phase_of.get(a) == phase_of.get(b) or sig[a] != sig[b]: continue
            d = float(np.linalg.norm(J[a - 1] - J[b - 1], axis=1).max())
            if not (run_of[b] == run_of[a] + 1 and not any(a < f <= b for f in landing_frames) and d < CROSS_PHASE_POSE_CHANGE_M): continue
            for keep, drop in ((b, a), (a, b)):
                if kf[drop].startswith(ANCHOR) or drop in redundant or not ids_at[drop] <= ids_at[keep]: continue
                redundant[drop] = dict(duplicate_of=keep, max_joint_change_m=round(d, 4), phases=[phase_of.get(drop), phase_of.get(keep)],
                                       same_contacts=sorted(ids_at[drop]),
                                       note='kept (phase coverage); near-duplicate of the other keyframe -- its optimization settings may be reused')
                kf[drop] += f' [redundant: ~f{keep}, {d * 100:.1f} cm]'; break
    # 6c. (opt-in) a keyframe that is ONLY a phase representative and whose contacts all lie in a neighbouring keyframe adds no state
    skipped_reps = {}
    if skip_covered_phase_reps:
        changed = True
        while changed:
            changed = False; order = sorted(kf)
            for x, f in enumerate(order):
                if not kf[f].startswith('phase representative') or ' + ' in kf[f] or f in required: continue
                # (operate_mill h1: both handwheel-turning phase representatives were skipped as 'covered' by the end frames -> keyframes 0
                # + 152 only): a contact on a MOVING part is the same id in a different mechanism state, so such a representative is never
                # covered
                if ids_at[f] & set(moving_ids): continue
                for g in [order[y] for y in (x - 1, x + 1) if 0 <= y < len(order)]:
                    # covered only when the pose is a look-alike too (all joints within CROSS_PHASE_POSE_CHANGE_M); a subset contact set
                    # alone cascaded r2-r5 away (grasp, carry, press -> keyframes 0 + 152)
                    if J is None or float(np.linalg.norm(J[f - 1] - J[g - 1], axis=1).max()) >= CROSS_PHASE_POSE_CHANGE_M: continue
                    if ids_at[f] <= ids_at[g]:
                        skipped_reps[f] = dict(reason=kf.pop(f), contacts=sorted(ids_at[f]), covered_by=g); changed = True; break
                if changed: break
    # 7. every plan contact that occurs in the draft is in a keyframe
    added = []
    for cid in [c['id'] for c in plan['contacts']]:
        fr = sorted(act.get(cid, ()))
        if not fr or any(f in fr for f in kf): continue
        runs, r = [], [fr[0]]
        for f in fr[1:]:
            if f == r[-1] + 1: r.append(f)
            else: runs.append(r); r = [f]
        runs.append(r); run = max(runs, key=len); good = [f for f in run if f not in swing] or run
        f = good[len(good) // 2]; kf[f] = kf.get(f, '') + (' + ' if f in kf else '') + f'plan contact {cid} (coverage)'; added.append(f)
    # 8. keyframes without any contact move to the nearest contact frame (old rule)
    shifts = {}
    for f in sorted(kf):
        if any(x is not None for x in sig[f]) or any(f in v for v in act.values()): continue
        cand = [g for g in range(max(first, f - MAX_AIRBORNE_SHIFT), min(last, f + MAX_AIRBORNE_SHIFT) + 1)
                if g not in kf and any(g in v for v in act.values())]
        if cand:
            g = min(cand, key=lambda g: (abs(g - f), -g)); kf[g] = kf.pop(f) + f'; moved from airborne frame {f}'; shifts[f] = g
    kf = dict(sorted(kf.items()))
    report = dict(policy='select_keyframes_contact_v1', selected_frames=list(kf), reasons={str(f): w for f, w in kf.items()},
                  required_action_frames=sorted(required & set(kf)), phase_representatives=reps,
                  phases_covered={ph: [f for f in kf if phase_of.get(f) == ph or ph in absorbed.get(f, ())] for ph in phases},
                  plan_contacts_covered={cid: [f for f in kf if f in fr] for cid, fr in act.items()},
                  plan_contacts_never_in_draft=[c['id'] for c in plan['contacts'] if c['id'] not in act],
                  coverage_added=added, airborne_shifts=shifts, skipped_phase_representatives={str(k): v for k, v in skipped_reps.items()}, redundant={str(k): v for k, v in sorted(redundant.items())},
                  settings=dict(settle=SETTLE, merge_frames=MERGE_FRAMES, swing_max=SWING_MAX if swing_max is None else swing_max, skip_covered_phase_reps=skip_covered_phase_reps, level_step_m=LEVEL_STEP_M,
                                min_pose_change_m=MIN_POSE_CHANGE_M, cross_phase_merge=cross, cross_phase_pose_change_m=CROSS_PHASE_POSE_CHANGE_M, max_airborne_shift=MAX_AIRBORNE_SHIFT, cap=None))
    return list(kf), report


def as_events(events, fs, frames, reasons):
    """Selected frames as draft-event records (the consumers -- verify, fit.py, video_gen -- read event fields): an authored event
    at that frame is used as is; another frame copies the nearest earlier event of its phase (body_contacts, checks, occurrence)
    and takes the frame's own controls and active contact ids from frame_specs."""
    by = {e['frame']: e for e in events}; spec = {e['frame']: e for e in fs}; out = []
    for f in frames:
        if f in by: e = dict(by[f])
        else:
            s = spec[f]; same = [e for e in events if e['phase_id'] == s['phase_id']]
            base = max([e for e in same if e['frame'] <= f], key=lambda e: e['frame'], default=None) or (same[0] if same else events[0])
            e = dict(base, frame=f, phase_id=s['phase_id'], action=s.get('action', base.get('action')), derived_from_event=base['frame'],
                     active_contact_ids=sorted(c['id'] for c in s.get('contacts', [])))
            for k in ('pelvis_world', 'pelvis_pitch', 'spine_angles'):
                if k in s: e[k] = s[k]
        e['selection_reason'] = reasons[str(f)]; out.append(e)
    return out


VIDEO_MAX_KEYFRAMES = 8


def video_subset(selection, fs, max_n=VIDEO_MAX_KEYFRAMES):
    """the Ref2VA input keyframes, a subset of the
    draft keyframes (A/B/C keeps all of them). Dropped, in this order, until <= max_n remain:
      1. redundant keyframes (near-duplicates of another keyframe);
      2. contact-change keyframes that are not a phase representative (repeated climbing steps), each time the one whose removal
         leaves the smallest time gap;
      3. phase representatives, the same way.
    Never dropped: the first / last frame and required action frames. A frame that is the last keyframe of a plan contact is never
    dropped either. selection = draft_review_selection.json (contact rule: reasons / redundant)."""
    frames = sorted(int(e['frame']) for e in selection['events']); reasons = selection.get('reasons') or {}
    red = {int(k): v for k, v in (selection.get('redundant') or {}).items()}
    # redundant keyframes are always left out of the video input, also below max_n (same fixed / plan-coverage protection as below).
    # VIDEO_DROP_REDUNDANT=0 = old rule (drop them only to get under max_n).
    drop_red = os.environ.get('VIDEO_DROP_REDUNDANT', '1') != '0'
    if len(frames) <= max_n and not (drop_red and set(red) & set(frames)): return frames, {}
    spec = {e['frame']: {c['id'] for c in e.get('contacts', [])} for e in fs}
    req = set(selection.get('required_action_frames') or [])
    def kind(f):
        w = reasons.get(str(f), '')
        if f in (frames[0], frames[-1]) or f in req or 'required action' in w: return 'fixed'
        if f in red: return 'redundant'
        return 'phase' if 'phase representative' in w or 'Representative' in w else 'contact'
    kept = list(frames); dropped = {}
    def ok_(f, kept):
        return all(any(c in spec.get(g, ()) for g in kept if g != f) for c in spec.get(f, ()))
    while len(kept) > max_n or (drop_red and any(kind(f) == 'redundant' and ok_(f, kept) for f in kept)):
        def ok(f):   # every plan contact of f still appears in another kept keyframe
            return all(any(c in spec.get(g, ()) for g in kept if g != f) for c in spec.get(f, ()))
        best = None
        for tier in (('redundant',) if len(kept) <= max_n else ('redundant', 'contact', 'phase')):
            cand = [f for f in kept if kind(f) == tier and ok(f)]
            if cand:
                gap = lambda f: kept[kept.index(f) + 1] - kept[kept.index(f) - 1]
                best = min(cand, key=lambda f: (gap(f), f)); break
        if best is None: break   # only fixed / coverage-critical frames left
        i = kept.index(best)
        dropped[best] = dict(tier=kind(best), gap_after=[kept[i - 1], kept[i + 1]],
                             reason=(f"redundant: near-duplicate of f{red[best]['duplicate_of']}" if best in red else
                                     f"{kind(best)} keyframe whose removal leaves the smallest gap (f{kept[i - 1]} -> f{kept[i + 1]})"))
        kept.remove(best)
    return kept, dropped
