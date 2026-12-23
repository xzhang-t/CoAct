"""Video keyframes from the re-planned contacts.

The draft's keyframe selector (canonical_motion/select_keyframes_contact.select_contact_keyframes: phase coverage + contact changes on
surface pieces + no swinging foot + duplicate merge + every contact covered + no airborne keyframe) run unchanged on the VIDEO:
  phases the agent's revised phases (contact_replan semantic_plan) over their video frames; frames they do not cover take the
            non-divergent draft phases re-timed to the video (divergence.json), with the geometry episodes that matched their plan
            contacts ('found'), clipped to the phase.
  contacts the final grounded plan (scan_hole_completion/grounded_plan.json when it exists, else grounded_plan.json); contacts
            without a target (released / scan hole / unresolved) are not contacts. Contact id as in the draft: one id per contact over
            all frames = the agent's plan_contact_id, else part + plan surface (or object); a new tread is a landing by its height.
  joints SMPL-X J_regressor x the aligned GVHMR vertices (motion_fit base_verts_world), 22 body joints (look-alike merge).
Video frame v is selector frame v + 1 (the selector is 1-based). No model calls.
    python -m hsi.video_chain.video_keyframes <chain> --replan <contact_replan dir> [--page DIR] (agent env)"""
import hsi_paths
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / 'hsi')]
from hsi.canonical_motion.select_keyframes_contact import select_contact_keyframes

from hsi.canonical_motion.select_keyframes_contact import SETTLE
NO_TARGET = ('released_no_surface', 'scan_hole', 'unresolved')
import os
DRAFT_PHASE_TARGET = os.environ.get('DRAFT_PHASE_TARGET', 'draft')   # matched draft contacts keep the draft target ('video' = old episode point)
FOOT_VIDEO_M = float(os.environ.get('FOOT_VIDEO_M', '0.10'))   # feet farther than this from their draft step keep the video point


def jl(p): return json.loads(Path(p).read_text())


def build(O, R):
    sem = jl(R / 'semantic_plan.json'); div = jl(R / 'divergence.json')
    # final plan: reviewed (contact_review.json applied, replan_chain review) > final > completion > pre-completion
    fin = R / 'scan_hole_completion/grounded_plan.json'
    g = jl(next(q for q in (R / 'grounded_plan_reviewed.json', R / 'grounded_plan_final.json', fin, R / 'grounded_plan.json') if q.exists()))
    prop = jl(R / 'scan_hole_completion/geometry/proposals.json') if fin.exists() else jl(O / 'geometry_contacts_test/proposals.json')
    T = len(next(iter(prop['frames'].values())))
    # phases per video frame: revised phases, then non-divergent draft phases for the frames left over
    phase = [None] * T; src = {}
    for p in sem['revised_phases']:
        for v in range(int(p['video_start']), int(p['video_end']) + 1): phase[v] = p['id']
        src[p['id']] = 'revised'
    rows = [dict(r, origin='grounded') for r in g if r.get('target') is not None and r['source'] not in NO_TARGET]
    import moving_contacts as mc
    mp = O / 'moving_assets/moving_assets.json'; MAN = jl(mp) if mp.exists() else None; MAN_PARTS = mc.moving_parts(MAN) if MAN else {}
    ep = {(e['part'], e['start'], e['end']): e for e in prop['episodes']}
    for d in div:
        if d['divergent']: continue
        a, b = d['video_frames']
        free = [v for v in range(T) if phase[v] is None and (a <= v <= b or (v < a and all(phase[u] is None for u in range(v, a))))]
        if not free: continue
        for v in free: phase[v] = d['phase']
        src[d['phase']] = 'draft (not divergent)'; lo, hi = min(free), max(free)
        for f in d['found']:
            # a draft contact bound to a MOVING part (the hands on the tiller while pumping) is one moving-part row over the phase from its
            # first grasp episode -- the geometry episodes only find the frames the hand is still near the scan (vf31-37, 38-39, 85-93),
            # never while it pumps the handle
            pid = mc.part_for_contact(MAN, f['contact']) if MAN else None
            if pid:
                eps_in = [max(s, lo) for s, e, _ in f['episodes'] if e >= lo and s <= hi]
                a0 = min(eps_in) if eps_in else lo
                fr = prop['frames'].get(f['part']) or []
                g = np.median([fr[v]['gvhmr'] for v in range(a0, hi + 1) if v < len(fr) and fr[v].get('gvhmr') is not None], 0) if fr else None
                if g is not None and a0 <= hi:
                    rows.append(dict(phase=d['phase'], part=f['part'], object_id=MAN_PARTS[pid].get('object_id') or pid, surface_id=pid, function='grasp', start=a0, end=hi,
                                     target=np.round(g, 4).tolist(), source='moving_part', plan_contact_id=f['contact'], origin='draft_phase',
                                     note='draft contact on a moving part over the draft phase; video_pedal_transforms sets the posed-part target'))
                continue
            for s, e, obj in f['episodes']:
                s2, e2 = max(s, lo), min(e, hi)
                if s2 > e2: continue
                x = ep.get((f['part'], s, e)) or {}
                # the phase is not divergent = this draft contact was matched in the video -> the DRAFT's target (its draft frame nearest
                # the episode middle), the video episode gives only the timing. The episode point (nearest scan point to the still GVHMR
                # limb) had put pull_up h0's palms on the ceiling (GVHMR palms 9 cm high, the bar 9 cm under it). DRAFT_PHASE_TARGET=video =
                # old.
                if DRAFT_PHASE_TARGET == 'draft' and f.get('draft'):
                    vd, t = min(f['draft'], key=lambda q: abs(q[0] - (s2 + e2) / 2))
                    # a FOOT whose draft step lies > FOOT_VIDEO_M from the video's still-foot point keeps the video point -- the draft's
                    # step positions while walking / turning are not where the video person steps (flop h1 b_turn: 17-23 cm). Hands / body
                    # keep the draft target.
                    vt = x.get('target')
                    if any(k in f['part'] for k in ('sole', 'heel', 'toe', 'foot')) and vt is not None and np.linalg.norm(np.subtract(vt, t)) > FOOT_VIDEO_M:
                        rows.append(dict(phase=d['phase'], part=f['part'], object_id=obj, surface_id=None, function='support', start=s2, end=e2,
                                         target=vt, source='draft_phase_episode', plan_contact_id=f['contact'], origin='draft_phase', draft_target=t,
                                         note=f"foot: draft step {np.linalg.norm(np.subtract(vt, t)) * 100:.0f} cm from the video point -> video point"))
                        continue
                    rows.append(dict(phase=d['phase'], part=f['part'], object_id=f.get('draft_object') or obj, surface_id=None, function='support', start=s2, end=e2,
                                     target=t, source='draft_phase_draft_target', plan_contact_id=f['contact'], origin='draft_phase', video_target=x.get('target'),
                                     note=f"matched video episode vf{s}-{e} on {obj}; target = the draft's at vf{vd}"))
                    continue
                rows.append(dict(phase=d['phase'], part=f['part'], object_id=obj, surface_id=None, function='support', start=s2, end=e2,
                                 target=x.get('target'), source='draft_phase_episode', plan_contact_id=f['contact'], origin='draft_phase'))
    for v in range(T):   # anything still uncovered: nearest phase
        if phase[v] is None: phase[v] = next(phase[u] for u in sorted(range(T), key=lambda u: abs(u - v)) if phase[u] is not None)
    rows = [r for r in rows if r.get('target') is not None]
    # (flop_beanbag h1: the revised phases ended at vf121 of 153 and no draft phase covered the rest -> vf122-152 had NO contact row, vf152
    # kept its GVHMR input pose 6 cm inside the beanbag): frames no contact row covers at all, before the first / after the last covered
    # frame, take the rows of that first / last covered frame, each only when its limb stays still there (contact_replan.STILL_CMF).
    # Contacts released earlier stay released; moving-part rows follow their part and are not extended.
    from hsi.video_chain.contact_replan import STILL_CMF
    live = [r for r in rows if r.get('source') != 'moving_part']
    if live:
        lo, hi = min(int(r['start']) for r in live), max(int(r['end']) for r in live)
        still = lambda part, fs: all(float((prop['frames'].get(part) or [{}] * T)[f].get('speed_cmf', 0)) <= STILL_CMF for f in fs)
        for r in live:
            if hi < T - 1 and int(r['end']) == hi and still(r['part'], range(hi + 1, T)):
                r['grounded_span'] = r.get('grounded_span') or [int(r['start']), int(r['end'])]; r['end'] = T - 1
            if lo > 0 and int(r['start']) == lo and still(r['part'], range(0, lo)):
                r['grounded_span'] = r.get('grounded_span') or [int(r['start']), int(r['end'])]; r['start'] = 0
    # contact ids as in the draft: ONE id per plan contact over all frames (c_left_sole_floor while walking, c_right_sole_rung over every
    # tread -- a new tread is a landing through its height, LEVEL_STEP_M), i.e. the plan_contact_id; a contact the plan does not have: part
    # + plan surface (or object). No splitting by target distance.
    rows.sort(key=lambda r: (r['part'], int(r['start'])))
    # the AGENT's contact identity (semantic plan), not the id the grounding fills in when a draft target agrees (plan_agrees sets
    # plan_contact_id = the draft contact's id: the vf60-85 bed-frame grasps became c_*_palm_ladder while vf23-59 were not)
    agent_id = {(ph['id'], c['part'], int(c['start']), int(c['end'])): c.get('plan_contact_id') for ph in sem['revised_phases'] for c in ph.get('contacts', [])}
    for r in rows:
        span = list(r.get('phase_span') or r.get('grounded_span') or [r['start'], r['end']])   # the agent's own row (clip_intermittent / extend_to_endpoints move start/end)
        if not r.get('phase_span'):
            ee = r.get('endpoint_extended') or {}; span = [ee['start'][0] if 'start' in ee else span[0], ee['end'][0] if 'end' in ee else span[1]]
        k = (r['phase'], r['part'], int(span[0]), int(span[1]))
        pid = agent_id[k] if k in agent_id else r.get('plan_contact_id')
        r['cid'] = pid or f"v_{r['part']}_{r.get('surface_id') or r['object_id']}"
    plan = dict(contacts=[dict(id=c, surface_id=next(f"{r['object_id']}:{r.get('surface_id') or ''}" for r in rows if r['cid'] == c)) for c in dict.fromkeys(r['cid'] for r in rows)])
    fs = []
    for v in range(T):
        act = [r for r in rows if int(r['start']) <= v <= int(r['end'])]
        fs.append(dict(frame=v + 1, phase_id=phase[v], contacts=[dict(id=r['cid'], feature=r['part'], target_world=r['target']) for r in act],
                       constraints=[dict(body_point=r['part'], contact=True) for r in act]))
    # Phase events: the draft's phase endpoint is an authored FULL-SUPPORT pose; the agent's video phases end wherever the narration does,
    # often just after a release (vf85 right foot up, vf124 right hand up). Video phase event = the phase's held state with the MOST
    # contacts (any length: vf75 both feet on the ladder lasts one frame), at its end -- SETTLE frames earlier when a contact releases right
    # after (symmetric to landing + SETTLE).
    events = []; ids = [tuple(sorted({c['id'] for c in e['contacts']})) for e in fs]; runs = []; v = 0
    # a phase's held state counts the contacts of ITS OWN rows only (the agent lists every contact a phase holds); frames where its own rows
    # give none keep all rows. EVENT_OWN_PHASE=0 = old.
    import os
    if os.environ.get('EVENT_OWN_PHASE', '1') != '0':
        own = [tuple(sorted({r['cid'] for r in rows if int(r['start']) <= v <= int(r['end']) and r.get('phase') == fs[v]['phase_id']})) for v in range(T)]
        ids = [o if o else i for o, i in zip(own, ids)]
    while v < T:
        w = v
        while w + 1 < T and ids[w + 1] == ids[v] and fs[w + 1]['phase_id'] == fs[v]['phase_id']: w += 1
        runs.append((v, w)); v = w + 1
    for ph in dict.fromkeys(e['phase_id'] for e in fs):
        rs = [r for r in runs if fs[r[0]]['phase_id'] == ph and ids[r[0]]] or [r for r in runs if fs[r[0]]['phase_id'] == ph]
        a, b = max(rs, key=lambda r: (len(ids[r[0]]), r[1] - r[0]))
        release = b + 1 < T and not set(ids[a]) <= set(ids[b + 1]); f = max(a, b - SETTLE) if release else b
        events.append(dict(frame=f + 1, phase_id=ph, occurrence=1, active_contact_ids=list(ids[a]), held=[a, b]))
    events.sort(key=lambda e: e['frame'])
    return fs, events, plan, rows, src


def joints(O, motion=None):
    V = np.load(motion or O / 'motion_fit/motion_fit.npz')['base_verts_world'].astype(float)   # chain: --motion = the B-aligned base motion
    Jr = np.load(Path(hsi_paths.smplx('neutral')), allow_pickle=True)['J_regressor']
    return np.einsum('jv,tvc->tjc', Jr, V)[:, :22]


def sole_gaps(fs):
    """Frames a sole is off between two contacts of that sole (its transfers)."""
    out = []
    for p in ('left_sole', 'right_sole'):
        on = [any(c['body_point'] == p and c.get('contact') for c in e.get('constraints', [])) for e in fs]; i = 0
        while i < len(on):
            if on[i]: i += 1; continue
            j = i
            while j < len(on) and not on[j]: j += 1
            if 0 < i and j < len(on): out.append(j - i)
            i = j
    return out


def video_swing_max(fs, draft_fs):
    """SWING_MAX (12, tuned on drafts) scaled by the median sole transfer of
    the video over that of the draft."""
    from hsi.canonical_motion.select_keyframes_contact import SWING_MAX
    v, d = sole_gaps(fs), sole_gaps(draft_fs)
    if not v or not d: return SWING_MAX, dict(video_gaps=v, draft_gaps=d)
    return max(SWING_MAX, int(round(SWING_MAX * float(np.median(v)) / float(np.median(d))))), dict(video_gaps=v, draft_gaps=d)


def run(chain, replan, page=None, matching=None, motion=None):
    O = Path(chain).resolve(); R = Path(replan).resolve()
    fs, events, plan, rows, src = build(O, R)
    hyp = Path(jl(O / 'audit_config.json')['hypothesis_dir']); ex = jl(hyp / 'run_config.json')['example']
    sm, gaps = video_swing_max(fs, jl(hyp / f'draft/{ex}/frame_specs.json'))
    mov = {r.get('cid') for r in rows if r.get('source') == 'moving_part'} - {None}   # moving-part contacts
    frames, rep = select_contact_keyframes(events, fs, plan, joints(O, motion), swing_max=sm, skip_covered_phase_reps=True, moving_ids=frozenset(mov))
    vf = [f - 1 for f in frames]
    old = [int(x) for x in jl(O / 'rich_contacts/full_contacts.json')['representative_frames']] if (O / 'rich_contacts/full_contacts.json').exists() and not (O / 'replan_inputs.json').exists() else []
    contacts_at = {v: [f"{c['feature']}:{c['id']}" for c in fs[v]['contacts']] for v in vf}
    out = dict(video_keyframes=vf, previous_video_keyframes=old, reasons={str(f - 1): rep['reasons'][str(f)] for f in frames},
               contacts_at=contacts_at, phase_source=src,
               contacts_covered={c: [f - 1 for f in fr] for c, fr in rep['plan_contacts_covered'].items()},
               uncovered=[c for c, fr in rep['plan_contacts_covered'].items() if not fr], redundant=rep['redundant'], airborne_shifts=rep['airborne_shifts'],
               contacts=[dict(id=r['cid'], part=r['part'], object_id=r['object_id'], surface_id=r.get('surface_id'), phase=r['phase'], start=int(r['start']),
                              end=int(r['end']), target=r['target'], source=r['source'], **({'grounded_span': r['grounded_span']} if r.get('grounded_span') else {})) for r in rows],
               swing_max=sm, sole_transfer_frames=gaps, phase_events=[dict(phase=e['phase_id'], held=e['held'], frame=e['frame'] - 1, contacts=e['active_contact_ids']) for e in events],
               skipped_phase_representatives={str(int(k) - 1): v for k, v in rep.get('skipped_phase_representatives', {}).items()},
               selector_report={k: v for k, v in rep.items() if k not in ('reasons',)}, note='video frame = selector frame - 1')
    (R / 'video_keyframes.json').write_text(json.dumps(out, indent=1, default=str))
    print('SWING_MAX', sm, gaps, flush=True); print('VIDEO_KEYFRAMES', vf, 'previous', old, flush=True)
    print('SKIPPED_PHASE_REPS', out['skipped_phase_representatives'], flush=True)
    for v in vf: print(f'  vf{v}: {out["reasons"][str(v)]}  | {", ".join(contacts_at[v])}')
    if page: make_page(O, R, out, Path(page), matching)
    else:   # chain: the contact-state draft match is always recorded (draft pose candidate of A/B/C uses the exact ones)
        from hsi.video_chain.contact_replan import Inputs
        fin = R / 'scan_hole_completion/geometry/proposals.json'; I = Inputs(O, matching, proposals=fin if fin.exists() else None)
        rows = [dict(part=c['part'], object_id=c['object_id'], surface_id=c.get('surface_id'), target=c['target'], start=c['start'], end=c['end']) for c in out['contacts']]
        out['draft_match'] = {'video_keyframes': {str(v): m for v, m in contact_match(I, rows, out['video_keyframes']).items()}}
        (R / 'video_keyframes.json').write_text(json.dumps(out, indent=1, default=str))
    return out


LEVEL_M = .10   # same surface piece: same object and contact height within this (ladder treads ~0.22 m apart)


def contact_match(I, rows, frames):
    """the draft frame of each video frame from the CONTACT STATE only.
    State = {body part: (object, contact height)} -- video: the final grounded contacts active at that frame; draft: frame_specs
    scene contacts (object = nearest planner sample of the target). Two states are equal when they have the same parts in contact
    and every part is on the same object within LEVEL_M in height. Exact matches form runs of draft frames; the run used is the first
    one nearest the keyframe-calibrated draft time, the frame = that time clamped into the run.
    No exact match -> the draft frames with the most agreeing parts and fewest differences, flagged 'partial' with the differences."""
    parts = set(I.parts)
    # both sides labelled the same way: object = nearest planner sample of the target (the agent's object_id can name another part of
    # the same structure, e.g. bunk_bed guardrail vs the draft's ladder rail sample)
    def vstate(v): return {r['part']: (I.nearest_object(np.asarray(r['target'], float))[0], float(r['target'][2]), r.get('surface_id')) for r in rows if int(r['start']) <= v <= int(r['end'])}
    dst = {}
    for sp in I.specs:
        st = {}
        for c in sp.get('contacts', []):
            if c.get('target_body_feature') or c.get('target_world') is None or c['feature'] not in parts: continue
            st[c['feature']] = (I.nearest_object(np.asarray(c['target_world'], float))[0], float(c['target_world'][2]), I.contact_surface.get(c.get('id')))
        dst[sp['frame']] = st
    # same piece: the same plan surface when both name one (guardrail top z1.53 vs mattress z1.44 are both 'bunk_bed' and 9 cm apart),
    # else the same object; and the same height within LEVEL_M (ladder treads)
    same = lambda a, b: (a[2] == b[2] if a[2] and b[2] else a[0] == b[0]) and abs(a[1] - b[1]) < LEVEL_M
    nm = lambda a: a[2] or a[0]
    def diff(vs, ds):
        out = []
        for p in sorted(set(vs) | set(ds)):
            if p not in ds: out.append(f'{p}: video on {nm(vs[p])} z{vs[p][1]:.2f}, draft free')
            elif p not in vs: out.append(f'{p}: video free, draft on {nm(ds[p])} z{ds[p][1]:.2f}')
            elif not same(vs[p], ds[p]): out.append(f'{p}: video {nm(vs[p])} z{vs[p][1]:.2f}, draft {nm(ds[p])} z{ds[p][1]:.2f}')
        return out
    # equal contact states repeat across the draft (both soles + one grip: f1-3, 10-12, ..., 58-65) and "the first run after the previous
    # match" took the approach-phase f11 for vf86/106/152 (calibrated draft f65/84/120) -> stage B turned the feet to the approach heading
    # (~180 deg off). The contact state still decides; among the EQUALLY matching runs / candidates the one nearest the keyframe-calibrated
    # draft time wins (DRAFT_MATCH_TIME=0 = old rule).
    K = sorted((m[1], m[0]) for m in getattr(I, 'match', []) or [])
    t_of = (lambda v: float(np.interp(v, [a for a, _ in K], [b for _, b in K]))) if len(K) >= 2 and os.environ.get('DRAFT_MATCH_TIME', '1') != '0' else None
    gap = lambda r, t: 0. if r[0] <= t <= r[-1] else min(abs(r[0] - t), abs(r[-1] - t))
    res = {}; prev = 0
    for v in sorted(frames):
        vs = vstate(v); ok = [f for f in sorted(dst) if not diff(vs, dst[f])]
        runs = []
        for f in ok:
            if runs and f == runs[-1][-1] + 1: runs[-1].append(f)
            else: runs.append([f])
        t = t_of(v) if t_of else None
        if runs:
            if t is None: run = next((r for r in runs if r[-1] >= prev), runs[0]); f = run[len(run) // 2]
            else: run = min(runs, key=lambda r: (gap(r, t), r[0])); f = int(round(min(max(t, run[0]), run[-1])))
            prev = f
            res[v] = dict(draft_frame=f, exact=True, run=[run[0], run[-1]], all_runs=[[r[0], r[-1]] for r in runs], differences=[], video_state=vs,
                          calibrated_draft_time=None if t is None else round(t, 1))
        else:
            sc = {f: (sum(p in dst[f] and same(vs[p], dst[f][p]) for p in vs), -len(diff(vs, dst[f]))) for f in dst}
            best = max(sc.values()); cand = [f for f in sorted(dst) if sc[f] == best]
            f = next((g for g in cand if g >= prev), cand[0]) if t is None else min(cand, key=lambda g: (abs(g - t), g))
            res[v] = dict(draft_frame=f, exact=False, run=None, all_runs=[], differences=diff(vs, dst[f]), video_state=vs, agreeing_parts=best[0],
                          calibrated_draft_time=None if t is None else round(t, 1))
    return res


def make_page(O, R, out, D, matching=None):
    from hsi.video_chain.contact_replan import Inputs, frame_sheet
    from PIL import Image
    import html
    D.mkdir(parents=True, exist_ok=True); fin = R / 'scan_hole_completion/geometry/proposals.json'
    I = Inputs(O, matching, proposals=fin if fin.exists() else None)
    rows = [dict(part=c['part'], object_id=c['object_id'], surface_id=c.get('surface_id'), target=c['target'], start=c['start'], end=c['end']) for c in out['contacts']]
    dmap = {}
    for key in ('video_keyframes', 'previous_video_keyframes'):
        dmap.update({(key, v): m for v, m in contact_match(I, rows, out[key]).items()})
    out['draft_match'] = {k: {str(v): m for (kk, v), m in dmap.items() if kk == k} for k in ('video_keyframes', 'previous_video_keyframes')}
    (R / 'video_keyframes.json').write_text(json.dumps(out, indent=1, default=str))
    for f in {m['draft_frame'] for m in dmap.values()}:
        src = I.hyp / f'draft/{I.ex}/frames/frame_{f:04d}.png'
        if src.exists(): im = Image.open(src).convert('RGB'); im.thumbnail((640, 640)); im.save(D / f'draft_f{f:03d}.jpg', quality=88)
    cards = []
    for tag, frames in (('new', out['video_keyframes']), ('old', out['previous_video_keyframes'])):
        for v in frames:
            frame_sheet(I, [v], D / f'{tag}_vf{v:03d}.jpg', cols=1, scale=.45)
        cards.append((tag, frames))
    E = html.escape
    def card(tag, v):
        info = E(out['reasons'].get(str(v), '')) if tag == 'new' else ''
        m = dmap[('video_keyframes' if tag == 'new' else 'previous_video_keyframes', v)]; f = m['draft_frame']
        st = ', '.join(f"{p} {sf or o} z{z:.2f}" for p, (o, z, sf) in sorted(m['video_state'].items())) or 'no contact'
        how = (f"same contacts in draft f{m['run'][0]}-{m['run'][1]}" + (f" (all runs {m['all_runs']})" if len(m['all_runs']) > 1 else '')) if m['exact'] else \
              "<span class=w>no draft frame with the same contacts; closest: " + E('; '.join(m['differences'])) + "</span>"
        return (f"<div class=c><div class=p><img src='{tag}_vf{v:03d}.jpg'><img src='draft_f{f:03d}.jpg'></div><b>vf{v}</b> &harr; draft f{f} &middot; {how}"
                f"<div class=k>{E(st)}</div><div class=r>{info}</div></div>")
    cov = ''.join(f"<tr><td>{E(c)}</td><td>{E(str(fr))}</td></tr>" for c, fr in out['contacts_covered'].items())
    doc = f"""<!doctype html><meta charset=utf-8><title>Video keyframes</title><style>body{{font:14px system-ui;margin:16px;background:#fafafa;color:#222}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:10px}}.p{{display:grid;grid-template-columns:1fr 1fr;gap:4px}}.w{{color:#c60;font-size:12px}}.c{{background:#fff;border:1px solid #ddd;padding:6px}}.c img{{width:100%}}
.r{{color:#555;font-size:12px}}.k{{font-size:12px;color:#0a5}}td{{border-bottom:1px solid #eee;padding:2px 8px;font-size:12px}}</style>
<h1>bunk h0 video keyframes from the re-planned contacts</h1><p>Left: video frame (GVHMR hands / feet / knees marked). Right: the draft frame with the same contact state (same parts in contact, each on the same plan surface -- or the same object when the video contact has no plan surface -- at the same height within 10 cm); middle of the matching run.</p><p>New (draft selector on the video contacts): {out['video_keyframes']}<br>Previous (draft keyframe matching): {out['previous_video_keyframes']}<br>
Uncovered contacts: {E(str(out['uncovered']))}</p><h2>New</h2><div class=g>{''.join(card('new', v) for v in out['video_keyframes'])}</div>
<h2>Previous</h2><div class=g>{''.join(card('old', v) for v in out['previous_video_keyframes'])}</div><h2>Contact coverage</h2><table>{cov}</table>"""
    (D / 'index.html').write_text(doc); print('PAGE', D / 'index.html')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('chain', type=Path); ap.add_argument('--replan', type=Path, required=True); ap.add_argument('--page', type=Path); ap.add_argument('--matching', type=Path)
    ap.add_argument('--motion', type=Path, help='base motion npz (base_verts_world); default <chain>/motion_fit/motion_fit.npz')
    a = ap.parse_args(); run(a.chain, a.replan, a.page, a.matching, a.motion)


if __name__ == '__main__': main()
