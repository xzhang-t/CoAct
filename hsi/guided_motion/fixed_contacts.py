"""FIXED plan contacts are binding for the draft author. This module only checks PRESENCE: every contact with
lock 'fixed' must be declared active in the frames the plan gives it (established in / maintained through / active at the end of a
phase; plan_locks.active_phases semantics). Geometry is checked separately by verify.py: fixed errors FAIL quality and enter the
affected-pose repair queue (fixed_pose_policy.py); they are not exempt or evidence of a strategy conflict by themselves.
Roman chair h1 attempt 2 dropped both instep-under-roller contacts ("hook unreachable") and
the verifier passed it "for re-planning"; the feet were never locked.
  coverage(plan, frames) -> [] when every fixed contact is present where required, else one record per violation.
frames: the authored per-frame pose dicts (frame 1-based, phase_id, contacts=[{id,...}]).
"""
MAINTAIN_FRACTION = .8   # a maintained contact may be re-established across short transitions; 80 % of the phase frames + the phase end


def _runs(frames, pid):
    """contiguous runs of 1-based frame numbers carrying phase pid (repeat_blocks give one run per repeat)."""
    runs, cur = [], []
    for p in frames:
        if p.get('phase_id') == pid: cur.append(int(p['frame']))
        elif cur: runs.append(cur); cur = []
    if cur: runs.append(cur)
    return runs


def _transient(ph, cid):
    """established and released within this phase and not active at its end (a strike, a tap, a button press)."""
    ops = {e.get('operation') for e in ph.get('contact_events', []) if e.get('contact_id') == cid}
    return 'establish' in ops and 'release' in ops and cid not in ph.get('active_contacts_at_end', [])


def required(plan, frames, cid):
    """Required continuous support frames and explicit phase endpoints.

    An intermittent contact (walking, stepping, release/replant) must not inherit
    the dense maintained-contact percentage. Its per-phase occurrence is checked
    separately; explicitly active phase endpoints remain mandatory.
    """
    req = {}
    intermittent=next((c.get('motion')=='intermittent' for c in plan.get('contacts',[]) if c['id']==cid),False)
    for ph in plan.get('phases', []):
        ev = [e for e in ph.get('contact_events', []) if e.get('contact_id') == cid]
        # a contact the same phase also releases is transient -- coverage asks for it somewhere in each run, not at the phase end
        transient = _transient(ph, cid)
        at_end = cid in ph.get('active_contacts_at_end', []) or (any(e.get('operation') == 'establish' for e in ev) and not transient)
        maintain = any(e.get('operation') == 'maintain' for e in ev)
        for run in _runs(frames, ph['id']):
            if maintain and not intermittent:
                for f in run: req.setdefault(f, 'maintain')
            if at_end or (maintain and not intermittent): req[run[-1]] = 'end'
    return req


def phase_coverage(plan, frames):
    present = list(dict.fromkeys(p.get('phase_id') for p in frames))
    wanted = [p['id'] for p in plan.get('phases', [])]
    missing = [p for p in wanted if p not in present]
    return dict(passed=not wanted or (not missing and present == wanted), missing_phases=missing,
                first_occurrence_order=present, expected_order=wanted)


def coverage(plan, frames, all_contacts=False):
    out = []
    have = {}
    for p in frames:
        for c in p.get('contacts', []) or []: have.setdefault(c.get('id'), set()).add(int(p['frame']))
    for c in plan.get('contacts', []):
        if c.get('lock') != 'fixed' and not all_contacts: continue
        missing_phases = [ph['id'] for ph in plan.get('phases', []) if not _runs(frames, ph['id']) and
                          (c['id'] in ph.get('active_contacts_at_end', []) or any(e.get('contact_id') == c['id'] and e.get('operation') in ('establish','maintain') for e in ph.get('contact_events', [])))]
        req = required(plan, frames, c['id']); got = have.get(c['id'], set())
        intermittent_missing=[]
        for ph in plan.get('phases',[]):
            if c.get('motion')=='intermittent' and any(e.get('contact_id')==c['id'] and e.get('operation') in ('establish','maintain') for e in ph.get('contact_events',[])) \
                    or _transient(ph, c['id']):
                    for run in _runs(frames,ph['id']):
                        if not got.intersection(run):intermittent_missing.append(dict(phase=ph['id'],first=run[0],last=run[-1]))
        if not req and not missing_phases and not intermittent_missing: continue
        ends = sorted(f for f, k in req.items() if k == 'end'); miss_end = [f for f in ends if f not in got]
        maint = sorted(f for f, k in req.items() if k == 'maintain'); n_m = sum(f in got for f in maint)
        thin = bool(maint) and n_m < MAINTAIN_FRACTION * len(maint)
        if miss_end or thin or missing_phases or intermittent_missing:
            out.append(dict(contact=c['id'], body=c.get('body_region') or c.get('body_part'), surface=(c.get('hypotheses') or [{}])[0].get('surface_id'),
                            missing_phases=missing_phases, lock=c.get('lock','adjustable'),
                            intermittent_runs_missing=intermittent_missing,
                            phase_end_frames_missing=miss_end, maintained_frames=len(maint), maintained_present=n_m,
                            required_frames=sorted(req), present_frames=sorted(got)[:12]))
    return out


