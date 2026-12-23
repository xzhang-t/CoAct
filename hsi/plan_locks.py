"""Plan contact lock labels.

forbidden labels are provenance only by default. Their geometry is
handled by ordinary scene collision, without separate clearance, gates or score
penalties. Fixed/adjustable positive contacts remain active. New plans use an
empty forbidden_contacts list. The strict forbidden behavior described below
requires the explicit historical replay switch PLAN_FORBIDDEN_CONTACTS=1.

Planner labels (semantic_plan / every nested mode plan, interaction_plan_v2):
  contact['lock'] 'fixed' defines the hypothesis: whether it happens, which body part, which object part
                   'adjustable' only the rough body part / object are fixed; the exact placement may follow the video (hand on the bar)
  plan['forbidden_contacts'] = [{id, body_regions: [registry ids], surface_ids: [plan surface ids], object_part, phases: [phase ids] | "all",
                                 rationale}] e.g. bike h1: gluteal / posterior thighs <-> s_saddle_top over the pedaling phases
  validation (validate_locks): every contact has a lock; forbidden entries reference registry ids / surfaces / phases of the plan; ACROSS modes
  a body part that one mode uses and another mode never uses is the distinguishing contact: it must be 'fixed' in the mode that uses it, and
  for a weight-bearing (support / rest) contact the other mode must also forbid that part (sitting vs standing pedaling: saddle contact fixed
  in h0, forbidden in h1).
Old plans: backfill_plan_locks.py writes <example>/planner/plan_locks.json (one Opus call per plan, all hypotheses); load reads it when the
semantic plan itself has no labels.

Consumers (each keeps its old behaviour with env PLAN_CONTACT_LOCKS=0, or when no labels exist for the hypothesis):
  video_chain/apply_plan_locks.py contact_decisions: fixed = always present with the plan's part + object part (video sets timing + exact
                                    point), forbidden = dropped + recorded as forbidden_episodes over the plan's phases, adjustable unchanged
  annotate_contacts_doc A/B/C contacts docs: contact 'plan_lock' + doc 'plan_forbidden' (object points, body parts, clearance)
  align3d/support_regions.py seated region allowance only for a FIXED or ADJUSTABLE seat contact (annotated contacts / episodes)
  align3d/optimize_frame_pose.py forbidden pairs: strict 1.5 cm clearance term in B (C inherits B's command)
  video_chain/refine_motion_collision.py, motion_score/score.py, keyframe_repair gate, director (regenerate on a gross video violation)
Geometry of a forbidden object part: scan points within LOCAL_RADIUS_M of localizers of its surfaces (video review surface anchors, contact
targets on that surface in this or a sibling hypothesis of the same plan); none found -> the whole scene near the body part ('unlocalized').
Body region: support_regions masks (gluteal, posterior thighs, back) or registry patches, dilated on the SMPL-X template by DILATE_M (the
crotch between the cheeks and the thighs is part of 'sitting on the saddle').
"""
import hsi_paths
import copy, json, os, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'plan_contact_locks_v1'
CLEARANCE_M = .015      # historical strict policy only; disabled by default
LOCAL_RADIUS_M = .25    # scan points of the object part: within this of a localizer (saddle ~ 27 cm long; bike h1: the nose is 21 cm from the sit-bone target)
DILATE_M = .04          # body region dilation on the template
NEAR_M = .15            # object point -> nearest body vertex further than this: not this body part
OUTLIER_M = .30         # localizers further than this from their median are dropped
LOCK_FILE = 'planner/plan_locks.json'
SEAT_PARTS = ('gluteal', 'left_gluteal', 'right_gluteal', 'left_thigh_surface', 'right_thigh_surface')
GENERIC = {'s', 'top', 'face', 'surface', 'tread', 'platform', 'upper', 'lower', 'edge', 'side', 'area', 'region', 'of', 'the'}


def enabled(): return os.environ.get('PLAN_CONTACT_LOCKS', '1') not in ('0', 'off', 'false')


def forbidden_enabled():
    """Forbidden contact pairs are ON again by default: the contact reviewer never
    adds them (video_chain/contact_replan.py, apply_plan_locks.py) and their clearance loss weighs FORBIDDEN_W_MULT x the collision weight.
    PLAN_FORBIDDEN_CONTACTS=0 = ordinary collision (the 11-04 policy)."""
    return enabled() and os.environ.get('PLAN_FORBIDDEN_CONTACTS', '1').lower() in ('1', 'on', 'true')


def forbidden_weight_mult():
    """forbidden-pair loss weight / scene collision weight (refine_motion_collision --w-forbidden, optimize_frame_pose --w_forbidden
    when not given explicitly). env FORBIDDEN_W_MULT, default 10."""
    return float(os.environ.get('FORBIDDEN_W_MULT', '10'))


def _bcr():
    try: from hsi import body_contact_registry as b
    except ImportError: import body_contact_registry as b
    return b


def read(p): return json.loads(Path(p).read_text())


def canon(part): return 'gluteal' if part in ('gluteal', 'left_gluteal', 'right_gluteal') else part


def expand(parts):
    """registry ids a forbidden body part covers (bilateral gluteal = either cheek, a cheek also the bilateral group)."""
    out = set()
    for p in parts:
        out.add(p)
        if canon(p) == 'gluteal': out |= {'gluteal', 'left_gluteal', 'right_gluteal'}
    return out


def tokens(sid): return {t for t in re.split(r'[^a-z0-9]+', str(sid or '').lower()) if t and t not in GENERIC}


def same_surface(a, b):
    """plan surface id vs a video review surface id (s_left_hood ~ left_hood, s_right_pedal_top ~ right_pedal_tread)."""
    if not a or not b: return False
    if a == b: return True
    # the direction words present in both ids must agree
    SIDE = ('upper', 'lower', 'left', 'right', 'front', 'back', 'near', 'far', 'inner', 'outer')
    sa = {t for t in re.split(r'[^a-z0-9]+', str(a).lower()) if t in SIDE}; sb = {t for t in re.split(r'[^a-z0-9]+', str(b).lower()) if t in SIDE}
    if sa and sb and sa != sb: return False
    ta, tb = tokens(a), tokens(b); return bool(ta) and (ta <= tb or tb <= ta)


def part_ok(plan_part, feature):
    """a video / draft feature realizes the plan's body part (bilateral gluteal group, the legacy part of a new registry part, or the same
    side + body segment family for an old free-text plan, e.g. a forefoot sole plan part and a sole feature)."""
    b = _bcr()
    if not plan_part or feature in b.allowed_features(plan_part) or feature == b.legacy_of(plan_part): return True
    (s1, p1), (s2, p2) = b.split(plan_part), b.split(str(feature or ''))
    return s1 == s2 and b._FAMILY.get(p1) is not None and b._FAMILY.get(p1) == b._FAMILY.get(p2)


def contact_part(c):
    """registry id of a plan contact (exact id in registry-native plans; old free text through the compatibility map)."""
    r = _bcr().plan_contact_part(c); return r.get('id')


def contact_surface(c):
    hid = c.get('locked_hypothesis') or c.get('preferred_hypothesis')
    h = next((h for h in c.get('hypotheses', []) if h.get('id') == hid), (c.get('hypotheses') or [{}])[0]); return h.get('surface_id')


def active_phases(plan, cid):
    """phase ids in which contact cid is active (established in / maintained through / active at the end of the phase)."""
    out = []
    for p in plan.get('phases', []):
        if cid in p.get('active_contacts_at_end', []) or any(e.get('contact_id') == cid and e.get('operation') in ('establish', 'maintain') for e in p.get('contact_events', [])): out.append(p['id'])
    return out


# ---------------------------------------------------------------- labels: validation (planner) ------------------------------------
def validate_nested(nested, registry_ids=True, where='', extra_surfaces=(), warnings=None):
    """Readable errors of the lock labels of one interaction_plan_v2 (a mode plan). extra_surfaces: surface ids a forbidden entry may also
    name (backfill of an old plan: a surface only a sibling hypothesis of the same plan lists, e.g. the sofa armrest).
    warnings:
    a missing / bad lock label -> 'adjustable' IN PLACE + warning; a malformed forbidden entry (no unique id, body_regions / surface_ids
    not a non-empty list, phases not "all" / a list, no object_part / rationale) -> dropped IN PLACE + warning; a missing forbidden_contacts
    list -> []. Unknown registry / surface / phase ids in a kept entry stay errors (HARD), as does forbidding a contact the plan makes."""
    E = _bcr().load()['entries']; err = []; cids = {c['id'] for c in nested.get('contacts', [])}
    sids = {s['id'] for s in nested.get('surfaces', [])} | set(extra_surfaces); pids = {p['id'] for p in nested.get('phases', [])}
    lenient = warnings is not None
    for c in nested.get('contacts', []):
        if c.get('lock') not in ('fixed', 'adjustable'):
            if lenient: warnings.append(f'{where}contact {c.get("id")}: lock {c.get("lock")!r} -> "adjustable" (default; "fixed" / "adjustable" expected)'); c['lock'] = 'adjustable'
            else: err.append(f'{where}contact {c.get("id")}: "lock" must be "fixed" or "adjustable" (got {c.get("lock")!r})')
    if not forbidden_enabled():
        nested.setdefault('forbidden_contacts', [])
        return err
    fc = nested.get('forbidden_contacts')
    if not isinstance(fc, list):
        if lenient: warnings.append(f'{where}"forbidden_contacts" list missing (was {fc!r}) -> [] (nothing forbidden)'); nested['forbidden_contacts'] = []; return err
        err.append(f'{where}"forbidden_contacts" list is missing (use [] when nothing is forbidden)'); return err
    seen = set(); keep = []
    for f in fc:
        if not isinstance(f, dict):
            if lenient: warnings.append(f'{where}forbidden entry {f!r} is not an object -> dropped'); continue
            err.append(f'{where}forbidden entry {f!r} is not an object'); continue
        fid = f.get('id'); tag = f'{where}forbidden {fid}'; bad = []   # malformed shape -> `bad` (dropped when lenient); unknown ids -> err (HARD)
        if not fid or fid in seen or fid in cids: bad.append(f'{tag}: needs a unique id (not a contact id)')
        seen.add(fid); br = f.get('body_regions')
        if not isinstance(br, list) or not br: bad.append(f'{tag}: body_regions must be a non-empty list of registry ids')
        elif any(b not in E for b in br): err.append(f'{tag}: body_regions {[b for b in br if b not in E]} are not BODY CONTACT REGISTRY ids')
        su = f.get('surface_ids')
        if not isinstance(su, list) or not su: bad.append(f'{tag}: surface_ids must be a non-empty list of this plan\'s surface ids')
        elif any(s not in sids for s in su): err.append(f'{tag}: surface_ids must be a non-empty list of this plan\'s surface ids (unknown: {[s for s in su if s not in sids]})')
        ph = f.get('phases')
        if not (ph == 'all' or (isinstance(ph, list) and ph)): bad.append(f'{tag}: phases must be "all" or a non-empty list of this plan\'s phase ids')
        elif ph != 'all' and not set(ph) <= pids: err.append(f'{tag}: phases {sorted(set(ph) - pids)} are not this plan\'s phase ids')
        if not f.get('rationale') or not f.get('object_part'): bad.append(f'{tag}: object_part and rationale are required')
        if bad and lenient: warnings.append(f'{tag}: malformed forbidden entry dropped: ' + '; '.join(bad)); continue
        err += bad; keep.append(f)
        if isinstance(br, list) and isinstance(su, list):   # a plan cannot forbid what it plans
            for c in nested.get('contacts', []):
                part = c.get('body_region') if registry_ids else contact_part(c)
                if part in expand(br) and any(h.get('surface_id') in su for h in c.get('hypotheses', [])):
                    act = set(active_phases(nested, c['id'])); fph = pids if ph == 'all' else set(ph or [])
                    if act & fph: err.append(f'{tag}: forbids {part} on {su} but contact {c["id"]} plans it in phases {sorted(act & fph)}')
    if lenient and len(keep) != len(fc): nested['forbidden_contacts'] = keep
    return err


def _mode_parts(nested, registry_ids):
    out = {}
    for c in nested.get('contacts', []):
        if c.get('target_kind', 'scene') != 'scene': continue
        p = canon(c.get('body_region') if registry_ids else contact_part(c))
        if p: out.setdefault(p, []).append(c)
    return out


def validate_locks(plan, registry_ids=True, shared_surfaces=False, warnings=None):
    """Errors for an interaction_plan_v3 (all modes): per-mode labels + the distinguishing-contact rule across modes.
    shared_surfaces (backfill): forbidden entries may name any surface id of any mode of the plan (same scene, one id namespace).
    warnings: see validate_nested; the cross-mode distinguishing-contact rule is then a SOFT finding (appended
    to warnings, not an error) - a plausibility rule; the downstream results decide."""
    modes = plan.get('interaction_modes', []); err = []
    allsurf = {s['id'] for m in modes for s in m['plan'].get('surfaces', [])} if shared_surfaces else ()
    for m in modes: err += validate_nested(m['plan'], registry_ids, f'mode {m.get("id")} ', allsurf, warnings)
    if err: return err
    cross = err if warnings is None else warnings
    parts = {m['id']: _mode_parts(m['plan'], registry_ids) for m in modes}
    forb = {m['id']: {canon(b) for f in m['plan'].get('forbidden_contacts', []) for b in expand(f.get('body_regions', []))} for m in modes} if forbidden_enabled() else {}
    for x in modes:
        for y in modes:
            if x is y: continue
            for p in sorted(set(parts[x['id']]) - set(parts[y['id']])):
                for c in parts[x['id']][p]:
                    if c.get('lock') != 'fixed':
                        cross.append(f'mode {x["id"]} contact {c["id"]} ({p}) distinguishes it from mode {y["id"]} (which never uses {p}): its lock must be "fixed"')
                    if forbidden_enabled() and c.get('function') in ('support', 'rest') and p not in forb[y['id']]:
                        cross.append(f'mode {y["id"]} never uses {p} but mode {x["id"]} rests weight on it ({c["id"]}): add a forbidden_contacts entry for {p} on that object part in mode {y["id"]}')
    return err


# ---------------------------------------------------------------- labels: loading -------------------------------------------------
def _normalize(nested, labels=None, source=''):
    """{contacts: {cid: lock info}, forbidden: [...], fixed_seat, ...} from a semantic plan + optional external labels (backfill)."""
    labels = labels or {}; lab_c = labels.get('contacts', {}); out = dict(version=VERSION, source=source, mode_id=(nested.get('interaction_mode') or {}).get('id'),
                                                                        contacts={}, forbidden=[], phases=[p['id'] for p in nested.get('phases', [])])
    for c in nested.get('contacts', []):
        lock = (lab_c.get(c['id']) or {}).get('lock', c.get('lock'))
        if lock not in ('fixed', 'adjustable'): continue
        r = _bcr().plan_contact_part(c)
        out['contacts'][c['id']] = dict(lock=lock, body_part=r.get('id'), body_part_status=r.get('status'), surface_id=contact_surface(c),
                                        function=c.get('function'), motion=c.get('motion'), active_phases=active_phases(nested, c['id']),
                                        rationale=(lab_c.get(c['id']) or {}).get('rationale', c.get('lock_rationale')))
    out['forbidden_policy'] = 'strict' if forbidden_enabled() else 'ordinary_collision'
    out['forbidden_declared'] = copy.deepcopy(labels.get('forbidden_contacts', nested.get('forbidden_contacts', [])) or [])
    for f in out['forbidden_declared'] if forbidden_enabled() else []:
        f = copy.deepcopy(f); f['body_parts'] = sorted(expand(f.get('body_regions', []))); f['phases'] = out['phases'] if f.get('phases') == 'all' else list(f.get('phases') or [])
        f['keywords'] = sorted(set().union(*[tokens(s) for s in f.get('surface_ids', [])]) if f.get('surface_ids') else set()); out['forbidden'].append(f)
    out['seat_contacts'] = sorted(cid for cid, x in out['contacts'].items() if x['lock'] == 'fixed' and x['body_part'] in SEAT_PARTS)
    out['fixed_seat'] = bool(out['seat_contacts']); return out


def lock_file(hypothesis_dir):
    """<example>/planner/plan_locks.json of a hypothesis (<example>/hypotheses/<hid>)."""
    return Path(hypothesis_dir).resolve().parents[1] / LOCK_FILE


def load(hypothesis_dir=None, plan=None):
    """Normalized labels of one hypothesis or None (switched off / no labels -> callers keep the old behaviour).
    Source: the semantic plan's own 'lock' fields (fresh planner), else the backfill file <example>/planner/plan_locks.json."""
    if not enabled(): return None
    hd = Path(hypothesis_dir) if hypothesis_dir else None
    if plan is None and hd is not None and (hd / 'case.json').exists(): plan = read(hd / 'case.json').get('semantic_plan')
    if not plan: return None
    if any('lock' in c for c in plan.get('contacts', [])):
        # a fresh plan without forbidden_contacts (planned while forbidden was off) takes them from the backfill file
        if not plan.get('forbidden_contacts') and hd is not None and lock_file(hd).exists():
            lab = read(lock_file(hd)).get('hypotheses', {}).get(hd.name) or {}
            if lab.get('forbidden_contacts'): return _normalize(dict(plan, forbidden_contacts=lab['forbidden_contacts']), None, f'semantic_plan+forbidden:{lock_file(hd)}')
        return _normalize(plan, None, 'semantic_plan')
    if hd is None: return None
    f = lock_file(hd)
    if not f.exists(): return None
    lab = read(f).get('hypotheses', {}).get(hd.name)
    if not lab: return None
    mid = (plan.get('interaction_mode') or {}).get('id')
    if lab.get('mode_id') and mid and lab['mode_id'] != mid: raise ValueError(f'{f}: {hd.name} labels are for mode {lab["mode_id"]}, case.json has {mid}')
    return _normalize(plan, lab, f'backfill:{f}')




def chain_locks(chain):
    """Labels of a video chain (audit_config.json hypothesis_dir)."""
    cfg = read(Path(chain) / 'audit_config.json'); return load(cfg.get('hypothesis_dir'))


# ---------------------------------------------------------------- timelines ----------------------------------------------------
def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + 1: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out


def video_intervals(phases, phase_alignment, n=None):
    """plan phase ids -> merged video frame intervals (0-based) through the review's phase_alignment."""
    al = [p for p in phase_alignment if p.get('video_interval')]
    if al and all(int(p['video_interval'][0]) == int(p['video_interval'][1]) for p in al):
        # the keyframe-first review aligns each phase to ONE representative frame ("Representative match, not full phase bounds"); as
        # intervals that made a phase-scoped forbidden pair / fixed episode exist on isolated frames only. Each representative frame now
        # owns the frames up to the midpoints to its neighbours (first from 0, last to n-1).
        pts = sorted({int(p['video_interval'][0]) for p in al}); own = {}
        for k, f in enumerate(pts):
            a = 0 if k == 0 else (pts[k - 1] + f) // 2 + 1; b = (f + pts[k + 1]) // 2 if k + 1 < len(pts) else (n - 1 if n is not None else f)
            own[f] = [a, b]
        return merge([list(own[int(p['video_interval'][0])]) for p in al if p.get('old_phase') in phases])
    iv = [list(map(int, p['video_interval'])) for p in al if p.get('old_phase') in phases]
    if n is not None:
        iv = [[max(0, a), min(n - 1, b)] for a, b in iv]
        last = max(al, key=lambda p: p['video_interval'][1], default=None)   # the video goes on with the last aligned (repeated) phase
        if last and last.get('old_phase') in phases and iv: iv.append([int(last['video_interval'][0]), n - 1])
    return merge(iv)


def draft_intervals(phases, draft_dir):
    """plan phase ids -> 0-based frame intervals of a draft (frame_specs.json phase_id; frame f is index f-1)."""
    fs = read(Path(draft_dir) / 'frame_specs.json'); return merge([[int(s['frame']) - 1, int(s['frame']) - 1] for s in fs if s.get('phase_id') in phases])


def in_iv(f, iv): return any(a <= f <= b for a, b in iv)


def match_forbidden(f, feature, surface_id):
    return feature in f['body_parts'] and (any(same_surface(s, surface_id) for s in f.get('surface_ids', [])) or bool(f['keywords'] and set(f['keywords']) & tokens(surface_id)))


# ---------------------------------------------------------------- geometry ---------------------------------------------------------
def localizers(f, decisions=None, chain=None, hypothesis_dir=None):
    """World points on the forbidden object part: review surface anchors + contact targets on its surfaces (this chain, this and sibling
    hypotheses' draft contacts of the same plan)."""
    pts, src = [], []
    def take(p, s):
        if p is not None: pts.append(list(map(float, p))); src.append(s)
    if chain is not None and (Path(chain) / 'video_audit/scene_geometry.json').exists():
        for sid, s in read(Path(chain) / 'video_audit/scene_geometry.json').items():
            if any(same_surface(x, sid) for x in f.get('surface_ids', [])):
                for a in s.get('measured_anchors', []): take(a.get('world'), f'review anchor {sid}')
    for fr in (decisions or {}).get('frames', []):
        for c in fr['contacts']:
            if any(same_surface(x, c.get('surface_id')) for x in f.get('surface_ids', [])): take(c.get('target_world') or c.get('forbidden_target_world'), f'video target {c.get("id")}@{fr.get("video_frame", fr.get("frame"))}')
    if hypothesis_dir is not None:
        hd = Path(hypothesis_dir).resolve(); key = hd.parents[2].name; E = hd.parents[3]
        for fc in sorted((E / 'contacts' / key).glob('hypothesis_*/full_contacts.json')):
            for r in read(fc).get('records', []):
                if any(same_surface(x, r.get('surface_id')) for x in f.get('surface_ids', [])): take(r.get('target_position_world'), f'draft target {fc.parent.name}/{r["id"]}')
    P = np.asarray(pts, float).reshape(-1, 3); S = np.asarray(src, object)
    if len(P) >= 3:   # one object part: drop localizers far from the (per-target weighted) median
        keep = np.linalg.norm(P - np.median(P, 0), axis=1) <= OUTLIER_M; P, S = P[keep], S[keep]
    if len(P): P, k = np.unique(P.round(3), axis=0, return_index=True); S = S[k]
    return P, sorted(set(s.split(' ')[0] + ' ' + s.split(' ')[1] for s in S))


def object_points(scene_vertices, loc, radius=LOCAL_RADIUS_M, cap=None, seed=0):
    """Scan vertices within radius of any localizer (indices into scene_vertices); cap: random subsample."""
    from scipy.spatial import cKDTree
    V = np.asarray(scene_vertices, float)
    if not len(loc): return np.zeros(0, int)
    idx = np.unique(np.concatenate([np.asarray(i, int) for i in cKDTree(V).query_ball_point(loc, radius)] + [np.zeros(0, int)]))
    if cap and len(idx) > cap: idx = np.sort(np.random.default_rng(seed).choice(idx, cap, replace=False))
    return idx


def template():
    d = np.load(Path(hsi_paths.smplx('neutral')), allow_pickle=True); return np.asarray(d['v_template'], float), np.asarray(d['f'], int)


def body_mask(parts, n=10475, dilate=DILATE_M):
    """SMPL-X vertex mask of forbidden body parts: support region masks for gluteal / posterior thighs / back, registry patches otherwise,
    dilated by `dilate` on the template."""
    import sys; sys.path.insert(0, str(ROOT / 'align3d'))
    import support_regions
    R = support_regions.load(None, n); m = np.zeros(n, bool)
    REG = {'gluteal': 'gluteal', 'left_gluteal': 'gluteal', 'right_gluteal': 'gluteal', 'left_thigh_surface': 'left_posterior_thigh',
           'right_thigh_surface': 'right_posterior_thigh', 'back': 'back', 'lower_back': 'back'}
    for p in parts:
        if p in REG: m |= R[REG[p]].astype(bool)
        else:
            e = _bcr().entry(p)
            if e: m[np.asarray(e['patch']['vertices'], int)] = True
    if dilate and m.any():
        from scipy.spatial import cKDTree
        vt, _ = template(); d, _ = cKDTree(vt[m]).query(vt); m = d <= dilate
    return m


def vertex_normals(V, F):
    V = np.asarray(V, float); n = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3): np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def clearance(V, F, P, vmask, near=NEAR_M):
    """Signed clearance (m; < 0 inside the body) of object points P whose nearest body vertex is in vmask (and within `near`): min, and
    the number of points inside / within CLEARANCE_M. Nearest over ALL body vertices (inside test = nearest-vertex normal, as the scorer)."""
    from scipy.spatial import cKDTree
    if not len(P): return dict(min_m=None, inside=0, within=0)
    d, nn = cKDTree(V).query(P); N = vertex_normals(V, F); s = ((P - V[nn]) * N[nn]).sum(1); ok = vmask[nn] & (d < near)
    if not ok.any(): return dict(min_m=None, inside=0, within=0)
    return dict(min_m=float(s[ok].min()), inside=int((s[ok] < 0).sum()), within=int((s[ok] < CLEARANCE_M).sum()))


# ---------------------------------------------------------------- A/B/C contacts docs ----------------------------------------------
def annotate_contacts_doc(doc, L, frame, intervals, scene_vertices=None, episodes=None, loc=None, cap=600):
    """A/B/C rich contacts doc of one keyframe: every contact gets 'plan_lock' (fixed / adjustable / none = video-added or unplanned),
    doc 'plan_locks' (summary) and 'plan_forbidden' (entries active at `frame`: body parts, object points world, clearance).
    intervals: {forbidden id: [[a, b], ...]} in the doc's frame numbering; episodes: video contact_episodes (episode_id -> plan_lock);
    loc: {forbidden id: localizer points}. Unchanged doc when L is None."""
    if L is None: return doc
    doc = copy.deepcopy(doc); ep = {e['id']: e for e in episodes or []}
    for c in doc.get('contacts', []):
        lk = (L['contacts'].get(c.get('id')) or {}).get('lock')
        if lk is None and c.get('episode_id') in ep: lk = ep[c['episode_id']].get('plan_lock')
        if lk in (None, 'none') and any(x['lock'] == 'fixed' and x['body_part'] and part_ok(x['body_part'], c.get('body_part', c.get('feature'))) and same_surface(x['surface_id'], c.get('surface_id'))
                                        for x in L['contacts'].values()): lk = 'fixed'   # video-added contact = that fixed plan contact (video timing)
        c['plan_lock'] = lk or 'none'
    act = []
    for f in L['forbidden'] if forbidden_enabled() else []:
        if not in_iv(frame, intervals.get(f['id'], [])): continue
        x = dict(id=f['id'], body_parts=f['body_parts'], surface_ids=f.get('surface_ids'), object_part=f.get('object_part'), clearance_m=CLEARANCE_M, rationale=f.get('rationale'))
        P = (loc or {}).get(f['id'], np.zeros((0, 3)))
        if scene_vertices is not None and len(P):
            idx = object_points(scene_vertices, P, cap=cap); x.update(object_points_world=np.asarray(scene_vertices)[idx].round(5).tolist(), localized=True)
        else: x.update(object_points_world=None, localized=False, note='no localizer: the whole collision scene near the body part is the object part')
        act.append(x)
    doc['plan_locks'] = dict(version=VERSION, source=L['source'], mode_id=L['mode_id'], fixed_seat=L['fixed_seat'], seat_contacts=L['seat_contacts'], frame=frame)
    doc['plan_forbidden'] = act; return doc


def seat_allowance(L):
    """Seated region allowance permitted? (no labels / switched off: True = old behaviour; labels: only with a FIXED seat contact)."""
    return True if L is None else bool(L['fixed_seat'])
