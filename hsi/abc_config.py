"""Single A/B/C configuration (abc_config.json) -- loader, variant flags inside the bounded search space, and the draft-vs-video check.
.
Standard library only (imported by stageab_settings.py in every A/B/C adapter and by keyframe_repair).
  python hsi/abc_config.py show
  python hsi/abc_config.py compare <run or kf dir 1> <run or kf dir 2> # exit 1 on a non-input difference
  python hsi/abc_config.py check-policy [keyframe_repair/policy.json]
A run dir = an A/B/C output dir (stageab_settings.json + kf_XXXX / vf_XXXX), a kf dir = one keyframe (stage_A/B_command.json).
"""
import hashlib, json, os, sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().with_name('abc_config.json')
APPEND = {'--joint_reg_weight', '--self_collision', '--native_joint_target', '--joint_target', '--joint_link'}


def path(p=None):
    """Explicit path, else env ABC_CONFIG, 0 = None (= switch off)."""
    if p: return Path(p)
    env = os.environ.get('ABC_CONFIG', '1')   # default ON; env =0 restores the old behaviour.
    if env in ('', '0'): return None
    return DEFAULT if env == '1' else Path(env)


def load(p=None): return json.loads(Path(p or DEFAULT).read_text())


DOC_KEYS = {'why', 'provenance', 'sources', 'source_notes', 'note', 'notes', 'loss_vs_metric', 'repair_rule', 'rationale', 'scope', 'normalization', 'version'}
def semantic(value):
    """the config without its documentation
    fields (DOC_KEYS and any key ending in '_why'), so a reworded explanation leaves every fingerprint unchanged."""
    if isinstance(value, dict): return {k: semantic(v) for k, v in sorted(value.items()) if k not in DOC_KEYS and not k.endswith('_why')}
    if isinstance(value, list): return [semantic(v) for v in value]
    return value
def semantic_sha256(p=None):
    """sha256 of the semantic content of a JSON config (abc_config.json, keyframe_repair/policy.json)."""
    return hashlib.sha256(json.dumps(semantic(json.loads(Path(p or DEFAULT).read_text())), sort_keys=True).encode()).hexdigest()
def sha256(p=None): return hashlib.sha256(Path(p or DEFAULT).read_bytes()).hexdigest()


def cross_body_pairs():
    try:from self_collision_policy import PAIRS
    except ImportError:
        sys.path.insert(0,str(DEFAULT.parents[1]/'align3d'))
        from self_collision_policy import PAIRS
    return list(PAIRS)


def default_flags(cfg):
    a,b=list(cfg['defaults']['A']),list(cfg['defaults']['B'])
    c=cfg.get('self_collision')
    if c:
        if c['policy']!='cross_body_v1':raise ValueError('Unsupported configured self-collision policy')
        b+=['--self_collision_policy',c['policy'],'--w_self',str(c['weight']),
            '--self_tolerance',str(c['tolerance_m']),'--self_depth_scale',str(c['depth_scale_m']),
            '--self_peak_scale',str(c['peak_scale']),'--self_refresh_every',str(c['refresh_every'])]
    return a,b


# ---------------------------------------------------------------- variants inside the search space
def clamp_variant(v, cfg, body_joints=None):
    """Validate / clamp one variant {A: {rigid_max_shift_m, rigid_max_angle_deg}, B: {scene_in_body, w_scene_in_body, w_pen,
    support_root_shift_m, freeze_joints}} against cfg.search_space. Returns (clamped variant, notes). Unknown keys are dropped (noted)."""
    sp = cfg['search_space']; out = {'A': {}, 'B': {}}; notes = []
    for st in ('A', 'B'):
        for k, x in (v.get(st) or {}).items():
            if k == 'freeze_joints' and st == 'B':
                if x == 'modified' or x is None: out['B'][k] = x; continue
                xs = [j for j in x if body_joints is None or j in body_joints]
                if len(xs) != len(x): notes.append(f'B.freeze_joints: dropped non-body joints {sorted(set(x) - set(xs))}')
                out['B'][k] = xs; continue
            if k not in sp[st] or not isinstance(sp[st][k], list): notes.append(f'{st}.{k}: not in the search space, dropped'); continue
            lo, hi = sp[st][k]
            if isinstance(lo, bool): out[st][k] = bool(x); continue
            y = min(max(float(x), lo), hi)
            if y != float(x): notes.append(f'{st}.{k}: {x} clamped to {y} (bounds [{lo}, {hi}])')
            out[st][k] = y
    # a variant that raises the scan-in-body push also raises the cross-body self-collision weight to SIB_W_SELF (the search-space maximum
    # by default) unless it sets w_self itself. SIB_W_SELF=0 = off.
    sib_w = float(os.environ.get('SIB_W_SELF', (sp['B'].get('w_self') or [0, .05])[1]))
    if sib_w > 0 and out['B'].get('scene_in_body') and float(out['B'].get('w_scene_in_body', 500)) > 0 and 'w_self' not in out['B']:
        out['B']['w_self'] = sib_w; notes.append(f'B.w_self {sib_w} added with scene_in_body (push out of the scene must not push into the other limbs)')
    return out, notes


def variant_flags(v, modified_joints=()):
    """optimize_frame_pose flags of a (clamped) variant: (A flags appended after the defaults, B flags, freeze_joints list)."""
    a, b = v.get('A', {}), v.get('B', {}); fa, fb = [], []
    if 'rigid_max_shift_m' in a: fa += ['--rigid_max_shift', str(float(a['rigid_max_shift_m']))]
    if 'rigid_max_angle_deg' in a: fa += ['--rigid_max_angle', str(float(a['rigid_max_angle_deg']))]
    if 'support_region_allowance_m' in a: fa += ['--support_region_allowance', str(float(a['support_region_allowance_m']))]
    if 'support_region_allowance_m' in b: fb += ['--support_region_allowance', str(float(b['support_region_allowance_m']))]
    if 'w_pen' in b: fb += ['--w_pen', str(float(b['w_pen']))]
    if 'w_self' in b: fb += ['--w_self', str(float(b['w_self']))]
    if float(b.get('support_root_shift_m', 0)) > 0: fb += ['--support_root_shift', str(float(b['support_root_shift_m'])), '--support_far_m', '0']
    if b.get('scene_in_body') and float(b.get('w_scene_in_body', 500)) > 0: fb += ['--scene_in_body', '--w_scene_in_body', str(float(b.get('w_scene_in_body', 500)))]
    if 'w_crossing' in b: fb += ['--limb_crossing', '--w_crossing', str(float(b['w_crossing']))]   # limb pass-through hinge
    if 'crossing_margin_m' in b: fb += ['--crossing_margin', str(float(b['crossing_margin_m']))]
    fz = b.get('freeze_joints') or []
    if fz == 'modified': fz = list(modified_joints)
    return fa, fb, list(fz)


def safe_variants(cfg, repair=False):
    """config.safe_variants (repair_only ones only inside a re-authoring attempt)."""
    return {k: v for k, v in cfg['safe_variants'].items() if isinstance(v, dict) and (not v.get('search_only') if repair else not v.get('repair_only'))}


# ---------------------------------------------------------------- effective flags + draft/video comparison
def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return x


def normalize(tokens):
    """Command / extra tokens -> {flag: value} (last wins; repeated APPEND flags -> sorted list; bare flags -> True)."""
    out, i, t = {}, 0, list(map(str, tokens))
    while i < len(t):
        f = t[i]
        if not f.startswith('--'): i += 1; continue
        vals = []; i += 1
        while i < len(t) and not t[i].startswith('--'): vals.append(_num(t[i])); i += 1
        val = True if not vals else vals[0] if len(vals) == 1 else vals
        if f in APPEND: out.setdefault(f, []).append(val)
        else: out[f] = val
    for f in APPEND & set(out): out[f] = sorted(out[f], key=str)
    return out














