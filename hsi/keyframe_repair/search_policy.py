"""Shared search budgets; solver precision and the four-score rubric never change."""
import json
import os
import ast
from functools import lru_cache
from pathlib import Path

MODES = ('efficient', 'high')
DEFAULTS = dict(default_mode='efficient', batch_size=2, max_variants=4)


def settings():
    from hsi import abc_config
    return dict(DEFAULTS, **abc_config.load(abc_config.path() or abc_config.DEFAULT).get('search_policy', {}))


def resolve(value=None, saved=None):
    mode = value or os.environ.get('ABC_SEARCH_MODE') or saved or settings()['default_mode']
    if mode not in MODES:
        raise ValueError(f'Unknown search mode {mode!r}; choose efficient or high')
    return mode


def configure(args, project):
    mode = resolve(getattr(args, 'search_mode', None), project.s.get('search_mode'))
    project.s['search_mode'] = mode
    project.save()
    return mode


KEYFRAME_BUDGET_KEYS = ('default_mode', 'batch_size', 'max_variants')


def record(folder, mode):
    """Never overwrite a different mode's saved search in the same directory."""
    path = Path(folder) / 'search_mode.json'
    value = dict(mode=resolve(mode), policy=settings(), version='bounded_parallel_search_v1')
    # only the keyframe-search budget decides whether a saved local search is still the same search.
    budget = lambda v: (v.get('mode'), v.get('version'), {k: (v.get('policy') or {}).get(k) for k in KEYFRAME_BUDGET_KEYS})
    if path.exists() and budget(json.loads(path.read_text())) != budget(value):
        raise ValueError('Search mode/budget changed; use a new local search directory')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')
    return value


def parameter_key(value, base=None):
    """Deduplicate effective flags, including explicit values equal to defaults."""
    from hsi import abc_config
    if isinstance(value, dict):
        flags = value.get('flags')
        if flags is None:
            a, b, freeze = abc_config.variant_flags(value)
            flags = dict(A=a, B=b, freeze_joints=freeze)
    else:
        freeze, b = value
        flags = dict(A=[], B=b, freeze_joints=freeze)
    stages = {s:dict((base or {}).get(s, {}), **abc_config.normalize(flags.get(s, []))) for s in ('A','B')}
    # stage_bc always replaces inherited freezes with this explicit list.
    stages['B']['--freeze_joints'] = sorted(flags.get('freeze_joints', []))
    if isinstance(value, dict) and value.get('contacts'): stages['contacts'] = value['contacts']   # low-confidence contact sets are distinct groups
    return json.dumps(stages, sort_keys=True)


def effective_defaults(case):
    from .stages import config_command
    from hsi.abc_config import normalize
    result = {}
    for stage in ('A','B'):
        command, _ = config_command(case, f'stage_{stage}_command.json')
        # Read literal parser defaults without importing the GPU optimizer.
        # This makes an explicit default weight equal to an omitted weight.
        defaults = parser_defaults(Path(command[1]).read_text())
        result[stage] = dict(defaults, **normalize(command))
    return result


@lru_cache(maxsize=8)
def parser_defaults(source):
    result = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != 'add_argument':
            continue
        values = {}
        for kw in node.keywords:
            try: values[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, TypeError): pass
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith('--'):
                result[arg.value] = values.get('default', False if values.get('action')=='store_true' else None)
    return result


def order(variants, diagnosis, *, authored=False, base=None):
    """Common diagnosis rules rank presets; no case names or new model calls."""
    u = diagnosis.get('unified', diagnosis)
    penetration = float(u.get('depth_max_cm') or 0) > 0
    contacts = any(not c.get('passed', True) for c in u.get('contacts', []))
    # a limb bone through the scan (gate limb_crossings) puts the crossing presets first; without a crossing they are not run
    # (crossing_only)
    crossing = bool(u.get('limb_crossings'))
    variants = {k: v for k, v in variants.items() if crossing or not (isinstance(v, dict) and v.get('crossing_only'))}
    preference = (['agent'] if authored else [])
    # run.py --reuse-from puts that keyframe's winning preset(s) first, so the first batch tries them; the normal continuation rule still
    # decides whether to stop
    import os
    preference += [x for x in os.environ.get('KEYFRAME_REUSE_PRESETS', '').split(',') if x]
    if crossing:
        preference += ['B_sib500', 'B_crossing50', 'B_crossing_rootshift']
    if penetration:
        preference += ['B_sib500', 'B_sib500_noregion', 'freeze_rootshift_sib']
    elif contacts:
        preference += ['freeze_rootshift_sib', 'B_sib500', 'B_sib500_noregion']
    preference += ['default', 'freeze', *variants]
    # when the case has them, the down-weighted set runs in the first batch next to the best-matching preset, the left-out set in the second
    if 'lowconf_w03' in variants or 'lowconf_off' in variants:
        rest = [n for n in dict.fromkeys(preference) if n in variants and not n.startswith('lowconf_')]
        preference = rest[:1] + ['lowconf_w03'] + rest[1:2] + ['lowconf_off'] + rest[2:]
    # The effective parameters, not the legacy preset name, define a group.
    result = []; seen = set()
    for name in dict.fromkeys(preference):
        if name not in variants:
            continue
        key = parameter_key(variants[name], base)
        if key not in seen:
            result.append(name); seen.add(key)
    return result


def next_batch(remaining, used):
    cfg = settings(); size = max(2, int(cfg['batch_size'])); cap = max(size, int(cfg['max_variants']))
    count = min(size, len(remaining), cap - used)
    # Do not leave a singleton batch when three choices fit the budget.
    if len(remaining) == count + 1 and cap - used >= count + 1:
        count += 1
    return remaining[:count] if count >= 2 else []


def continuation(scored, baseline_id='selected'):
    """Only complete, paired ABC batches can stop or authorize more search."""
    from hsi.pose_scoring import rank_key
    if not scored['complete']:
        raise RuntimeError('Search scoring incomplete; resume scoring locally')
    scores = scored['scores']; candidates = [v for k,v in scores.items() if k != baseline_id]
    if not candidates:
        return False, 'No usable candidate; retain earlier results.'
    best = min(candidates, key=rank_key)
    if best['passed']:
        return False, 'A fully scored candidate passed; do not schedule more batches.'
    if not best['visual_pass']:
        return False, 'Visual posture still fails; further numerical presets are not justified.'
    if rank_key(best) >= rank_key(scores[baseline_id]):
        return False, 'No improvement over the retained pose; do not expand this search.'
    return True, 'Improved with visual quality retained; try another parallel batch.'


def workers(case):
    from hsi.compute_pool import case_config, parallelism
    cfg = case_config(case)
    if cfg and not cfg.get('auto') and sum(int(h.get('slots',1)) for h in cfg['holders']) < 2:   # an automatic pool queues the 2nd group
        raise ValueError('Efficient search requires at least two registered compute slots')
    return max(2, parallelism(case, 'param', 6))
