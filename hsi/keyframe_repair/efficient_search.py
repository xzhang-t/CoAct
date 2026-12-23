"""Two-or-more parallel parameter groups, followed by the unchanged common score."""
import hashlib
import json
from pathlib import Path

import numpy as np
from .common import read, dump
from . import search_policy as policy


def batches(variants, diagnosis, out, execute, assess, *, authored=False, base=None):
    """A full batch is the stopping boundary, including BOTH fits/contact sets."""
    out = Path(out); policy.record(out, 'efficient')
    remaining = policy.order(variants, diagnosis, authored=authored, base=base)
    if len(remaining) < 2:
        raise ValueError('Efficient search needs at least two distinct parameter groups')
    used = []; records = []; result = None; reason = 'Search budget exhausted.'
    while names := policy.next_batch(remaining, len(used)):
        selected = {name:variants[name] for name in names}
        result = execute(selected)
        scored = assess(result, out/f'batch_{len(records)+1:02d}')
        expand, reason = policy.continuation(scored)
        used.extend(names); remaining = [n for n in remaining if n not in names]
        records.append(dict(parameters=names, scores=scored, expand=expand, reason=reason))
        if expand and not policy.next_batch(remaining, len(used)):
            reason = 'No further batch of at least two fits the remaining search budget.'
        dump(out/'search_trace.json', dict(mode='efficient', attempted=used,
             untried=remaining, batches=records, reason=reason))
        if not expand:
            break
    return result


# contacts whose confidence.agent (the video re-plan agent's own high / medium / low) is in LOW_CONF_LEVELS get their rich-contact weights
# (position, normal, direction) scaled by w, or are left out (w 0), on top of the default preset. Contacts without an agent confidence
# (draft, review-route video) are never affected, so these variants only exist when such contacts are present. The variant is scored with
# its own contact set (a left-out contact is not a contact failure there).
LOW_CONF_LEVELS = ('medium', 'low')
LOW_CONF_VARIANTS = {'lowconf_w03': .3, 'lowconf_off': 0.}


def low_confidence_contacts(case, out, w):
    """Derived contact doc for weight w, or None when no low-confidence contact (or nothing would be left)."""
    from rich_contact_loss import TYPE_WEIGHTS
    doc = read(case.contacts_path); low = [c['id'] for c in doc['contacts'] if (c.get('confidence') or {}).get('agent') in LOW_CONF_LEVELS]
    if not low: return None, []
    if w <= 0:
        doc['contacts'] = [c for c in doc['contacts'] if c['id'] not in low]
        if not doc['contacts']: return None, low
    else:
        for c in doc['contacts']:
            if c['id'] not in low: continue
            ws = c.setdefault('optimization', {}).setdefault('weights', {}); base = TYPE_WEIGHTS[c['contact_type']]
            for k in ('position', 'normal', 'direction'): ws[k] = float(ws.get(k, base[k])) * w
    doc['low_confidence_policy'] = dict(levels=list(LOW_CONF_LEVELS), weight=w, contacts=low, source=str(case.contacts_path))
    path = Path(out) / f'contacts_lowconf_w{w:g}.json'; dump(path, doc); return path, low


def parameters(case, out, diag, d0):
    """Efficient parameter repair, using the same presets and A/B/C tools as high."""
    from hsi import abc_config, pose_scoring
    from hsi.compute_pool import pipeline
    from . import stages, param_search
    from .scoring import evaluate
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    conf = abc_config.load(abc_config.path() or abc_config.DEFAULT)
    contacts = read(case.contacts_path)['contacts']
    if d0 is None:
        d0, _ = diag(dict(np.load(case.selected, allow_pickle=True)), contacts, 'selected', out)
    baseline = evaluate(case, [dict(id='selected', path=str(case.selected), metrics=d0)], diag.model, out/'baseline_score')
    info = dict(mode='efficient', frame=case.frame, pose_scores=baseline)
    if not baseline['complete']:
        return dict(info, status='needs_score_retry', error=baseline['error'])
    original = baseline['scores']['selected']
    if original['passed']:
        return dict(info, status='pass_no_search')
    if original['physical_pass'] and not original['visual_pass']:
        result = dict(info, status='needs_redraft', reason='Only visual posture failed; skip numerical parameter enumeration.')
        dump(out/'summary.json', result); return result
    variants = {}
    for name, row in abc_config.safe_variants(conf, repair=False).items():
        value, notes = abc_config.clamp_variant(row, conf)
        fa, fb, fz = abc_config.variant_flags(value)
        variants[name] = dict(source='safe', **value, clamp_notes=notes, rationale=row.get('why'), crossing_only=bool(row.get('crossing_only')),
                              flags=dict(A=fa, B=fb, freeze_joints=fz))
    if 'default' in variants:
        for name, w in LOW_CONF_VARIANTS.items():
            path, low = low_confidence_contacts(case, out, w)
            if path is None: continue
            variants[name] = dict(variants['default'], source='low_confidence', contacts=str(path), clamp_notes=[],
                                  rationale=f'default preset; contacts with agent confidence {"/".join(LOW_CONF_LEVELS)} ({", ".join(low)}) at weight x{w:g}' + (' (left out)' if w <= 0 else ''))
    dump(out/'variants.json', variants)
    cpath = lambda v: Path(v.get('contacts') or case.contacts_path)
    cmd = read(case.kf/'stage_A_command.json'); inp = Path(cmd[cmd.index('--input_npz')+1])
    all_rows = {}; all_dropped = {}
    def run_a(item):
        _, key = item; flags, source, cts = key
        directory = out/('A_'+hashlib.sha256(repr(key[:2] if cts == str(case.contacts_path) else key).encode()).hexdigest()[:16])   # original contacts: the pre-directory name
        signature = dict(input=param_search.input_signature(case, source, cts), flags=list(flags))
        receipt = directory/'inputs.json'; pose = directory/'stage_A.npz'
        if receipt.exists() and read(receipt) != signature:
            raise ValueError('A inputs changed; use a new local search directory')
        if not (pose.exists() and pose.with_suffix('.metrics.json').exists() and receipt.exists()):
            dump(receipt, signature)
            pose = stages.stage_a(case, directory, Path(source), Path(cts), list(flags))
        return key, pose
    def run_bc(name, a):
        flags = variants[name]['flags']; directory = out/name
        signature = dict(input=param_search.input_signature(case, a, cpath(variants[name])), flags=flags)
        receipt = directory/'inputs.json'
        if receipt.exists() and read(receipt) != signature:
            raise ValueError('B/C inputs changed; use a new local search directory')
        dump(receipt, signature)
        return name, stages.stage_bc(case, directory, a, cpath(variants[name]),
            flags['freeze_joints'], flags['B'], resume=True)
    def execute(selected):
        akey = lambda n: (tuple(variants[n]['flags']['A']), str(inp), str(cpath(variants[n])))
        keys = list(dict.fromkeys(akey(n) for n in selected))
        _, outputs = pipeline(keys, list(selected), akey, run_a, run_bc, policy.workers(case))
        for cp in dict.fromkeys(str(cpath(variants[n])) for n in outputs):   # each contact set diagnosed with its own contacts
            group = {n: o for n, o in outputs.items() if str(cpath(variants[n])) == cp}
            rows, _, dropped = param_search.diagnose_outputs(diag, case, read(cp)['contacts'], None, variants,
                group, {}, {}, inp, out, diagnostic_stages=False)
            for row in rows:
                if cp != str(case.contacts_path): row['contacts'] = cp   # only a low-confidence set is recorded (run.py labels it)
            all_rows.update({row['id']:row for row in rows}); all_dropped.update(dropped)
        return list(all_rows.values())
    def assess(rows, directory):
        valid = [c for c in rows if not c['garbage']]
        scored = evaluate(case, [dict(id=c['id'], path=c['path'], contacts=c.get('contacts'), metrics=c['unified']) for c in valid]
                          + [dict(id='selected', path=str(case.selected), metrics=d0)], diag.model, directory)
        for c in valid:
            c['pose_score'] = scored['scores'][c['id']]
            c['rank'] = list(pose_scoring.rank_key(c['pose_score']))
        info['pose_scores'] = scored
        return scored
    batches(variants, d0, out, execute, assess, base=policy.effective_defaults(case))
    valid = [c for c in all_rows.values() if not c['garbage'] and c.get('pose_score', {}).get('complete')]
    best = min(valid, key=lambda c:pose_scoring.rank_key(c['pose_score'])) if valid else None
    better = best is not None and pose_scoring.rank_key(best['pose_score']) < pose_scoring.rank_key(original)
    status = ('repaired' if best['pose_score']['passed'] else 'improved') if better else 'kept_original'
    result = dict(info, status=status, best=best, chosen=best, dropped=all_dropped)
    if better:
        import shutil
        shutil.copy2(best['path'], out/'best.npz')
    dump(out/'candidates.json', list(all_rows.values())); dump(out/'summary.json', result)
    return result


def repair(case, prepared, contacts, variants, out, diag, d0, attempt):
    """Same parameter batch for every fit and contact set; no pre-ABC pruning."""
    from .fit_candidates import search_fits
    from .run import collect
    from .scoring import evaluate
    out = Path(out); rows = {}; dropped = []; history = []; errors = {}
    references = {c['id']:np.asarray(np.load(c['path'], allow_pickle=True)['body_pose']).reshape(21,3)
                  for c in prepared['candidates']}
    def execute(selected):
        done, failed = search_fits(case, prepared, contacts, selected, out, policy.workers(case))
        history.extend(done); errors.update(failed)
        if failed:
            raise RuntimeError('Candidate ABC execution incomplete: '+json.dumps(failed))
        finals = [(c,v,{'C':o['C']} if 'C' in o else {'B':o['B']},cp) for c,v,o,cp in done]
        candidates, excluded = collect(diag, case, attempt, finals, None, references, out)
        rows.update({c['id']:c for c in candidates}); dropped.extend(excluded)
        return list(rows.values())
    def assess(candidates, directory):
        valid = [c for c in candidates if not c['garbage']]
        result = evaluate(case, [dict(id=c['id'], path=c['path'], contacts=c['contacts'], metrics=c['metrics']) for c in valid]
                          + [dict(id='selected', path=str(case.selected), metrics=d0)], diag.model, directory)
        for c in valid:
            c['pose_score'] = result['scores'][c['id']]
        return result
    batches(variants, d0, out/'efficient_search', execute, assess, authored=True, base=policy.effective_defaults(case))
    dump(out/'fit_candidates/abc_search.json',dict(mode='efficient',errors=errors,candidates=[
        dict(contact_set=c,variant=v,outputs={k:str(p) for k,p in o.items()}) for c,v,o,_ in history]))
    return list(rows.values()), dropped
