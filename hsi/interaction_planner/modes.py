"""Interaction-mode schema, explicit compatible assignments and offline review."""
import copy
import html
import itertools
import json


def need(condition, message):
    if not condition:
        raise ValueError(message)


def validate_modes(plan, registry_ids=False, warnings=None):
    """HARD = structure (ids, references, assignment coverage, version, required
    fields) -> ValueError; SOFT = plausibility (unreferenced hypothesis, filtering without rules, duplicate mode, diversity audit, nested
    lifecycle bookkeeping) -> `warnings` (None = fresh list), returned as result['warnings']."""
    from hsi.interaction_planner.plan import indexed, validate, soft, FORBIDDEN_FIELDS, SCOPE_FLAGS
    W=[] if warnings is None else warnings
    need(plan.get('version')=='interaction_plan_v3', 'Expected interaction_plan_v3')
    if registry_ids:   # body contact registry: all unknown body parts in ONE readable error (sent back to the planner on retry)
        from hsi import body_contact_registry as bcr
        bad=bcr.registry_errors(plan, W); need(not bad, bad[0] if bad else '')   # mappable free text -> registry id + warning
    need(plan['action_summary'], 'Missing common action summary')
    observations=indexed(plan['scene_observations'],'scene_observations')
    requirements=indexed(plan['common_requirements'],'common_requirements')
    modes=indexed(plan['interaction_modes'],'interaction_modes')
    need(observations and requirements and 1<=len(modes)<=5, 'Need observations, common requirements and 1..5 modes')
    # Apply the semantic-only restriction to outer metadata as well as nested plans.
    def walk(x):
        if isinstance(x,dict):
            need(not FORBIDDEN_FIELDS.intersection(x), 'Numerical grounding/bbox fields are forbidden')
            for v in x.values(): walk(v)
        elif isinstance(x,list):
            for v in x: walk(v)
    walk(plan)
    for o in observations.values():
        need(o['components'] and o['relation'] and o['evidence'] and o['uncertainty'], 'Incomplete scene observation')
    for r in requirements.values(): need(r['description'], 'Empty common requirement')
    checks={}; signatures=set(); count=0
    for m in modes.values():
        need(all(m.get(k) for k in ['name','mechanism','body_arrangement','distinct_from_other_modes']), 'Missing mode mechanism or distinction')
        need(m['evidence_ids'] and set(m['evidence_ids'])<=observations.keys(), 'Unknown or missing mode evidence')
        need(isinstance(m['assumptions'],list) and isinstance(m['unresolved_feasibility'],list), 'Missing mode uncertainty')
        nested=m['plan']; need(isinstance(nested,dict) and nested.get('version')=='interaction_plan_v2',f'mode {m["id"]}: each mode needs a complete v2 semantic plan')
        mw=[]; checks[m['id']]=validate(nested, warnings=mw); W+=[f'mode {m["id"]}: {w}' for w in mw]
        phases={p['id'] for p in nested['phases']}
        mapping=m['requirement_phase_map']
        need(set(mapping)==set(requirements),'Map all common requirements exactly')
        need(all(isinstance(ids,list) and ids and set(ids)<=phases for ids in mapping.values()), 'Unknown requirement phase')
        rules=indexed(m['compatibility_rules'],'compatibility_rules')
        for rule in rules.values(): need(rule['rule'] and rule['reason'],'Compatibility rule needs evidence/reason')
        rows=indexed(m['contact_assignments'],'contact_assignments')
        need(rows,'Mode requires compatible contact assignments')
        contacts={c['id']:c for c in nested['contacts']}
        wanted={cid:{h['id'] for h in c['hypotheses']} for cid,c in contacts.items()}
        seen=set(); used={cid:set() for cid in contacts}
        for row in rows.values():
            choices=row['choices']
            need(set(choices)==set(contacts),'Assignment must cover every mode contact exactly')
            need(all(h in wanted[cid] for cid,h in choices.items()),'Unknown assignment hypothesis')
            key=tuple(sorted(choices.items())); need(key not in seen,'Duplicate compatible assignment'); seen.add(key)
            need(row['rationale'],'Assignment needs rationale')
            for cid,h in choices.items(): used[cid].add(h)
        # SOFT (plausibility; the downstream results decide): unreferenced hypotheses, filtering without rules, duplicate modes
        soft(used==wanted,f'mode {m["id"]}: unreferenced hypothesis {sorted(h for cid in wanted for h in wanted[cid]-used[cid])}: not in any compatible assignment nor documented as rejected',W)
        product_size=1
        for ids in wanted.values(): product_size*=len(ids)
        if len(rows)<product_size:
            soft(rules,f'mode {m["id"]}: filtering combinations ({len(rows)} of {product_size}) without explicit compatibility rules',W)
        # Exact duplicate contact and posture structures cannot masquerade as modes
        # merely by changing titles, contact coordinates/descriptions or hypotheses IDs.
        signature=json.dumps(dict(contacts=sorted(
            (c['body_region'],c['function'],c['motion'],sorted(
                (h['surface_id'],h['surface_side'],h['body_side']) for h in c['hypotheses']))
            for c in nested['contacts']),postures=[p['posture'] for p in nested['phases']]),sort_keys=True)
        soft(signature not in signatures,f'mode {m["id"]}: duplicate mode (same contacts and postures as an earlier mode): location variants belong within one mode',W)
        signatures.add(signature); count+=len(rows)
    # SOFT: the diversity audit is bookkeeping, never a reason to reject a plan
    diversity=plan.get('diversity_review'); soft(isinstance(diversity,dict),'diversity_review block missing',W); diversity=diversity if isinstance(diversity,dict) else {}
    if len(modes)<3:
        soft(diversity.get('fewer_than_three_reason'),'Fewer than three modes without an evidence-based explanation (diversity_review.fewer_than_three_reason)',W)
    soft(diversity.get('location_variants_kept_within_modes') and diversity.get('gaps_and_multi_contact_considered'), 'Missing diversity/gap audit (diversity_review.location_variants_kept_within_modes / gaps_and_multi_contact_considered)',W)
    if soft(isinstance(diversity.get('rejected_alternatives'),list),'Missing rejected alternatives audit (diversity_review.rejected_alternatives list)',W):
        for r in diversity['rejected_alternatives']: soft(isinstance(r,dict) and r.get('description') and r.get('reason'),f'Rejected alternative {r!r} needs description and reason',W)
    need(all(plan['scope'].get(k) is False for k in SCOPE_FLAGS), 'Incorrect scope claim')
    return dict(passed=True,interaction_modes=len(modes),assignments=count,mode_validation=checks,
                checks=['nested_semantic_plans','compatible_complete_assignments','common_requirement_mapping',
                        'exact_duplicate_modes','diversity_and_gap_audit'],
                semantic_diversity_verified=False,geometry_verified=False,posture_feasibility_verified=False,warnings=W)


def mode_assignments(plan):
    validate_modes(plan)
    return [dict(mode_id=m['id'],assignment_id=a['id'],contacts=copy.deepcopy(a['choices']))
            for m in plan['interaction_modes'] for a in m['contact_assignments']]


def materialize_mode(plan, assignment):
    """Return a complete compiler-compatible plan, never a mixed-mode contact set."""
    need(assignment in mode_assignments(plan),'Assignment is not an explicitly compatible mode configuration')
    mode=next(m for m in plan['interaction_modes'] if m['id']==assignment['mode_id'])
    result=copy.deepcopy(mode['plan'])
    result['interaction_mode']=dict(id=mode['id'],name=mode['name'],mechanism=mode['mechanism'],
                                    body_arrangement=mode['body_arrangement'],assignment_id=assignment['assignment_id'])
    result['common_requirements']=copy.deepcopy(plan['common_requirements'])
    result['requirement_phase_map']=copy.deepcopy(mode['requirement_phase_map'])
    for contact in result['contacts']:
        hid=assignment['contacts'][contact['id']]
        contact['hypotheses']=[h for h in contact['hypotheses'] if h['id']==hid]
        contact.update(preferred_hypothesis=hid,locked_hypothesis=hid)
    return result


def compatibility_manifest(plan):
    """Record every excluded within-mode combination and its declared rules."""
    result=[]
    for mode in plan['interaction_modes']:
        contacts=mode['plan']['contacts']; ids=[c['id'] for c in contacts]
        valid={tuple(a['choices'][cid] for cid in ids) for a in mode['contact_assignments']}
        excluded=[dict(choices=dict(zip(ids,values)),reason='Not in the explicit compatible assignment set',
                       rule_ids=[r['id'] for r in mode['compatibility_rules']])
                  for values in itertools.product(*[[h['id'] for h in c['hypotheses']] for c in contacts])
                  if values not in valid]
        result.append(dict(mode_id=mode['id'],retained=mode['contact_assignments'],filtered=excluded,
                           rules=mode['compatibility_rules']))
    return dict(modes=result,cross_mode_mixing_allowed=False,geometry_filter_performed=False)


def write_mode_review(out,plan,warnings=None):
    """warnings: the planner validation's SOFT findings / auto-fixes, listed in PLAN.md (never blocking)."""
    audit=compatibility_manifest(plan)
    (out/'compatibility_manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
    lines=['# Interaction modes', '', plan['action_summary'], '',
           'Semantic proposals only. Geometry, reachability and restraint remain unverified.', '',
           '## Common comparison requirements', '']
    lines += [f'- {r["id"]}: {r["description"]}' for r in plan['common_requirements']]
    for m in plan['interaction_modes']:
        lines += ['',f'## {m["id"]}: {m["name"]}', '',m['mechanism'], '',
                  'Body arrangement: '+m['body_arrangement'],'',
                  'Difference: '+m['distinct_from_other_modes'],'',
                  'Compatible assignments:',*['- '+json.dumps(a) for a in m['contact_assignments']],
                  '', 'Coupling rules:', *['- '+r['rule']+' — '+r['reason'] for r in m['compatibility_rules']],
                  '', 'Unresolved feasibility:', *['- '+s for s in m['unresolved_feasibility']]]
    lines+=['','## Diversity audit','',json.dumps(plan.get('diversity_review'),indent=2)]
    if warnings: lines+=['','## Validation warnings (soft findings / auto-fixes; never blocking)','',*['- '+w for w in warnings]]
    markdown='\n'.join(lines)+'\n';(out/'PLAN.md').write_text(markdown)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Interaction modes</title>'
        '<style>body{font:16px system-ui;max-width:1200px;margin:30px auto}pre{white-space:pre-wrap}</style>'
        '<p><a href="interaction_plan.json">Complete plans and phase postures</a> · '
        '<a href="compatibility_manifest.json">Retained / filtered assignments</a></p><pre>'+html.escape(markdown)+'</pre>')
