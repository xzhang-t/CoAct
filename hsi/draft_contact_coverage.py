"""Conservative boundary-support completion and explicit dense contact coverage.

Never invent a surface or borrow another step's lateral target coordinates.
Only previously authored horizontal support planes are eligible in this adapter.
"""
import copy
import re
import numpy as np

DEFAULT_POLICY=dict(neighbor_frames=3,max_plane_gap_m=.015,max_tangent_distance_m=.15,
                    max_tangent_speed_mps=.10,max_separating_speed_mps=.05,
                    max_approach_speed_mps=.50)

def complete_contact_coverage(specs,vertices,registry,choices,cfg,fps):
    policy={**DEFAULT_POLICY,**cfg.get('contact_coverage_policy',{})}
    output=copy.deepcopy(specs);rows=[]
    centers={feature:vertices[:,info['vertices']].mean(axis=1) for feature,info in registry.items() if feature in ['left_sole','right_sole']}
    for s in output:
        fid=s['frame'];original_count=len(s['contacts']);trials=[];added=[]
        # Native procedural drafts can explicitly author flight in the action
        # text while marking every controlled constraint non-contact. Preserve
        # that declaration; do not mistake it for a missing support annotation.
        # A phase named "jump", empty contacts alone, or missing flags is not enough.
        constraints=s.get('constraints') or []
        action=s.get('action') or ''
        explicit_flight=re.search(r'\bcontact[- ]free\s+flight\b|\bairborne\s+with\s+no\s+contacts?\b',action,re.I)
        if not s.get('contact_state') and not s['contacts'] and explicit_flight and constraints and all(c.get('contact') is False for c in constraints):
            s.update(contact_state='airborne',no_contact_reason=action,
                     no_contact_declaration_source='authored action plus explicit non-contact constraint flags')
        declared=s.get('contact_state')
        if not s['contacts'] and declared not in ['airborne','intentional_no_contact']:
            candidates={}
            for other in specs:
                if other['phase_id']!=s['phase_id'] or not 0<abs(other['frame']-fid)<=policy['neighbor_frames']:continue
                for c in other['contacts']:
                    if c['feature'] not in centers or not c.get('fixed'):continue
                    surface=choices[c['id']]['surface_id']
                    if cfg.get('surface_normal_rules',{}).get(surface,{}).get('rule')!='world_up':continue
                    if cfg.get('surface_motion_rules',{}).get(surface):continue
                    if cfg.get('contact_types',{}).get(c['id'],{}).get('type')!='support':continue
                    old=candidates.get(c['id'])
                    if old is None or abs(other['frame']-fid)<abs(old[0]-fid):candidates[c['id']]=(other['frame'],c,surface)
            accepted=[]
            for cid,(source,c,surface) in candidates.items():
                feature=c['feature'];track=centers[feature];p=track[fid-1];anchor=np.asarray(c['target_world']);normal=np.array([0.,0.,1.])
                gap=float((p-anchor)@normal);target=p-gap*normal;distance=float(np.linalg.norm(target-anchor))
                lo=max(0,fid-2);hi=min(len(track)-1,fid)
                velocity=(track[hi]-track[lo])*fps/max(hi-lo,1)
                normal_speed=float(velocity@normal);tangent_speed=float(np.linalg.norm(velocity-normal_speed*normal))
                reasons=[]
                if abs(gap)>policy['max_plane_gap_m']:reasons.append('Body patch is not close enough to the authored support plane')
                if distance>policy['max_tangent_distance_m']:reasons.append('Different foot placement or unsupported surface extent')
                if tangent_speed>policy['max_tangent_speed_mps']:reasons.append('Foot is moving tangentially; fixed support cannot be inferred')
                if normal_speed>policy['max_separating_speed_mps']:reasons.append('Foot is leaving the support plane')
                if normal_speed < -policy['max_approach_speed_mps']:reasons.append('Foot is approaching too quickly to infer established support')
                evidence=dict(source_frame=source,source_contact_id=cid,surface_id=surface,plane_gap_m=gap,tangent_distance_m=distance,
                    normal_speed_mps=normal_speed,tangent_speed_mps=tangent_speed,target_source='Current-frame sole patch projected to same-phase neighboring authored horizontal support plane',
                    no_neighbor_xy_copy=True,independently_confirmed=False,rejection_reasons=reasons)
                trials.append(evidence)
                if reasons:continue
                new=copy.deepcopy(c);new.update(target_world=target.tolist(),geometry_status='inferred_boundary_support',
                    evidence='Support annotation completed from current draft geometry and a neighboring authored same-phase support plane; contact existence remains inferred.',
                    contact_completion=evidence)
                accepted.append(new)
            for new in accepted:
                if sum(x['feature']==new['feature'] for x in accepted)>1:
                    new['contact_completion']['rejection_reasons'].append('Multiple compatible support identities for the same body patch; unresolved')
                    continue
                s['contacts'].append(new);added.append(new['id'])
        state='authored_contacts' if original_count else 'inferred_boundary_support' if added else 'intentional_no_contact' if declared in ['airborne','intentional_no_contact'] else 'unresolved_missing_contact'
        rows.append(dict(draft_frame=fid,phase_id=s['phase_id'],status=state,original_contact_count=original_count,contact_count=len(s['contacts']),added_contact_ids=added,candidates=trials,
                         no_contact_reason=s.get('no_contact_reason') if state=='intentional_no_contact' else None,
                         no_contact_declaration_source=s.get('no_contact_declaration_source')))
    # a short contact-free gap (<= FLIGHT_MAX_FRAMES, default 6) bracketed by sole support on the SAME surface just before and just after is
    # a flight phase (running on a belt / floor, small jumps): intentional no-contact, not a missing annotation. treadmill h0: frames 81-83,
    # 91-93, 101-103, 111-113 (both feet off the belt every 10 frames) blocked the video chain.
    import os as _os
    FL=int(_os.environ.get('FLIGHT_MAX_FRAMES', policy.get('flight_max_frames', 6)))
    byf={x['frame']:x for x in output}; stat={r['draft_frame']:r for r in rows}
    def sole_surfaces(f):
        x=byf.get(f); return {choices[c['id']]['surface_id'] for c in (x or {}).get('contacts', []) if c['feature'] in ('left_sole','right_sole') and c['id'] in choices}
    frames=sorted(byf); i=0
    while i<len(frames):
        f=frames[i]
        if stat[f]['status']!='unresolved_missing_contact': i+=1; continue
        j=i
        while j+1<len(frames) and stat[frames[j+1]]['status']=='unresolved_missing_contact': j+=1
        gap=frames[i:j+1]; before=sole_surfaces(frames[i]-1); after=sole_surfaces(frames[j]+1)
        if len(gap)<=FL and before and (before & after):
            for g in gap:
                why=f'flight phase: both feet off the support between sole contacts on {sorted(before & after)} (frames {frames[i]-1} and {frames[j]+1}, {len(gap)}-frame gap)'
                byf[g].update(contact_state='airborne',no_contact_reason=why,no_contact_declaration_source='coverage: short flight gap between same-surface sole supports')
                stat[g].update(status='intentional_no_contact',no_contact_reason=why,no_contact_declaration_source=byf[g]['no_contact_declaration_source'])
        i=j+1
    # a short gap (<= FL frames) where the support switches between FEET ONLY and HANDS ONLY (jump-and-catch, drop-down) is an intentional
    # flight. Sole -> sole on another surface stays unresolved (test_long_gap_or_other_surface_is_not_flight).
    def kinds(f):
        x=byf.get(f); fe={c['feature'] for c in (x or {}).get('contacts', [])}
        return 'feet' if fe and fe <= {'left_sole','right_sole'} else 'hands' if fe and fe <= {'left_palm','right_palm'} else None
    i=0
    while i<len(frames):
        f=frames[i]
        if stat[f]['status']!='unresolved_missing_contact': i+=1; continue
        j=i
        while j+1<len(frames) and stat[frames[j+1]]['status']=='unresolved_missing_contact': j+=1
        gap=frames[i:j+1]
        if len(gap)<=FL and {kinds(frames[i]-1), kinds(frames[j]+1)} == {'feet', 'hands'}:
            for g in gap:
                why=f'airborne: feet <-> hands support switch in the air (frames {frames[i]-1} and {frames[j]+1}, {len(gap)}-frame gap; jump-and-catch / drop)'
                byf[g].update(contact_state='airborne',no_contact_reason=why,no_contact_declaration_source='coverage: short feet<->hands support switch')
                stat[g].update(status='intentional_no_contact',no_contact_reason=why,no_contact_declaration_source=byf[g]['no_contact_declaration_source'])
        i=j+1
    unresolved=[r['draft_frame'] for r in rows if r['status']=='unresolved_missing_contact']
    intentional=[r for r in rows if r['status']=='intentional_no_contact']
    missing_reasons=[r['draft_frame'] for r in intentional if not r['no_contact_reason']]
    report=dict(policy=policy,frames=rows,frame_count=len(specs),completed_frames=[r['draft_frame'] for r in rows if r['added_contact_ids']],
                unresolved_frames=unresolved,intentional_no_contact_frames=[r['draft_frame'] for r in intentional],missing_no_contact_reason_frames=missing_reasons,
                complete=not unresolved and not missing_reasons,
                limitation='Conservative inferred support annotation, not measured collision/contact certification. No new support geometry or pose optimization.')
    return output,report
