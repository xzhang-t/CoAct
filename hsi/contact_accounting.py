"""Expected-contact accounting independent of optimization eligibility.

Count each anatomical feature/frame once. Keep unresolved positive observations
in the denominator, without inventing intervals or restoring released contacts.
Numerical distances retain their shared metric; uncertainty cannot become success.
"""
from collections import Counter
import math

VERSION='expected_contact_accounting_v1'


def target(c):
    return c.get('target_world') if c.get('target_world') is not None else c.get('target_position_world')


def valid_target(c):
    t=target(c)
    return isinstance(t,(list,tuple)) and len(t)==3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in t)


def feature(c):
    return c.get('feature') or c.get('body_part')


def inactive(c):
    return c.get('decision')=='remove' or c.get('existence') in ('absent','not_present') or c.get('position_status') in ('inactive','inactive_retimed')


def source_matches(c,e):
    if feature(c)!=e['feature'] or c.get('surface_id')!=e.get('surface_id'): return False
    eid=c.get('episode_id')
    return not eid or not e.get('id') or eid==e['id']


def evidence_status(c, gap, self_contact=False):
    """Unsolved target takes precedence over a claimed missing surface: the
    evidence-insufficiency exception only applies to a retained supplied point.
    """
    if not self_contact and not valid_target(c): return 'unsolved','no_valid_target'
    ai=c.get('agent_inference') or {}
    if c.get('surface_missing') or ai.get('surface_missing'):
        return 'unknown','missing_surface_evidence'
    if c.get('used_old_fallback') or c.get('position_status')=='old_target_fallback_unverified':
        return 'unknown','unverified_fallback'
    if c.get('geometry_status') in ('unverified','unresolved') or c.get('existence') in ('uncertain','unknown'):
        return 'unknown','unverified_contact_evidence'
    if gap is None or not math.isfinite(gap): return 'unsolved','measurement_unavailable'
    return None,None


def intervals(frames):
    result=[]
    for f in sorted(set(frames)):
        if result and f==result[-1][1]+1: result[-1][1]=f
        else: result.append([f,f])
    return result


def account_contacts(decisions,nframes,measurements,tolerance_cm):
    """measurements maps (episode_index, zero-based frame) to distance in cm.
    Episodes define the resolved timeline. Positive observations recover entries
    dropped solely because target solving/selection failed. Explicit temporal
    evidence is clipped at observed releases and surface changes.
    """
    episodes=decisions.get('contact_episodes',[])
    obs=[(int(fr['video_frame']),c) for fr in decisions.get('frames',[]) for c in fr.get('contacts',[])]
    units={}
    for ei,e in enumerate(episodes):
        a,b=e['active_interval']; sources=[(vf,c) for vf,c in obs if source_matches(c,e) and not inactive(c)
                                         and (c.get('episode_id')==e.get('id') or a<=vf<=b)]
        for f in range(max(0,a),min(nframes-1,b)+1):
            vf,c=min(sources,key=lambda x:(abs(x[0]-f),x[0])) if sources else (f,e)
            row=dict(frame=f,feature=e['feature'],surface_id=e.get('surface_id'),episode_id=e.get('id'),
                     source_frame=vf,record=c,gap_cm=measurements.get((ei,f)),self_contact=bool(e.get('target_body_feature')),
                     source='contact_episode',episode_index=ei)
            key=(f,e['feature'])
            if key in units:
                old=units[key]
                if old['surface_id']!=row['surface_id'] or target(old['record'])!=target(c): old['conflict']=True
                # Never duplicate overlapping samples in the denominator.
            else: units[key]=row
    # Explicit release/absence overrides an obsolete episode until the next
    # positive observation on that feature/surface. Do not score a jump release.
    for vf,c in obs:
        if not inactive(c):continue
        later=[v for v,other in obs if v>vf and feature(other)==feature(c) and other.get('surface_id')==c.get('surface_id') and not inactive(other)]
        stop=min(later) if later else nframes
        for key,row in list(units.items()):
            if vf<=row['frame']<stop and row['feature']==feature(c) and row['surface_id']==c.get('surface_id'):del units[key]
    added=0
    for vf,c in obs:
        if inactive(c): continue
        ft=feature(c)
        if not ft: continue
        temporal=c.get('temporal') or {}; span=temporal.get('active_interval')
        canonical=any(source_matches(c,e) and e['active_interval'][0]<=vf<=e['active_interval'][1] for e in episodes)
        # Resolved entries already underwent release/conflict clipping. Never
        # restore their discarded spans from the pre-compilation observation.
        explicit=span and not canonical and temporal.get('status') in ('observed','context_inferred') and not c.get('merge_conflict')
        a,b=span if explicit else (vf,vf)
        blockers=[v for v,other in obs if v!=vf and feature(other)==ft and
                  ((inactive(other) and other.get('surface_id')==c.get('surface_id')) or
                   (not inactive(other) and other.get('existence') in ('observed','context_inferred') and other.get('surface_id')!=c.get('surface_id')))]
        left=[v for v in blockers if a<=v<vf];right=[v for v in blockers if vf<v<=b]
        if left:a=max(left)+1
        if right:b=min(right)-1
        for f in range(max(0,a),min(nframes-1,b)+1):
            key=(f,ft);old=units.get(key)
            if old is not None:
                if f==vf and old['surface_id']==c.get('surface_id'):
                    old.update(record=c,source_frame=vf)
                elif old['surface_id']!=c.get('surface_id'):
                    old['conflict']=True
                continue
            units[key]=dict(frame=f,feature=ft,surface_id=c.get('surface_id'),episode_id=c.get('episode_id'),
                source_frame=vf,record=c,gap_cm=None,self_contact=bool(c.get('target_body_feature')),
                source='positive_observation_not_in_optimization_episodes',episode_index=None)
            added+=1
    counts=Counter();rows=[];groups={}
    for _,row in sorted(units.items()):
        c=row.pop('record');gap=row['gap_cm']
        status,reason=evidence_status(c,gap,row['self_contact'])
        if row.get('conflict'): status,reason='unknown','conflicting_surface_or_target'
        if status is None:
            status='success' if gap<=tolerance_cm else 'missing'
            reason='within_contact_tolerance' if status=='success' else 'body_detached_from_required_contact'
        row.update(status=status,reason=reason,target_world=target(c));counts[status]+=1;rows.append(row)
        key=(row['feature'],row['surface_id'],status,reason)
        groups.setdefault(key,[]).append(row['frame'])
    total=len(rows);determinate=counts['success']+counts['missing']
    return dict(version=VERSION,frame_index_base=0,denominator_unit='one required anatomical feature per frame',
        expected_contact_frames=total,counts={k:counts[k] for k in ('success','missing','unsolved','unknown')},
        recovered_observation_contact_frames=added,
        success_pct=100*counts['success']/total if total else None,
        verified_success_pct=100*counts['success']/determinate if determinate else None,
        verification_coverage_pct=100*determinate/total if total else None,
        geo_contact_pct=100*counts['success']/total if total else 100.,
        status='evaluated' if total else 'no_required_contacts',
        groups=[dict(feature=ft,surface_id=sid,status=st,reason=rs,intervals=intervals(fs),contact_frames=len(fs)) for (ft,sid,st,rs),fs in groups.items()],
        samples=rows,
        definition='GEO contact = verified successes / all expected contacts. Missing, unsolved and unknown stay in denominator. Released/absent contacts are not requirements; no interpolation beyond explicit temporal evidence.')


