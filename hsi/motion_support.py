"""Shared, conservative external-support absence metric. All frame IDs are zero based.

This is a necessary-contact test, not a force/balance simulation. No VLM calls.
Flight exemptions come from saved plan + temporal alignment, never body height.
"""
import json
import re
from pathlib import Path
import numpy as np

VERSION = 'external_support_v1'
ROOT = Path(__file__).resolve().parents[1]


def settings():
    from hsi import abc_config
    default=json.loads((ROOT/'hsi/abc_config.json').read_text())['metric']['motion_support']
    path=abc_config.path()
    cfg=dict(default, **(json.loads(path.read_text()).get('metric',{}).get('motion_support',{}) if path else {}))
    if not 0 <= cfg['max_penalty_points'] <= 100 or cfg['detach_cm'] <= 0:
        raise ValueError('Invalid motion support scoring settings')
    return cfg


def intervals(mask):
    out = []; start = None
    for i, value in enumerate(list(mask) + [False]):
        if value and start is None: start = i
        if not value and start is not None: out.append([start, i-1]); start = None
    return out


def load_plan(case):
    p = Path(case.hypothesis)/'planner/interaction_plan.json'
    return (json.loads(p.read_text()), str(p)) if p.exists() else ({}, None)


def support_episode(e, plan):
    if e.get('target_body_feature'): return False
    feature = e.get('feature', '')
    contacts = [c for c in plan.get('contacts', []) if c.get('body_region') == feature]
    if any(c.get('function') == 'support' and c.get('target_kind') != 'body' for c in contacts): return True
    rich = e.get('rich_contact') or {}
    kind=rich.get('contact_type', e.get('contact_type'))
    if kind == 'grasp' and any(c.get('function') == 'restraint' and c.get('target_kind') == 'scene' for c in contacts): return True
    return kind == 'support'


def flight_masks(plan, decisions, nframes, draft_specs=None):
    """Only explicit flight authorization; contact episodes delimit takeoff/catch.
    Historical natural-language plans need an affirmative contact-free-flight phrase.
    Ambiguous jump text or missing temporal alignment becomes unknown, not a pass.
    """
    allowed = np.zeros(nframes, bool); unknown = allowed.copy(); evidence = []
    coverage = allowed.copy()
    for e in decisions.get('contact_episodes', []):
        if support_episode(e, plan):
            a,b=e['active_interval']; coverage[max(0,a):min(nframes,b+1)] = True
    for phase in plan.get('phases', []):
        text = ' '.join(str(phase.get(k,'')) for k in ('name','goal','acceptance_checks')).lower()
        if phase.get('flight_allowed') is False: continue
        explicit = phase.get('flight_allowed') is True or bool(re.search(r'\bcontact[- ]free flight\b|\bunsupported flight\b|\bno body part touches any surface\b', text))
        name=str(phase.get('name','')).lower()
        possible = explicit or bool(re.search(r'\b(jump|jumps|jumping|hop|hopping|leap|flight)\b', name))
        if re.search(r'\b(prepare|preparation|crouch)\b',name) and not explicit: possible=False
        if not possible: continue
        rows = [r for r in decisions.get('phase_alignment', []) if r.get('old_phase') == phase.get('id') and r.get('scope') != 'Representative match, not full phase boundaries']
        spans = [r['video_interval'] for r in rows if r.get('video_interval')]
        if draft_specs is not None:
            fs = [int(r['frame'])-1 for r in draft_specs if r.get('phase_id') == phase.get('id')]
            spans = intervals([i in fs for i in range(nframes)])
        mask = np.zeros(nframes, bool)
        for a,b in spans: mask[max(0,a):min(nframes,b+1)] = True
        if not spans:
            unknown[:] = True
            evidence.append(dict(phase=phase.get('id'), status='flight_timing_unresolved'))
        elif explicit:
            allowed |= mask & ~coverage
            evidence.append(dict(phase=phase.get('id'), status='plan_authorized_flight', phase_intervals=spans,
                                 exempt_intervals=intervals(mask & ~coverage)))
        else:
            unknown |= mask & ~coverage
            evidence.append(dict(phase=phase.get('id'), status='flight_semantics_unresolved', phase_intervals=spans))
    return allowed, unknown, evidence


def summarize(supported, unknown, flight, min_gaps_cm, config=None):
    cfg=config or settings(); supported=np.asarray(supported,bool); unknown=np.asarray(unknown,bool)
    flight=np.asarray(flight,bool); n=len(supported)
    unknown = unknown & ~supported & ~flight
    failed = ~supported & ~unknown & ~flight
    required = ~flight
    penalty = cfg['max_penalty_points'] * int(failed.sum()) / max(1,int(required.sum()))
    status = np.full(n,'unsupported',object); status[unknown]='unverified'; status[supported]='supported'; status[flight]='allowed_flight'
    return dict(version=VERSION, frame_index_base=0, settings=cfg, frames=n, required_frames=int(required.sum()),
        supported_frames=int((supported & ~flight).sum()), unsupported_frames=int(failed.sum()),
        unverified_frames=int(unknown.sum()), flight_frames=int(flight.sum()),
        unsupported_intervals=intervals(failed), unverified_intervals=intervals(unknown), flight_intervals=intervals(flight),
        longest_unsupported_run_frames=max((b-a+1 for a,b in intervals(failed)),default=0),
        penalty_points=round(penalty,4), per_frame_status=status.tolist(),
        min_support_gap_cm=[None if not np.isfinite(x) else round(float(x),3) for x in min_gaps_cm],
        definition='GEO subtracts max_penalty_points times unsupported/required frames; unknown is neither a support pass nor a floating failure. At least one external support is necessary, not sufficient for physical balance.')


def apply_penalty(score, report):
    out=dict(score); penalty=report['penalty_points']
    for key in ('geo_100','geo_100_strict'):
        if key in out:
            out[key+'_before_support']=out[key]
            out[key]=round(max(0.,out[key]-penalty),1)
    if 'limb_crossing' in out and 'geo_100_without_crossing' in out['limb_crossing']:
        counter=dict(out['limb_crossing']);base=counter['geo_100_without_crossing']
        counter['geo_100_without_crossing_before_support']=base
        counter['geo_100_without_crossing']=round(max(0.,base-penalty),1);out['limb_crossing']=counter
    out['external_support']=report
    return out


def closest_points_batched(mesh, points, batch_size=256):
    """Same exact triangle query, batched to avoid rebuilding trimesh's vertex KD
    tree for each frame. Bound temporary triangle-candidate arrays by chunk size.
    """
    import trimesh
    points=np.asarray(points);shape=points.shape
    flat=points.reshape(-1,3)
    # (flop h1: this CPU query ran 2 h on a 45 MB completed scene): exact GPU query (gpu_geom.closest_points, memory "GPU for all compute");
    # only queries it cannot certify go through trimesh. SUPPORT_GPU=0 = the old CPU path.
    import os, sys
    if os.environ.get('SUPPORT_GPU','1')!='0':
        try:
            sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]/'align3d'))
            import gpu_geom
            if gpu_geom.device():
                # far points (nearest scan vertex > FAR_M): only "far" matters (support = gap <= detach_cm, a few cm), so they keep the
                # nearest-vertex point/distance (<= one triangle radius off); near points get the exact GPU triangle query, and only the
                # queries it cannot certify go through trimesh. Exact for everything a support decision can depend on.
                V=np.asarray(mesh.vertices); d0,i0=gpu_geom.nearest(V,flat)
                loc=V[i0].copy(); dist=d0.copy(); near=np.flatnonzero(d0<=float(os.environ.get('SUPPORT_EXACT_M','0.20')))
                if len(near):
                    l2,d2,need=gpu_geom.closest_points(mesh.vertices,mesh.faces,flat[near]); loc[near]=l2; dist[near]=d2
                    need=near[need]
                    for start in range(0,len(need),batch_size):
                        ids=need[start:start+batch_size]; cp,d,_=trimesh.proximity.closest_point(mesh,flat[ids]); loc[ids]=cp; dist[ids]=d
                return loc.reshape(shape), dist.reshape(shape[:-1])
        except ImportError: pass
    locations=[]; distances=[]
    for start in range(0,len(flat),batch_size):
        cp,d,_=trimesh.proximity.closest_point(mesh,flat[start:start+batch_size])
        locations.append(cp);distances.append(d)
    return np.concatenate(locations).reshape(shape), np.concatenate(distances).reshape(shape[:-1])


def score_support(scorer, vertices):
    import trimesh
    vertices=np.asarray(vertices)
    if vertices.ndim != 3 or vertices.shape[-1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Support scoring requires finite nonempty frame-world vertices')
    cfg=settings(); n=len(vertices); plan,plan_path=load_plan(scorer.case)
    dec=scorer.surface_decisions
    draft_specs=None
    if not getattr(scorer.case,'chain',None) and getattr(scorer.case,'draft_dir',None):
        path=Path(scorer.case.draft_dir)/'frame_specs.json'
        if path.exists(): draft_specs=json.loads(path.read_text())
    flight,unknown,evidence=flight_masks(plan,dec,n,draft_specs)
    supported=np.zeros(n,bool); gaps=np.full(n,np.inf); witnesses=[[] for _ in range(n)]
    records=[(int(fr['video_frame']),c) for fr in dec.get('frames',[]) for c in fr.get('contacts',[])]
    # Soles/heels are checked in EVERY frame, including missing contact annotations.
    features={name:np.ones(n,bool) for name in ('left_sole','right_sole','left_heel','right_heel') if name in scorer.reg}
    episodes=[e for e in scorer.eps if support_episode(e,plan)]
    # Missing annotations cannot establish support, but a plausible physical contact
    # on a planned supporting limb prevents a false claim of confirmed floating.
    for c in plan.get('contacts',[]):
        if c.get('target_kind') == 'scene' and c.get('function') in ('support','restraint'):
            features.setdefault(c['body_region'],np.ones(n,bool))
    for e in episodes:
        a,b=e['active_interval']; features.setdefault(e['feature'],np.zeros(n,bool))[max(0,a):min(n,b+1)] = True
    mesh=scorer.scn
    # Scan winding is not consistently oriented. Horizontal faces + contact below
    # the patch centre are used for floor/tread contact; palms require planned support.
    horizontal_ids=np.flatnonzero(np.abs(mesh.face_normals[:,2])>=cfg['horizontal_normal_min'])
    horizontal=mesh.submesh([horizontal_ids],append=True,repair=False) if len(horizontal_ids) else trimesh.Trimesh()
    tolerance=cfg['detach_cm']/100
    missing=[]
    for feature, active in features.items():
        vi=(scorer.reg.get(feature) or {}).get('vertices')
        if feature in ('back','gluteal','left_gluteal','right_gluteal'):
            from body_contact_surface import faces_for
            vi=np.unique(faces_for(dict(feature=feature),vertices.shape[1])).tolist()
        if not vi:
            unknown |= active; missing.append(feature); continue
        foot=any(x in feature for x in ('sole','heel','foot'))
        query_mesh=horizontal if foot else mesh
        active_frames=np.flatnonzero(active)
        if not len(active_frames): continue
        if not len(query_mesh.faces): unknown |= active; continue
        patches=np.asarray(vertices)[:,vi][active_frames]
        locations,distances=closest_points_batched(query_mesh,patches)
        for idx,f in enumerate(active_frames):
            patch=patches[idx]
            current=[e for e in episodes if e['feature']==feature and e['active_interval'][0]<=f<=e['active_interval'][1]]
            # Moving bodies need actual frame-world geometry; static scans cannot certify them.
            if any(e.get('moving_object_id') or (scorer.man and scorer.mc.part_for_surface(scorer.man,e.get('surface_id'))) for e in current):
                unknown[f]=True; continue
            related=[]
            for e in current:
                options=[(vf,c) for vf,c in records if c.get('feature')==feature and c.get('surface_id')==e.get('surface_id')
                         and (not c.get('episode_id') or c['episode_id']==e.get('id'))]
                if options: related.append(min(options,key=lambda x:abs(x[0]-f))[1])
                elif e.get('target_world') is not None: related.append(e)
            uncertain=any((c.get('agent_inference') or {}).get('surface_missing') or c.get('surface_missing')
                          or c.get('geometry_status') in ('unresolved','unverified') for c in related)
            if uncertain: unknown[f]=True
            if not len(query_mesh.faces): unknown[f]=True; continue
            cp,distance=locations[idx],distances[idx]
            if feature in ('back','gluteal','left_gluteal','right_gluteal'):
                from body_contact_surface import query as surface_query
                skin=[surface_query(vertices[f],dict(c,feature=feature))['point'] for c in related if c.get('target_world') is not None]
                if skin:
                    skin=np.asarray(skin);sc,sd=closest_points_batched(query_mesh,skin)
                    patch=np.concatenate([patch,skin]);cp=np.concatenate([cp,sc]);distance=np.concatenate([distance,sd])
            valid=np.ones(len(patch),bool)
            if foot: valid &= cp[:,2]<=patch[:,2].mean()+tolerance
            else:
                # A nearby wall is not the planned bar: constrain the physical witness
                # to a bounded neighbourhood of this episode's supplied target.
                targets=[c.get('target_world') for c in related if c.get('target_world') is not None]
                if not targets:
                    gap=float(distance.min());gaps[f]=min(gaps[f],gap*100)
                    if gap<=tolerance: unknown[f]=True
                    continue
                valid &= np.linalg.norm(cp[:,None,:]-np.asarray(targets)[None,:,:],axis=2).min(1)<=cfg['target_neighbourhood_m']
            if not np.any(valid): continue
            gap=float(distance[valid].min());gaps[f]=min(gaps[f],gap*100)
            if gap<=tolerance:
                # A missing-surface target itself cannot certify support; actual scene
                # contact is still usable for feet (independent of the inferred target).
                if uncertain and not foot: continue
                supported[f]=True;witnesses[f].append(feature)
    if not features or not plan_path: unknown |= ~supported
    report=summarize(supported,unknown,flight,gaps,cfg)
    report.update(plan_source=plan_path, flight_evidence=evidence, support_features=list(features), missing_features=missing,
        per_frame_support_features=witnesses,
        limitations=['Necessary external contact only; no friction, force balance or centre-of-mass test.',
                     'Surface identity uses target neighbourhood, not an independently segmented object.',
                     'Missing surfaces and moving support geometry remain unverified.'])
    return report
