"""Original procedural FK/two-bone IK with skin-patch contact feedback.

This is draft authoring, not VPoser or an unconstrained body-angle optimizer.
"""
import copy, numpy as np
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'hsi'))
from hsi.guided_motion.procedural_ik import solve as endpoint_solve
from hsi.direct_pose_math import NAMES,norm
from hsi.guided_motion.limb_contacts import owner,station,SAME_STATION_M,feature_point

def endpoint_drivers(model,conditions,registry):
    """several contacts of one limb that shift the same endpoint no longer let the LAST one win
    . The most distal station drives
    the endpoint; contacts within 3 cm of that station share it (mean delta = least-squares rigid shift); more proximal ones are
    reported only. Applied at the limb's last endpoint contact (old position relative to knee/elbow contacts). One per limb: unchanged."""
    groups={}
    for i,c in enumerate(conditions):
        o=owner(c['feature'])
        if o and o[1]=='endpoint':groups.setdefault(o[0],[]).append(i)
    role,apply_at={},{}
    for idx in groups.values():
        st={i:station(model,registry,conditions[i]['feature']) for i in idx};lo=min(st.values());used=[i for i in idx if st[i]-lo<=SAME_STATION_M]
        for i in idx:role[i]=('endpoint' if len(used)==1 else 'endpoint_shared') if i in used else 'reported_only'
        apply_at[max(idx)]=used
    return role,apply_at

def solve_pose(model,spec,registry):
    p=copy.deepcopy(spec);conditions=p.get('contacts',[]);joint_ids={n:i for i,n in enumerate(NAMES)}
    for contact in conditions:
        if contact['feature'] not in registry:raise ValueError('Unknown anatomical contact '+contact['feature'])
    r=endpoint_solve(model,p);role,apply_at=endpoint_drivers(model,conditions,registry)
    for iteration in range(5 if conditions else 0):
        errors=[];deltas={}
        for k,c in enumerate(conditions):
            # feature_point: patch mean (default) or its skin point
            feature=c['feature']
            target=np.asarray(c['target_world'],float)
            if c.get('target_body_feature'):
                target=feature_point(r['vertices'],registry,c['target_body_feature'])+np.asarray(c.get('offset_world',[0,0,0]))
            pred=feature_point(r['vertices'],registry,feature,target=target)
            delta=target-pred
            if c.get('surface_normal') is not None and not c.get('target_body_feature'):
                # a region contact (author_lib.region_support / seat_support) is met when the region's nearest skin point touches the
                # support PLANE within region_radius_m of the target: only the normal gap, plus any tangential offset beyond the radius, is
                # corrected -- the pelvis is never dragged sideways onto one point
                n=norm(np.asarray(c['surface_normal'],float));tang=delta-(delta@n)*n;tl=float(np.linalg.norm(tang));rad=float(c.get('region_radius_m',.15))
                delta=(delta@n)*n+(tang*(1-rad/tl) if tl>rad else 0.)
            errors.append(float(np.linalg.norm(delta)))
            # body contact registry: routing = limb_contacts.owner (registry routing; legacy ids identical to the old keywords)
            route=owner(feature)
            if route is None:
                p['pelvis_world']=(np.asarray(p['pelvis_world'])+.7*delta).tolist()
            else:
                limb=route[0];leg=limb.endswith('_leg');side=0 if limb.startswith('left') else 1
                con=next(x for x in p['constraints'] if x['limb']==limb)
                if route[1]=='mid':
                    mid=('left' if side==0 else 'right')+('_knee' if leg else '_elbow')
                    distal=('left' if side==0 else 'right')+('_ankle' if leg else '_wrist')
                    con.update(body_point=mid,target_world=(r['joints'][joint_ids[mid]]+delta).tolist(),shin_direction=c.get('distal_direction',norm(r['joints'][joint_ids[distal]]-r['joints'][joint_ids[mid]]).tolist()))
                else:
                    deltas[k]=delta
                    if k not in apply_at:continue
                    delta=np.mean([deltas[j] for j in apply_at[k]],0)
                    endpoint=con['body_point']
                    current_endpoint=r['vertices'][registry[endpoint]['vertices']].mean(0) if endpoint in registry else r['joints'][joint_ids[endpoint]]
                    con['target_world']=(current_endpoint+delta).tolist()
        if max(errors,default=0)<.002:break
        r=endpoint_solve(model,p)
    reports=[]
    for k,c in enumerate(conditions):
        target=np.asarray(c['target_world'])
        if c.get('target_body_feature'):target=feature_point(r['vertices'],registry,c['target_body_feature'])+np.asarray(c.get('offset_world',[0,0,0]))
        point=feature_point(r['vertices'],registry,c['feature'],target=target)
        err=point-target
        if c.get('surface_normal') is not None and not c.get('target_body_feature'):   # region contact -> plane gap (+ beyond-radius slide)
            n=norm(np.asarray(c['surface_normal'],float));tang=err-(err@n)*n;tl=float(np.linalg.norm(tang));rad=float(c.get('region_radius_m',.15))
            err=(err@n)*n+(tang*(1-rad/tl) if tl>rad else 0.)
        reports.append(dict(contact_id=c['id'],feature=c['feature'],target_world=target.tolist(),predicted_world=point.tolist(),error_m=float(np.linalg.norm(err)),fixed=c.get('fixed',False),geometry_status=c.get('geometry_status','inferred'),**({'ik_role':role[k]} if k in role else {})))
    # realized endpoint vs the AUTHORED endpoint target for limbs with endpoint contacts (drift gate evidence)
    drift=[]
    for con in spec['constraints']:
        if con['limb'] in {owner(c['feature'])[0] for c in conditions if owner(c['feature'])} and con.get('body_point') in registry:
            point=r['vertices'][registry[con['body_point']]['vertices']].mean(0);drift.append(dict(limb=con['limb'],body_point=con['body_point'],drift_m=float(np.linalg.norm(point-np.asarray(con['target_world'],float)))))
    r['anatomical_contact_errors']=reports;r['realized_spec']=p;r['endpoint_drift']=drift
    return r
