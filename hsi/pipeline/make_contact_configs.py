"""Export configuration of one hypothesis: contact labels (type) and surface-normal rules derived from the plan text.

    python hsi/pipeline/make_contact_configs.py <key> <example> <hypothesis>   -> contacts/<key>/<hypothesis>.export_config.json
Unknown geometry stays inferred.
"""
import hsi_paths
import json,os
from pathlib import Path

ROOT=Path(hsi_paths.ROOT)
RUN=hsi_paths.RUN_DIR
import sys
HYPS=[tuple(sys.argv[1:4])]

import re
# Rules:
#   grasp  = hand/palm/finger contact whose plan function is not plain support (restraint, balance, ...)
#   normal = world up for supports on a top face; opposite the authored palm normal for grasps;
#            opposite the authored patch normal for supports on other faces and for moving
#            completed parts (pedals); unknown for seats (tilt and padding unmeasured).
HAND=re.compile(r'hand|palm|finger|thumb',re.I);SEAT=re.compile(r'saddle|seat|cushion|sofa|chair|bench',re.I)
def moving_surfaces(b,ex):
    """Plan surface ids bound to a MOVING completed part in this draft (e.g. pedals)."""
    d=ROOT/b/'draft'/ex;assets=d/'contact_surface_assets.json';binds=d/'surface_contact_bindings.json'
    if not assets.exists() or not binds.exists():return {}
    moving={q['id'] for q in json.loads(assets.read_text())['parts'] if q.get('motion')}
    return {r['contact_id']:r['surface_asset_id'] for r in json.loads(binds.read_text()) if r.get('surface_asset_id') in moving}

WRAP=re.compile(r'wrap|grip|grasp|hold|around|clasp|hang',re.I)
def auto_type(c,hyp=None):
    side=str((hyp or {}).get('surface_side',''))
    return 'grasp' if HAND.search(c['body_region']) and (c['function']!='support' or WRAP.search(c['body_region']+' '+side)) else 'support'

def contact_type(c,hyp=None):
    if auto_type(c,hyp)=='grasp':return 'grasp',f'Plan function={c["function"]}, body region "{c["body_region"]}" on a grasped surface.'
    return 'support',f'Plan function={c["function"]}, body region "{c["body_region"]}" bears load on an upper face.'

def auto_rule(c,hyp,surface,movers,descr):
    if c['id'] in movers:
        return dict(rule='opposite_authored_patch_normal',evidence=f'Plan: {descr} Bound to moving completed part {movers[c["id"]]}; opposite authored patch normal, not measured.'),True
    if auto_type(c,hyp)=='grasp':
        return dict(rule='opposite_authored_palm_normal',evidence=f'Plan: {descr} Grasped ({hyp.get("surface_side","")}); opposite authored palm direction; not an independent scan measurement.'),False
    if SEAT.search(descr) and re.search(r'glute|buttock|pelvis|thigh|sit',c['body_region'],re.I):
        return dict(rule='unknown',evidence=f'Plan: {descr} Seat; tilt and padding not measured.'),False
    if re.match(r'(underside|bottom|lower face)',str(hyp.get('surface_side','')),re.I):
        return dict(rule='world_down',evidence=f'Plan: {descr} Contact on the underside ({hyp.get("surface_side","")}); treated as facing straight down.'),False
    if str(hyp.get('surface_side','')).startswith('top'):
        return dict(rule='world_up',evidence=f'Plan: {descr} Support on the top face; treated as horizontal.'),False
    return dict(rule='opposite_authored_patch_normal',evidence=f'Plan: {descr} Support on a non-top face ({hyp.get("surface_side","")}); opposite authored patch normal.'),False

for key,ex,hid in HYPS:
    b=f'{RUN}/{key}/{ex}/hypotheses/{hid}';plan=json.loads((ROOT/b/'planner/interaction_plan.json').read_text())
    assignment=json.loads((ROOT/b/'outcome.json').read_text())['assignment']
    chosen={c['id']:next(h for h in c['hypotheses'] if h['id']==assignment['contacts'][c['id']]) for c in plan['contacts'] if c['id'] in assignment['contacts']}
    rules={};types={};movers=moving_surfaces(b,ex);descr={x['id']:x.get('description','') for x in plan['surfaces']};moving=set()
    for c in plan['contacts']:
        if c['id'] not in chosen:continue
        h=chosen[c['id']];s=h['surface_id']
        rules[s],mv=auto_rule(c,h,s,movers,descr.get(s,''))
        if mv:moving.add(s)
        t,ev=contact_type(c,h);types[c['id']]=dict(type=t,evidence=ev)
    motion={s:dict(relation='rotating',evidence='Authored crank/pedal trajectory of this draft',trajectory_source=f'{b}/draft/{ex}/frame_specs.json',
                   world_target_track='Per-frame target_position_world in exported records; do not hold one world point throughout the cycle',independently_video_verified=False) for s in moving}
    out=f'{RUN}/contacts/{key}/{hid}'
    cfg=dict(schema_version='full_contact_export_config_v1',example=ex,hypothesis=hid,branch=b,draft=f'{b}/draft/{ex}',
             plan=f'{RUN}/{key}/{ex}/planner/interaction_plan.json',mode_id=assignment['mode_id'],assignment_id=assignment['assignment_id'],
             camera=f'{b}/keyframe_renders/camera.json',scene=f'{RUN}/scene_full/{ex}_full_crop.ply',
             output_dir=out,episode_split_target_jump_m=0.02,
             # ALLOW_UNRESOLVED=1: keep going when keyframes have no contacts (flight phases, or stance on a
             # moving belt that the draft does not mark as contact); they get collision terms only.
             allow_unresolved_contact_frames=os.environ.get('ALLOW_UNRESOLVED')=='1',surface_normal_rules=rules,surface_motion_rules=motion,contact_types=types,
             authored_by='rules in hsi/pipeline/make_contact_configs.py applied to the plan text')
    # The export rewrites <out>/config.json (adding scene-asset fields), so the INPUT config lives
    # outside its output folder; otherwise the export's input-hash check trips.
    (ROOT/out).mkdir(parents=True,exist_ok=True);(ROOT/f'{out}.export_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(ex,hid,len(types),'contacts',sorted({v['type'] for v in types.values()}))
