"""Recheck queued severe draft collisions on each actual repaired pose."""
import json
from pathlib import Path
from hsi.guided_motion.scene_in_body_check import pose_collision, HARD_M


def evaluate(case, vertices, joints, faces, queue, contacts):
    if case.draft_frame not in ((queue or {}).get('scene_collision') or {}).get('frames', []): return None
    try:
        if joints is None or faces is None: raise ValueError('Collision recheck requires actual repaired joints and faces')
        from hsi.guided_motion.target_surface import surface_meshes
        scene=Path(case.scene_dir)
        if not hasattr(case,'_draft_collision_parts'):
            spec=json.loads((scene/'motion_spec.json').read_text());frames=json.loads((scene/'frame_specs.json').read_text())
            _,parts=next(surface_meshes(scene,spec,frames,[case.draft_frame]))
            case._draft_collision_parts=parts
        cs=[dict(feature=c['body_part'],target_world=c.get('target_position_world',c.get('target_world'))) for c in contacts]
        r=pose_collision(vertices,faces,joints,cs,case._draft_collision_parts)
        r['failures']=([f"severe scene/body penetration {r['max_depth_m']*100:.1f} cm"] if r['max_depth_m']>=HARD_M else [])
        r['failures'] += [f"{x['body_part']} passes through {x['source_id']}" for x in r['limb_crossings']]
        r['excess_cm']=max(0.,r['max_depth_m']-HARD_M)*100+sum(x['endpoint_plane_clearance_m']*100 for x in r['limb_crossings'])
        return r
    except Exception as e:
        return dict(passed=False,status='unresolved',error=str(e),failures=['Severe collision recheck unresolved: '+str(e)],excess_cm=0.)
