"""Render the final optimized (Stage C) keyframe bodies with the SAME camera, scene and settings
as the draft / first-VPoser keyframe renders.

    python render_optimized.py <folder key> <example> <hypothesis>
      -> <hyp>/keyframe_renders/optimized/frame_NNNN__reference{,_mask}.png + camera.json
Runs on a compute node (blender env); poses come from keyframe_abc/<key>/<hyp>/optimization.
"""
import hsi_paths
import json,shutil,subprocess,sys
from pathlib import Path
import numpy as np

ROOT=Path(hsi_paths.ROOT);RUN=Path(hsi_paths.RUN_DIR);HERE=Path(__file__).resolve().parent
key,ex,hid=sys.argv[1:4]
import os
h=RUN/key/ex/'hypotheses'/hid;opt=RUN/'keyframe_abc'/key/hid/'optimization'
# RENDER_TAG (default 'optimized') names the output folder, so a test variant renders next to the
# real result instead of over it, e.g. RENDER_TAG=variant_sib_w4 -> keyframe_renders/variant_sib_w4/.
tag=os.environ.get('RENDER_TAG','optimized')
work=h/f'{tag}_render_inputs';work.mkdir(exist_ok=True);entries=[]
# Final pose of EVERY keyframe: Stage C when it ran, otherwise the pose the optimizer kept
# (e.g. preserved_no_operation for contact-free flight frames) from optimized_keyframes.npz.
final=np.load(opt/'optimized_keyframes.npz',allow_pickle=True);final_idx={int(f):i for i,f in enumerate(final['draft_frames'])}
# the FINAL keyframe = the director's keyframe override (auto_repairs of director_ws/<key>/project.json; a view variant <key>_view uses its
# source key) when there is one, else the A/B/C pose. Before this every render (and so every video input) showed the A/B/C pose even when a
# repair replaced it. RENDER_USE_REPAIRS=0 renders A/B/C poses only.
overrides={}
if os.environ.get('RENDER_USE_REPAIRS','1')!='0':
    sys.path.insert(0,str(ROOT))
    from hsi.director.render_sources import overrides_for
    overrides=overrides_for(RUN,key,hid,os.environ.get('RENDER_PROJECT'))
print('RENDER_OVERRIDES',{f:str(v) for f,v in overrides.items()},flush=True)
sys.path[:0]=[str(ROOT/'hsi')];import held_props as _HP
_props=_HP.attached(h/'draft'/ex,json.loads((h/'run_config.json').read_text()) if (h/'run_config.json').exists() else None)
print('HELD_PROPS',[s['id'] for s,_,_ in _props],flush=True)
_Vd=_HP.draft_vertices(h/'draft'/ex) if _props else None   # props keep the draft frame's orientation, moved with the palm
for k in json.loads((opt/'summary.json').read_text())['keyframes']:
    f=k['draft_frame'];src=overrides.get(f) or opt/f'kf_{f:04d}'/'optimized.npz'
    if src.exists():v=np.load(src,allow_pickle=True)['verts_world'].reshape(1,-1,3).astype(np.float32)
    elif f in final_idx:v=final['verts_world'][final_idx[f]].reshape(1,-1,3).astype(np.float32);src=opt/'optimized_keyframes.npz'
    else:continue
    dst=work/f'frame_{f:04d}.npz';np.savez_compressed(dst,vertices=v,source=str(src))
    # hand-held props (held_props.py; HELD_PROPS=0 = off) posed on THIS final keyframe body -> drawn in the video references
    hp=[]
    for spec,L,F in _props:
        pd=work/f'frame_{f:04d}__prop_{spec["id"]}.npz';np.savez_compressed(pd,vertices=_HP.posed_keep_rotation(L,_Vd[min(max(f-1,0),len(_Vd)-1)],v[0],spec['hand']).astype(np.float32),faces=F.astype(np.int32));hp.append(dict(id=spec['id'],path=str(pd)))
    entries.append(dict(stage=tag,frame=f,path=str(dst),targets={},**({'held_props':hp} if hp else {})))
(work/'entries.json').write_text(json.dumps(entries,indent=1)+'\n')
# Render the scene A/B/C actually used: completed seat/saddle slabs removed.
BPY=str(Path(hsi_paths.python('blender')));scene_blend=work/'output_no_seat.blend'
subprocess.run([BPY,str(HERE/'strip_seat_slabs.py'),str(h/'draft'/ex/'output.blend'),str(scene_blend)],check=True)
# VIEW_POSE: move the reference camera to another pose for a view variant. Scene-level decor registry: decor found in ANY case of a scan is
# painted out in every case of that scan (the roman-chair views cannot see enough of the gym mural for YOLO to detect it).
scene_id=json.loads((Path(hsi_paths.EXAMPLES)/ex/'scene_info.json').read_text())['scene'];registry=RUN/'scene_full'/f'decor_{scene_id}.json'
if registry.exists() and os.environ.get('DECOR_CHECK','1')!='0' and not os.environ.get('SCENE_RECOLOR'):
    os.environ['SCENE_RECOLOR']=str(registry);os.environ['DECOR_CHECKED']='1';print('DECOR_REGISTRY',registry)
# SCENE_RECOLOR: repaint a wall decal in the scan's render colours.
if os.environ.get('SCENE_RECOLOR'):subprocess.run([BPY,str(HERE/'recolor_scene_region.py'),str(scene_blend),str(scene_blend),os.environ['SCENE_RECOLOR']],check=True)
# CUT_CEILING=1: down-facing scan faces > 1.2 m above the floor removed from the render scene only (cut_ceiling.py; iron_shirt attic)
if os.environ.get('CUT_CEILING','0')!='0':subprocess.run([BPY,str(HERE/'cut_ceiling.py'),str(scene_blend),str(scene_blend)],check=True)
if os.environ.get('VIEW_POSE'):subprocess.run([BPY,str(HERE/'set_render_camera.py'),str(scene_blend),str(scene_blend),os.environ['VIEW_POSE']],check=True)
common=[BPY,'-u',str(ROOT/'hsi/motion_refinement/render_experiment.py'),
        '--animated-scene',str(scene_blend),'--folder',str(h),'--entries-json',str(work/'entries.json'),'--views','reference',
        '--width','1024','--height','768','--body-style','neutral','--hide-targets','--no-export','--threads','3','--samples','8','--camera-info-view','reference','--force']  # --force: never reuse stale renders
subprocess.run(common+['--output-subdir',f'keyframe_renders/{tag}_raw','--manifest-prefix',f'{tag}_','--camera-info',str(h/f'keyframe_renders/{tag}_camera.json')],check=True,cwd=ROOT)
subprocess.run(common+['--mask-only','--output-subdir',f'keyframe_renders/{tag}_mask_raw','--manifest-prefix',f'{tag}_mask_','--camera-info',str(h/f'keyframe_renders/{tag}_mask_camera.json')],check=True,cwd=ROOT)
dest=h/'keyframe_renders'/tag;dest.mkdir(exist_ok=True)
for prefix,mask in [(f'{tag}_',False),(f'{tag}_mask_',True)]:
    for e in json.loads((h/(prefix+'render_manifest.json')).read_text()):
        shutil.copy2(h/e['images']['reference'],dest/(f"frame_{e['frame']:04d}__reference"+('_mask' if mask else '')+'.png'))
shutil.copy2(h/f'keyframe_renders/{tag}_camera.json',dest/'camera.json')
sys.path.insert(0,str(ROOT))
from hsi.director.render_sources import vertices_hash, file_hash
provenance={}
for entry in entries:
    with np.load(entry['path'],allow_pickle=True) as data:
        provenance[str(entry['frame'])]=dict(source=str(data['source']),vertices_sha256=vertices_hash(data['vertices']),
            image_sha256=file_hash(dest/f"frame_{entry['frame']:04d}__reference.png"))
manifest=dest/'pose_sources.json'
temporary=manifest.with_suffix('.json.tmp');temporary.write_text(json.dumps(provenance,indent=2)+'\n');temporary.replace(manifest)
same=(h/'keyframe_renders/camera.json').exists() and json.loads((h/'keyframe_renders/camera.json').read_text())==json.loads((dest/'camera.json').read_text())
print('OPTIMIZED_RENDERED',key,hid,len(entries),'frames; camera identical to keyframe renders:',same)
# Human-like decor (murals, posters/photos of people, mannequins) must not reach the video model : detect person boxes that are not the
# rendered body; if any, repaint that scan region (render colours only) and render once more. DECOR_CHECK=0 skips; the re-render sets
# DECOR_CHECKED=1 so this runs once.
if os.environ.get('DECOR_CHECK','1')!='0' and not os.environ.get('DECOR_CHECKED') and not os.environ.get('SCENE_RECOLOR'):
    mesh=json.loads((Path(hsi_paths.EXAMPLES)/ex/'scene_info.json').read_text())['paths']['mesh']['path']
    r=subprocess.run([hsi_paths.python('gvhmr'),str(HERE/'detect_scene_distractors.py'),str(dest),mesh,str(dest)],capture_output=True,text=True)
    line=[l for l in r.stdout.splitlines() if l.startswith('DECOR_')];print(line[-1] if line else 'DECOR_CHECK_FAILED '+r.stderr[-500:])
    if line and line[-1].startswith('DECOR_FOUND'):
        reg=json.loads((dest/'decor_recolor.json').read_text());pts=RUN/'scene_full'/f'decor_{scene_id}.npy';shutil.copy2(reg['points'],pts)
        registry.write_text(json.dumps(dict(reg,points=str(pts),scene=scene_id,registered_from=str(dest)),indent=1))
        subprocess.run([sys.executable,__file__,key,ex,hid],check=True,env=dict(os.environ,SCENE_RECOLOR=str(registry),DECOR_CHECKED='1'))
# The render that used a decor recolour (registry or fresh detection) marks its folder for case.py.
if os.environ.get('SCENE_RECOLOR') and os.environ.get('DECOR_CHECKED'):
    (dest/'decor_masked.json').write_text(json.dumps(dict(spec=os.environ['SCENE_RECOLOR'],note='human-like decor painted out of the scan render colours; prompt author sees frame renders, not the photo'),indent=1))
