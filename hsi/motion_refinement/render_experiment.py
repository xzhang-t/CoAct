"""Render every saved initial/five-point/candidate pose with consistent cameras."""
import hsi_paths
import argparse,json,os,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'hsi'));sys.path.insert(0,str(ROOT))
from blender_helpers import material,aim
p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--samples',type=int,default=8);p.add_argument('--threads',type=int,default=2);p.add_argument('--force',action='store_true');p.add_argument('--views',nargs='+',choices=['side','reference','contacts'],default=['side','reference']);p.add_argument('--diagnostic-only',action='store_true',help='Render contact views with a separate manifest; skip shared OBJ/Blend exports');p.add_argument('--entries-json',type=Path);p.add_argument('--output-subdir',default='renders');p.add_argument('--manifest-prefix',default='');p.add_argument('--no-export',action='store_true');p.add_argument('--animated-scene',type=Path,help='Use the current draft baked scene to preserve object transforms at each keyframe');p.add_argument('--width',type=int,default=768);p.add_argument('--height',type=int,default=512);p.add_argument('--body-style',choices=['clothing_colors','neutral'],default='clothing_colors');p.add_argument('--hide-targets',action='store_true');p.add_argument('--fit-all-poses',action='store_true',help='Use fixed orthographic diagnostic cameras framing the union of all poses');p.add_argument('--camera-position-reference',action='store_true',help='Keep the original calibrated in-room viewpoint when fitting the shared camera');p.add_argument('--mask-only',action='store_true',help='Render visible human binary masks using the object-index pass');p.add_argument('--camera-info',type=Path,help='Save complete camera calibration');p.add_argument('--camera-fit-entries-json',type=Path,help='Use a shared pose union for camera fitting across separately rendered hypothesis scenes');p.add_argument('--camera-calibration-input',type=Path,help='Use an existing exact side-camera calibration');p.add_argument('--camera-info-view',choices=['side','reference'],default='side');p.add_argument('--camera-max-fov',type=float,help='Bound horizontal perspective field of view by moving the shared camera back along its view axis');a=p.parse_args();hsi_paths.require_compute();assert a.width>0 and a.height>0;folder=a.folder.resolve();case=json.loads((folder/'case.json').read_text());draft=folder/'draft/roman_chair';entries=[]
if (folder/'run_config.json').exists():
 config=json.loads((folder/'run_config.json').read_text());draft=folder/'draft'/config['example']
 if config.get('version')=='guided_procedural_draft_v2' and not a.animated_scene:
  a.animated_scene=draft/'output.blend'
if a.diagnostic_only:a.views=['contacts']
for stage in ['initial_pose','five_target_fit']:
 for path in sorted((folder/stage).glob('frame_*.npz')):
  frame=int(path.stem.split('_')[-1]);targets=next(f['targets'] for f in case['frames'] if f['frame']==frame)
  entries.append(dict(stage=stage,frame=frame,path=str(path),targets=targets))
for strategy in ['a','b']:
 for result_path in sorted((folder/strategy).glob('candidate_*/result.json')):
  result=json.loads(result_path.read_text())
  parent_path=result_path.parent.parent/str(result.get('parent_id'))/'result.json';parent=json.loads(parent_path.read_text()) if parent_path.exists() else None;parent_frames={f['frame']:f for f in parent['proposal']['frames']} if parent else {};solved={f['frame']:f for f in result['frames']}
  for f in result['proposal']['frames']:
   path=result_path.parent/f'frame_{f["frame"]:04d}.npz'
   old=parent_frames.get(f['frame'],{})
   entries.append(dict(stage=strategy+'/'+result['id'],frame=f['frame'],path=str(path),targets=f['targets'],constraints=f['constraints'],previous_targets=old.get('targets',{}),previous_constraints=old.get('constraints',[]),actual_points=solved[f['frame']]['points'],level=result['level'],evaluation=result['evaluation']))
if a.entries_json:entries=json.loads(a.entries_json.read_text())
render_dir=folder/a.output_subdir;render_dir.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(a.animated_scene or draft/'original_scene.blend'));scene=bpy.context.scene;reference=scene.camera
if a.animated_scene:
 for old in list(scene.objects):
  if old.name in ['SMPL-X human','SMPL-X baked rig'] or old.type=='LIGHT':bpy.data.objects.remove(old,do_unlink=True)
# the draft's animated held prop ('Held prop | ...') is not scan: the per-view visibility reset below re-showed it after the hide at each
# entry -> two cues (pool_shot_hall). Only the pose's own prop ('Pose prop | ...') is drawn.
scan_objects=[ob for ob in scene.objects if ob.type=='MESH' and not ob.name.startswith('Held prop | ')]
# Match build_continuous_motion: the textured scan is visual context, not
# millions of emissive area lights. Dedicated lights illuminate the body.
for ob in scene.objects:
 if ob.type=='MESH':
  for mat in ob.data.materials:
   if mat:mat.cycles.emission_sampling='NONE'
model=np.load(Path(hsi_paths.smplx('male')),allow_pickle=True);v=model['v_template'];faces=model['f'];weights=model['weights'];J=model['J_regressor']@v
xyz=np.load(entries[0]['path'])['vertices'].reshape(-1,10475,3)[0]
mesh=bpy.data.meshes.new('Review SMPL-X');mesh.from_pydata(xyz.tolist(),[],faces.tolist());mesh.update();body=bpy.data.objects.new('Review SMPL-X',mesh);scene.collection.objects.link(body)
for mat in [material('Skin',(.48,.25,.14)),material('Shirt',(.025,.20,.34)),material('Shorts',(.035,.045,.065))]:mesh.materials.append(mat)
for poly in mesh.polygons:
 ids=np.array(poly.vertices);c=v[ids].mean(0);poly.use_smooth=True
 if c[1]>J[[1,2],1].mean() and weights[ids][:,[0,3,6,9,13,14,16,17]].sum(1).mean()>.4:poly.material_index=1
 if J[[4,5],1].mean()*.5+J[[1,2],1].mean()*.5<c[1]<J[[1,2],1].mean()+.08 and abs(c[0])<.28:poly.material_index=2
if a.body_style=='neutral':
 mesh.materials.clear();mesh.materials.append(material('Standard SMPL-X gray',tuple(float(x) for x in os.environ['BODY_RGB'].split(',')) if os.environ.get('BODY_RGB') else (.52,.55,.58)))  # BODY_RGB='r,g,b'
 for poly in mesh.polygons:poly.material_index=0
if (draft/'compiled_controls.json').exists():
 controls=json.loads((draft/'compiled_controls.json').read_text());F=np.array(controls['axes']['forward']);L=np.array(controls['axes']['lateral']);origin=np.array(controls['axes']['origin'])
else:
 surfaces=json.loads((draft/'fitted_surfaces.json').read_text());F=np.array(surfaces['axes']['forward']);L=np.array(surfaces['axes']['lateral']);origin=np.array(surfaces['seat']['origin'])
center=origin+[0,0,.38]
side=reference.copy();side.data=reference.data.copy();scene.collection.objects.link(side);side.name='Consistent side review';side.location=origin+L*2.4-F*1.4+[0,0,1.55];side.data.lens=38;side.data.shift_x=side.data.shift_y=0;aim(side,center)
contact_camera=side.copy();contact_camera.data=side.data.copy();scene.collection.objects.link(contact_camera);contact_camera.name='Contact audit front oblique';contact_camera.location=origin+L*2.5+F*1.8+[0,0,1.3];contact_camera.data.type='ORTHO';contact_camera.data.ortho_scale=3.;aim(contact_camera,origin+[0,0,.25])
if a.camera_position_reference:side.location=reference.location.copy()
if a.fit_all_poses and not a.camera_calibration_input:
 fit_entries=json.loads(a.camera_fit_entries_json.read_text()) if a.camera_fit_entries_json else entries
 all_xyz=np.concatenate([np.load(e['path'])['vertices'].reshape(-1,3) for e in fit_entries])
 # Include the interaction origin, without framing the entire scanned room.
 all_xyz=np.concatenate([all_xyz,np.array([origin])]);frame_center=(all_xyz.min(0)+all_xyz.max(0))*.5
 for cam in [side,contact_camera]:
  # Keep the known in-room camera position: moving back can put a camera behind
  # scanned walls. Orthographic framing does not require increasing distance.
  aim(cam,frame_center)
  cam.data.type='ORTHO';cam.data.shift_x=cam.data.shift_y=0;cam.data.sensor_fit='HORIZONTAL'
  basis=np.array(cam.rotation_euler.to_matrix());projected=(all_xyz-frame_center)@basis
  # With HORIZONTAL sensor fit, ortho_scale is the horizontal camera width.
  cam.data.ortho_scale=float(max(2*np.abs(projected[:,0]).max(),2*np.abs(projected[:,1]).max()*a.width/a.height)*1.15)
  if cam==side:
   # Perspective rays originate at the in-room camera. Orthographic edge rays
   # may start outside the ceiling even when the camera center is indoors.
   camera_local=(all_xyz-np.array(cam.location))@basis;depth=-camera_local[:,2]
   if a.camera_max_fov is not None:
    if not 10<a.camera_max_fov<120:raise ValueError('camera-max-fov must be between 10 and 120 degrees')
    limit=np.tan(np.deg2rad(a.camera_max_fov)*.5)/1.15
    required=np.maximum(np.abs(camera_local[:,0]),np.abs(camera_local[:,1])*a.width/a.height)/limit
    back=max(0.,float(np.max(required-depth)),float(.1-depth.min()))
    cam.location=Vector(np.array(cam.location)+basis[:,2]*(back+.02))
    camera_local=(all_xyz-np.array(cam.location))@basis;depth=-camera_local[:,2]
   if depth.min()<=.01:raise ValueError('Source scene camera cannot frame all poses in front of it')
   tangent=max(np.max(np.abs(camera_local[:,0])/depth),np.max(np.abs(camera_local[:,1])/depth)*a.width/a.height)*1.15
   cam.data.type='PERSP';cam.data.lens=float(cam.data.sensor_width/(2*tangent))
if a.camera_calibration_input:
 from mathutils import Matrix
 calibration=json.loads(a.camera_calibration_input.read_text())
 assert calibration['resolution']==[a.width,a.height]
 side.matrix_world=Matrix(calibration['matrix_world'])
 if calibration.get('blender_transform'):
  # Replaying only matrix_world decomposes/recomposes its float32 rotation,
  # introducing tiny differences. Reuse the original native transform values.
  for key,value in calibration['blender_transform'].items():setattr(side,key,value)
 for key,src in [('type','type'),('lens','lens_mm'),('sensor_width','sensor_width_mm'),('sensor_height','sensor_height_mm'),('sensor_fit','sensor_fit'),('shift_x','shift_x'),('shift_y','shift_y'),('clip_start','clip_start'),('clip_end','clip_end')]:setattr(side.data,key,calibration[src])
regions=[]
for name,surface in case['surfaces'].items():
 if surface['kind']!='triangles':continue
 tri=np.asarray(surface['triangles']);me=bpy.data.meshes.new('Measured '+name);me.from_pydata(tri.reshape(-1,3).tolist(),[],np.arange(tri.size//3).reshape(-1,3).tolist());me.update();ob=bpy.data.objects.new('Measured '+name,me);scene.collection.objects.link(ob);me.materials.append(material('Region '+name,(.32,.12,.09) if name in ['seat','back'] else (.28,.30,.34)));ob.hide_render=True;regions.append(ob)
 if surface.get('geometry_status')=='inferred':
  ob.name='INFERRED proxy '+name;me.materials.clear();me.materials.append(material('Inferred proxy '+name,(.95,.42,.04)))
# Approximate contact hypotheses are distinct from the five optimization targets.
# Small cyan markers locate inferred contacts; they are not replacement surfaces.
for name,contact in case.get('contact_location_hypotheses',{}).items():
 if a.hide_targets:continue
 if contact['geometry_status']!='inferred':continue
 bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=6,radius=.012,location=contact['position_world']);ob=bpy.context.object;ob.name='INFERRED anatomical contact '+name;ob.data.materials.append(material('Inferred contact '+name,(.05,.85,.95),1));ob.hide_render=True;regions.append(ob)
for name,off,power in [('Key',L*1.5-F+np.array([0,0,2.5]),500),('Fill',-L*1.5-F+np.array([0,0,2.]),300)]:
 d=bpy.data.lights.new(name,'AREA');d.energy=power;d.size=3;ob=bpy.data.objects.new(name,d);scene.collection.objects.link(ob);ob.location=origin+off;aim(ob,center)
scene.world=bpy.data.worlds.new('Review world');scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.65,.65,.65,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.6
scene.render.engine='CYCLES';scene.cycles.samples=a.samples;scene.cycles.use_denoising=True;scene.cycles.max_bounces=2;scene.render.threads_mode='FIXED';scene.render.threads=min(a.threads,max(1,int(os.environ.get('WORKFLOW_CPU_THREADS',a.threads))))
prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='CUDA';prefs.get_devices()
for device in prefs.devices:device.use=device.type=='CUDA'
scene.cycles.device='GPU';scene.render.use_persistent_data=True;scene.render.resolution_x=a.width;scene.render.resolution_y=a.height;scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1.;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.view_settings.view_transform='AgX'
if a.camera_info:
 bpy.context.view_layer.update()
 info_cam={'side':side,'reference':reference,'contacts':contact_camera}[a.camera_info_view]
 world=np.array(info_cam.matrix_world);world_to_blender=np.linalg.inv(world)
 world_to_cv=np.diag([1.,-1.,-1.,1.])@world_to_blender
 sensor_fit=info_cam.data.sensor_fit
 effective_fit='HORIZONTAL' if sensor_fit=='AUTO' and a.width>=a.height else ('VERTICAL' if sensor_fit=='AUTO' else sensor_fit)
 sensor_size=info_cam.data.sensor_width if effective_fit=='HORIZONTAL' else info_cam.data.sensor_height
 view_size=a.width if effective_fit=='HORIZONTAL' else a.height
 fx=float(info_cam.data.lens/sensor_size*view_size)
 K=[[fx,0,a.width/2-info_cam.data.shift_x*view_size],[0,fx,a.height/2+info_cam.data.shift_y*view_size],[0,0,1]]
 calibration=dict(resolution=[a.width,a.height],pixel_aspect=[1,1],type=info_cam.data.type,lens_mm=info_cam.data.lens,sensor_width_mm=info_cam.data.sensor_width,sensor_height_mm=info_cam.data.sensor_height,sensor_fit=info_cam.data.sensor_fit,shift_x=info_cam.data.shift_x,shift_y=info_cam.data.shift_y,clip_start=info_cam.data.clip_start,clip_end=info_cam.data.clip_end,matrix_world=world.tolist(),world_to_camera_blender=world_to_blender.tolist(),world_to_camera_opencv=world_to_cv.tolist(),K=K,projection_matrix_opencv=(np.array(K)@world_to_cv[:3]).tolist(),conventions=dict(world='Original scene coordinates, metres',blender_camera='X right, Y up, -Z forward',opencv_camera='X right, Y down, Z forward',pixels='Origin at top-left image boundary; pixel centers at (column+0.5,row+0.5)'),scope='All initial/refined frames from both hypotheses share this exact camera')
 calibration['blender_transform']=dict(rotation_mode=info_cam.rotation_mode,location=list(info_cam.location),scale=list(info_cam.scale),rotation_euler=list(info_cam.rotation_euler),rotation_quaternion=list(info_cam.rotation_quaternion),rotation_axis_angle=list(info_cam.rotation_axis_angle))
 a.camera_info.parent.mkdir(parents=True,exist_ok=True);a.camera_info.write_text(json.dumps(calibration,indent=2)+'\n')
if a.mask_only:
 for ob in scene.objects:ob.pass_index=0
 body.pass_index=1;scene.view_layers[0].use_pass_object_index=True
 scene.use_nodes=True;tree=scene.node_tree;tree.nodes.clear()
 layer=tree.nodes.new('CompositorNodeRLayers');mask=tree.nodes.new('CompositorNodeIDMask');mask.index=1;mask.use_antialiasing=False
 output=tree.nodes.new('CompositorNodeComposite');tree.links.new(layer.outputs['IndexOB'],mask.inputs['ID value']);tree.links.new(mask.outputs['Alpha'],output.inputs['Image'])
 scene.render.image_settings.color_mode='BW';scene.render.image_settings.color_depth='8';scene.render.dither_intensity=0
 scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.view_settings.exposure=0;scene.view_settings.gamma=1
 scene.cycles.use_denoising=False
colors={'pelvis':(.9,.1,.75),'left_palm':(.95,.2,.05),'right_palm':(.95,.7,.05),'left_sole':(.05,.8,.2),'right_sole':(.05,.35,1.)};markers={}
for name,color in colors.items():
 if a.hide_targets:continue
 bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=6,radius=.015);ob=bpy.context.object;ob.name='Target '+name;ob.data.materials.append(material('Target '+name,color,1));markers[name]=ob
for entry in entries:
 if a.animated_scene:scene.frame_set(entry['frame'])
 stem=entry['stage'].replace('/','__')+f'__frame_{entry["frame"]:04d}';xyz=np.load(entry['path'])['vertices'].reshape(-1,10475,3)[0];mesh.vertices.foreach_set('co',xyz.ravel());mesh.update()
 for name,ob in markers.items():ob.location=entry['targets'][name]
 annotations=[dict(label=name,kind='five_point',target=xyz,previous=entry.get('previous_targets',{}).get(name),actual=entry.get('actual_points',{}).get(name),color=list(colors[name])) for name,xyz in entry['targets'].items()]
 previous_fine={c['id']:c for c in entry.get('previous_constraints',[]) if c['kind']=='point'};extras=[]
 # hand-held props of this pose (render_optimized.py, held_props.py): drawn, never part of the person mask (pass_index 0); the draft's own
 # animated copy in the animated scene ('Held prop | ...') stays hidden
 for ob_ in [o for o in bpy.data.objects if o.name.startswith('Held prop | ')]:ob_.hide_render=True
 for hp_ in entry.get('held_props',[]):
  z_=np.load(hp_['path']);me_=bpy.data.meshes.new('Pose prop | '+hp_['id']);me_.from_pydata(z_['vertices'].tolist(),[],z_['faces'].tolist());me_.update()
  ob_=bpy.data.objects.new('Pose prop | '+hp_['id'],me_);scene.collection.objects.link(ob_);me_.materials.append(material('Held prop',(.55,.42,.22)));ob_.pass_index=0;extras.append(ob_)
 for c in ([] if a.hide_targets else entry.get('constraints',[])):
  if c['kind']=='point':
   bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=6,radius=.018,location=c['target']);ob=bpy.context.object;ob.name='Fine target '+c['feature'];ob.data.materials.append(material('Fine target '+c['id'],(.75,.12,.95),1));extras.append(ob)
   annotations.append(dict(label=c['feature']+' ['+c['id']+']',kind='fine_point',target=c['target'],previous=previous_fine.get(c['id'],{}).get('target'),actual=entry.get('actual_points',{}).get(c['feature']),color=[.75,.12,.95]))
  elif c['kind']=='direction' and c['start'] in entry.get('actual_points',{}):
   start=np.asarray(entry['actual_points'][c['start']]);d=np.asarray(c['target']);end=start+.25*d/np.linalg.norm(d)
   annotations.append(dict(label=c['start']+' -> '+c['end'],kind='direction',target=end.tolist(),previous=start.tolist(),actual=None,color=[.1,.8,.95]))
 entry['target_annotations']={}
 obj_path=Path(entry['path']).with_suffix('.obj')
 if not a.diagnostic_only and not a.no_export and not obj_path.exists():
  with obj_path.open('w') as stream:
   stream.write('# SMPL-X pose in scene world coordinates, metres\n');np.savetxt(stream,xyz,fmt='v %.8f %.8f %.8f');np.savetxt(stream,faces+1,fmt='f %d %d %d')
 entry['images']={view:os.path.relpath(render_dir/f'{stem}__{view}.png',folder) for view in ['side','reference','contacts'] if (render_dir/f'{stem}__{view}.png').exists()}
 for view,cam in [('side',side),('reference',reference),('contacts',contact_camera)]:
  if view not in a.views:continue
  path=render_dir/f'{stem}__{view}.png';entry['images'][view]=os.path.relpath(path,folder)
  scene.camera=cam;bpy.context.view_layer.update()
  from bpy_extras.object_utils import world_to_camera_view
  projected=[]
  for note in annotations:
   item=dict(note)
   for key in ['target','previous','actual']:
    if note.get(key) is not None:
     uv=world_to_camera_view(scene,cam,Vector(note[key]));item[key+'_pixel']=[float(uv.x*a.width),float((1-uv.y)*a.height),float(uv.z)]
   projected.append(item)
  entry['target_annotations'][view]=projected
  camera_points=[world_to_camera_view(scene,cam,Vector(point)) for point in xyz] if a.fit_all_poses else []
  if camera_points:
   uv=np.array([[p.x,p.y,p.z] for p in camera_points]);entry.setdefault('body_frame_bounds',{})[view]=dict(min=uv.min(0).tolist(),max=uv.max(0).tolist(),fully_in_frame=bool((uv[:,:2]>=0).all() and (uv[:,:2]<=1).all() and (uv[:,2]>0).all()))
  if a.force or not path.exists():
   for ob in scan_objects:ob.hide_render=view=='contacts'
   for ob in regions:ob.hide_render=view!='contacts'
   scene.camera=cam;scene.render.filepath=str(path);bpy.ops.render.render(write_still=True)
 print('RENDERED',stem,flush=True)
 for ob in extras:bpy.data.objects.remove(ob,do_unlink=True)
scene.camera=side;scene['review_note']='Static review pose; all independent poses are saved as NPZ and OBJ. This is not a continuous animation.'
for ob in scan_objects:ob.hide_render=False
for ob in regions:ob.hide_render=True
if not a.diagnostic_only and not a.no_export:
 bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(folder/'pose_review.blend'),compress=True)
prefix=a.manifest_prefix or ('contacts_' if a.diagnostic_only else '')
(folder/(prefix+'render_manifest.json')).write_text(json.dumps(entries,indent=2)+'\n')
(folder/(prefix+'render_settings.json')).write_text(json.dumps(dict(engine='CYCLES',samples=a.samples,resolution=[a.width,a.height],pixel_aspect=[1,1],body_style=a.body_style,target_markers=not a.hide_targets,fit_all_poses=a.fit_all_poses,cameras={name:dict(matrix_world=[list(row) for row in cam.matrix_world],type=cam.data.type,ortho_scale=cam.data.ortho_scale) for name,cam in [('side',side),('contacts',contact_camera),('reference',reference)]},scan_emission_sampling='NONE',views=sorted(set(v for e in entries for v in e['images'])),contacts_view='Source-mesh regions and separately labeled inferred proxies; anatomical location markers are omitted when hide-targets is enabled. Most scan geometry is hidden for visibility. This view does not alter optimization geometry.',static_review_only=True),indent=2)+'\n');print('REVIEW_DONE',len(entries),flush=True);sys.stdout.flush();os._exit(0)
