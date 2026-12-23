"""Bake saved fresh trajectories and render the continuous SMPL-X animation."""
import hsi_paths
import argparse,json,os,sys
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mathutils import Matrix,Vector
from direct_pose_math import NAMES
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
def material(name,color,emit=0):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Roughness'].default_value=.72
 if emit:bs.inputs['Emission Color'].default_value=(*color,1);bs.inputs['Emission Strength'].default_value=emit
 return m
def aim(obj,at):obj.rotation_euler=(Vector(at)-obj.location).to_track_quat('-Z','Y').to_euler()
def animate_object(obj,object_id,frames):
 from direct_pose_math import rot
 obj.rotation_mode='QUATERNION'
 for f,p in enumerate(frames,1):
  t=p['object_transforms'][object_id];R=Matrix(rot(t['axis'],t['angle_degrees']));origin=Vector(t['origin'])
  obj.matrix_world=Matrix.Translation(origin+Vector(t['translation']))@R.to_4x4()@Matrix.Translation(-origin)
  obj.keyframe_insert('location',frame=f);obj.keyframe_insert('rotation_quaternion',frame=f)
def proxy_mesh(spec):
 """Build an inferred visible moving-part proxy from current-run evidence."""
 name=spec['id'];verts=[];faces=[]
 if spec['primitive']=='box':
  lo=np.asarray(spec['bounds']['min'],float);hi=np.asarray(spec['bounds']['max'],float)
  verts=[[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
  faces=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
 else:
  center=np.asarray(spec['center_world'],float);axis=np.asarray(spec['axis_world'],float);axis/=np.linalg.norm(axis)
  helper=np.array([0.,0.,1.]) if abs(axis[2])<.9 else np.array([0.,1.,0.]);u=np.cross(axis,helper);u/=np.linalg.norm(u);v=np.cross(axis,u)
  n=24;radius=float(spec['radius_m']);half=float(spec['length_m'])/2
  for d in (-half,half):
   verts.extend((center+axis*d+radius*(u*np.cos(a)+v*np.sin(a))).tolist() for a in np.linspace(0,2*np.pi,n,endpoint=False))
  faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]
  faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
 mesh=bpy.data.meshes.new('Inferred proxy mesh | '+name);mesh.from_pydata(verts,[],faces);mesh.update()
 obj=bpy.data.objects.new('Inferred moving proxy | '+name,mesh);bpy.context.scene.collection.objects.link(obj)
 mat=bpy.data.materials.new('Inferred proxy material | '+name);mat.diffuse_color=(.16,.25,.32,1);mesh.materials.append(mat)
 obj['geometry_status']='inferred';obj['provenance']=spec['evidence'];obj['parent_moving_object_id']=spec['parent_moving_object_id']
 obj['proxy_definition']=json.dumps(spec,sort_keys=True)
 return obj
def build(folder):
 data=np.load(folder/'planned_motion.npz');spec=json.loads((folder/'motion_spec.json').read_text());frames=json.loads((folder/'frame_specs.json').read_text());N=spec['frames'];bpy.ops.wm.open_mainfile(filepath=str(folder/'original_scene.blend'));scene=bpy.context.scene;reference=scene.camera;scan=next(o for o in scene.objects if o.type=='MESH');bpy.context.preferences.filepaths.save_version=0
 archive=np.load(Path(hsi_paths.smplx('male')),allow_pickle=True);v=archive['v_template'];faces=archive['f'];J=data['rest_joints'];parents=data['parents'];weights=archive['weights'];G=data['global_rotations'];roots=data['pelvis_world'];local=data['local_rotations'];corrected=data['corrected_template']
 for mat in scan.data.materials:mat.cycles.emission_sampling='NONE'
 for moving in spec.get('metadata',{}).get('moving_objects',[]):
  if 'bounds' not in moving:continue
  bounds=moving['bounds'];coords=np.empty((len(scan.data.vertices),3));scan.data.vertices.foreach_get('co',coords.ravel());sel=np.all((coords>=bounds['min'])&(coords<=bounds['max']),axis=1)
  if not sel.any():raise ValueError('Authored moving-object crop contains no original scan vertices: '+moving['id'])
  bpy.ops.object.select_all(action='DESELECT');scan.select_set(True);bpy.context.view_layer.objects.active=scan;scan.data.vertices.foreach_set('select',sel);before=set(bpy.data.objects);bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.separate(type='SELECTED');bpy.ops.object.mode_set(mode='OBJECT');obj=next(o for o in set(bpy.data.objects)-before if o.type=='MESH');obj.name='Moving original scan '+moving['id'];obj.rotation_mode='QUATERNION'
  animate_object(obj,moving['id'],frames)
  obj['provenance']=moving['evidence']
 for proxy in spec.get('metadata',{}).get('proxy_parts',[]):
  obj=proxy_mesh(proxy);animate_object(obj,proxy['parent_moving_object_id'],frames)
 # hand-held props (hsi/held_props.py; HELD_PROPS=0 = off): rigid in the hand frame of every draft frame
 from hsi import held_props as HP
 for hp,L,F in HP.attached(folder):
  me=bpy.data.meshes.new('Held prop mesh | '+hp['id']);me.from_pydata(L.tolist(),[],F.tolist());me.update()
  ob=bpy.data.objects.new('Held prop | '+hp['id'],me);bpy.context.scene.collection.objects.link(ob);me.materials.append(material('Held prop | '+hp['id'],(.55,.42,.22)))
  ob['held_prop']=json.dumps(hp,sort_keys=True);Vw=data['vertices_world']
  for f in range(1,len(Vw)+1):ob.matrix_world=Matrix(HP.hand_frame(Vw[f-1],hp['hand']).tolist());ob.keyframe_insert('location',frame=f);ob.keyframe_insert('rotation_euler',frame=f)
 if spec.get('metadata',{}).get('contact_surface_assets_file'):
  from hsi.contact_surface_blender import add_assets
  asset_path=folder/spec['metadata']['contact_surface_assets_file']
  add_assets(json.loads(asset_path.read_text()),folder/'contact_surface_assets',frames)
 mesh=bpy.data.meshes.new('SMPL-X male mesh');mesh.from_pydata(v.tolist(),[],faces.tolist());mesh.update();body=bpy.data.objects.new('SMPL-X human',mesh);scene.collection.objects.link(body)
 for mat in [material('Skin',(.48,.25,.14)),material('Shirt',(.025,.20,.34)),material('Shorts',(.035,.045,.065))]:mesh.materials.append(mat)
 for p in mesh.polygons:
  c=v[np.array(p.vertices)].mean(0);p.use_smooth=True
  if -.43<c[1]<.16 and abs(c[0])<.34:p.material_index=1
  if -.79<c[1]<-.39 and abs(c[0])<.27:p.material_index=2
  if spec.get('metadata',{}).get('anatomical_clothing'):
   ids=np.array(p.vertices);p.material_index=0
   if c[1]>J[[1,2],1].mean() and weights[ids][:,[0,3,6,9,13,14,16,17]].sum(1).mean()>.4:p.material_index=1
   if J[[4,5],1].mean()*.5+J[[1,2],1].mean()*.5<c[1]<J[[1,2],1].mean()+.08 and abs(c[0])<.28:p.material_index=2
 arm=bpy.data.armatures.new('SMPL-X native skeleton');rig=bpy.data.objects.new('SMPL-X baked rig',arm);scene.collection.objects.link(rig);bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig;bpy.ops.object.mode_set(mode='EDIT')
 for i,name in enumerate(NAMES):
  bone=arm.edit_bones.new(name);bone.head=J[i];children=np.where(parents==i)[0];tail=J[children[0]] if len(children) else J[i]+[0,.025,0];bone.tail=tail if np.linalg.norm(tail-J[i])>.001 else J[i]+[0,.025,0]
  if i:bone.parent=arm.edit_bones[NAMES[parents[i]]]
 bpy.ops.object.mode_set(mode='OBJECT');rig.rotation_mode='QUATERNION';rig.show_in_front=True
 for i,name in enumerate(NAMES):
  group=body.vertex_groups.new(name=name)
  for index in np.flatnonzero(weights[:,i]>0):group.add([int(index)],float(weights[index,i]),'REPLACE')
 body.parent=rig;mod=body.modifiers.new('Native SMPL-X LBS','ARMATURE');mod.object=rig;mod.use_deform_preserve_volume=False;body.shape_key_add(name='Basis');rest=[np.array(arm.bones[n].matrix_local.to_3x3()) for n in NAMES];last={};lastroot=None
 for f in range(1,N+1):
  idx=f-1;R=Matrix(G[idx]);q=R.to_quaternion()
  if lastroot is not None and q.dot(lastroot)<0:q.negate()
  lastroot=q.copy();rig.rotation_quaternion=q;rig.location=Vector(roots[idx])-R@Vector(J[0]);rig.keyframe_insert('location',frame=f);rig.keyframe_insert('rotation_quaternion',frame=f)
  for i,name in enumerate(NAMES):
   b=rig.pose.bones[name];b.rotation_mode='QUATERNION';q=Matrix(rest[i].T@local[idx,i]@rest[i]).to_quaternion()
   if name in last and q.dot(last[name])<0:q.negate()
   last[name]=q.copy();b.rotation_quaternion=q;b.keyframe_insert('rotation_quaternion',frame=f)
  key=body.shape_key_add(name=f'Pose corrective {f:04d}');key.data.foreach_set('co',corrected[idx].ravel())
  for k,val in [(f-1,0),(f,1),(f+1,0)]:key.value=val;key.keyframe_insert('value',frame=k)
  key.value=0
  if f%40==0:print('BAKED',folder.name,f,flush=True)
 for e in spec['events']:scene.timeline_markers.new(e['action'],frame=e['frame'])
 for action in bpy.data.actions:
  for fc in action.fcurves:
   for key in fc.keyframe_points:key.interpolation='LINEAR'
 scene.frame_start=1;scene.frame_end=N;scene.render.fps=30
 # Validate Blender skinning at milestones and a uniformly sampled set.
 validation_frames=sorted(set([e['frame'] for e in spec['events']]+np.linspace(1,N,12).round().astype(int).tolist()));errors=[]
 for f in validation_frames:
  scene.frame_set(f);bpy.context.view_layer.update();evaluated=body.evaluated_get(bpy.context.evaluated_depsgraph_get());tmp=evaluated.to_mesh();vv=np.empty((len(tmp.vertices),3));tmp.vertices.foreach_get('co',vv.ravel());M=np.array(evaluated.matrix_world);vv=vv@M[:3,:3].T+M[:3,3];error=float(np.linalg.norm(vv-data['vertices_world'][f-1],axis=1).max());errors.append(dict(frame=f,max_mesh_error_m=error));evaluated.to_mesh_clear()
 assert max(r['max_mesh_error_m'] for r in errors)<1e-4,errors
 scene.render.engine='CYCLES';scene.cycles.samples=12;scene.cycles.use_denoising=True;scene.cycles.max_bounces=3;scene.render.use_persistent_data=True;scene.render.threads_mode='FIXED';scene.render.threads=1
 prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='CUDA';prefs.get_devices()
 for d in prefs.devices:d.use=d.type=='CUDA'
 scene.cycles.device='GPU' if any(d.type=='CUDA' for d in prefs.devices) else 'CPU'
 scene.render.image_settings.file_format='PNG';scene.render.resolution_x=1024;scene.render.resolution_y=768;scene.render.resolution_percentage=100;scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast';scene.view_settings.exposure=.35
 scene.world=bpy.data.worlds.new('Motion illumination');scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.55,.60,.68,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.7
 mid=np.mean(roots,axis=0)
 for name,off,power in [('Key',[2,1,3],500),('Fill',[-2,-1,2],350)]:
  d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=3;o=bpy.data.objects.new(name,d);scene.collection.objects.link(o);o.location=mid+off;aim(o,mid)
 allv=data['vertices_world'];scene.camera=reference
 reference.data.clip_start=.03
 (folder/'video_camera.json').write_text(json.dumps(dict(camera_to_world=[list(r) for r in reference.matrix_world],lens_mm=reference.data.lens,sensor_width_mm=reference.data.sensor_width,sensor_height_mm=reference.data.sensor_height,sensor_fit=reference.data.sensor_fit,shift_x=reference.data.shift_x,shift_y=reference.data.shift_y,resolution=[1024,768],view='fixed original reference'),indent=2))
 scene['method']=spec.get('method','Fresh authored contact trajectories and per-frame analytical IK');scene['limitations']=spec.get('metadata',{}).get('limitations','No whole-body collision optimization or physics. See anchors.json and motion_report.json. Orange bike wires are inferred support guides.')
 scene['inputs']=json.dumps(json.loads((folder/'inputs.json').read_text()));scene.frame_set(1);bpy.ops.wm.save_as_mainfile(filepath=str(folder/'output.blend'),compress=True)
 motion=json.loads((folder/'motion_report.json').read_text());validation=dict(frames=N,fps=30,smplx_joints=55,smplx_vertices=len(v),max_mesh_reconstruction_error_m=max(r['max_mesh_error_m'] for r in errors),sampled_mesh_checks=errors,max_authored_target_error_m=motion['max_target_error_m'],contact_max_error_m=motion['contact_max_error_m'],all_parameters_finite=bool(np.isfinite(local).all() and np.isfinite(allv).all()),collision_optimization=False,source_scene_preserved=True,inferred_supports=motion['inferred_supports'],moving_objects=spec.get('metadata',{}).get('moving_objects',[]),inferred_proxy_parts=spec.get('metadata',{}).get('proxy_parts',[]));(folder/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
 np.savez_compressed(folder/'baked_motion.npz',local_rotations=local,global_rotations=G,pelvis_world=roots,world_joints=data['world_joints'],fps=30,parents=parents,joint_names=np.array(NAMES),betas=np.zeros(10))
 print('BUILT',folder.name,'mesh error',validation['max_mesh_reconstruction_error_m'],flush=True)
def render(folder,preview):
 bpy.ops.wm.open_mainfile(filepath=str(folder/'output.blend'));s=bpy.context.scene;spec=json.loads((folder/'motion_spec.json').read_text());output=folder/('previews' if preview else 'frames');output.mkdir(exist_ok=True)
 if preview:s.render.engine='CYCLES'
 if not preview:
  # Studio rasterization makes the full sequence practical while preserving
  # the original scan's vertex colors. Cycles is retained for pose previews.
  body=bpy.data.objects['SMPL-X human'];mesh=body.data;attr=mesh.color_attributes.get('Motion clothing colors') or mesh.color_attributes.new(name='Motion clothing colors',type='FLOAT_COLOR',domain='CORNER');colors=np.empty((len(mesh.loops),4),np.float32)
  for poly in mesh.polygons:
   color=body.data.materials[poly.material_index].diffuse_color
   for li in poly.loop_indices:colors[li]=color
  attr.data.foreach_set('color',colors.ravel());mesh.color_attributes.active_color=attr
  s.render.engine='BLENDER_WORKBENCH';s.display.shading.light='STUDIO';s.display.shading.studio_light='paint.sl';s.display.shading.color_type='VERTEX';s.display.shading.show_shadows=False;s.display.shading.show_cavity=True;s.display.shading.cavity_type='BOTH';s.display.shading.curvature_ridge_factor=1.2;s.display.shading.curvature_valley_factor=1.0;s.display.render_aa='8';s.display.shading.background_type='WORLD';s.world.color=(.55,.6,.65);s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=0;s['video_renderer']='Blender Workbench studio, vertex colors, 8x AA; Cycles milestone previews supplied separately.'
  bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(folder/'output.blend'),compress=True)
 if preview:
  events=spec['events'];indices=np.linspace(0,len(events)-1,min(6,len(events))).round().astype(int);frames=sorted(set([events[i]['frame'] for i in indices]+[spec['frames']]))
  extras={'exercise_bike':[160,175],'treadmill':[112,184],'roman_chair':[180,230],'pull_up':[124,148],'washing_hand':[118]}
  frames=sorted(set(frames+extras.get(folder.name,[])))
 else:frames=range(1,s.frame_end+1)
 for f in frames:
  path=output/f'frame_{f:04d}.png'
  if path.exists():continue
  s.frame_set(f);s.render.filepath=str(path);bpy.ops.render.render(write_still=True);print('RENDERED',folder.name,f,flush=True)
 print('DONE',folder.name,'preview' if preview else 'render',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--example-dir',type=Path,required=True);p.add_argument('--stage',choices=['build','preview','render'],required=True);a=p.parse_args();assert hsi_paths.on_compute();folder=a.example_dir.resolve()
 if a.stage=='build':build(folder)
 else:render(folder,a.stage=='preview')
 sys.stdout.flush();os._exit(0)
