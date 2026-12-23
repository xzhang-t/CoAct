"""Shared Blender consumer for inferred draft contact surfaces."""
import json
import numpy as np
import bpy
from mathutils import Matrix
from hsi.contact_surface_assets import box_mesh, matrix_at, export_assets, write


def add_assets(manifest, output_folder, frame_specs=None):
    export_assets(manifest,output_folder,frame_specs)
    collection=bpy.data.collections.new('Inferred contact surfaces | separate from original scan')
    bpy.context.scene.collection.children.link(collection)
    objects=[];n=len(frame_specs) if frame_specs is not None else manifest['preview_frames']
    for part in manifest['parts']:
        v,f=box_mesh(part);mesh=bpy.data.meshes.new(part['id']);mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update()
        obj=bpy.data.objects.new('Inferred contact | '+part['id'],mesh);collection.objects.link(obj)
        mat=bpy.data.materials.new(part['id']+' | inferred');mat.diffuse_color=(.04,.65,.72,1);mat.use_nodes=True
        bs=mat.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=mat.diffuse_color;bs.inputs['Roughness'].default_value=.65
        mesh.materials.append(mat);obj['geometry_status']='inferred';obj['surface_asset_id']=part['id'];obj['definition']=json.dumps(part)
        obj.rotation_mode='QUATERNION'
        for frame in range(1,n+1):
            transforms=frame_specs[frame-1].get('object_transforms',{}) if frame_specs is not None else None
            obj.matrix_world=Matrix(matrix_at(part,frame,transforms).tolist())
            obj.keyframe_insert('location',frame=frame);obj.keyframe_insert('rotation_quaternion',frame=frame)
        objects.append(obj)
    for obj in objects:
        for fc in obj.animation_data.action.fcurves:
            for key in fc.keyframe_points:key.interpolation='LINEAR'
    errors=[]
    for frame in sorted(set([1,n//4+1,n//2+1,n])):
        bpy.context.scene.frame_set(frame);bpy.context.view_layer.update()
        transforms=frame_specs[frame-1].get('object_transforms',{}) if frame_specs is not None else None
        for part,obj in zip(manifest['parts'],objects):
            v,_=box_mesh(part);T=matrix_at(part,frame,transforms);M=np.asarray(obj.matrix_world)
            error=float(np.max(np.linalg.norm((v@M[:3,:3].T+M[:3,3])-(v@T[:3,:3].T+T[:3,3]),axis=1)))
            errors.append(dict(frame=frame,part=part['id'],max_mesh_error_m=error));assert error<1e-5
    write(output_folder/'blender_validation.json',dict(passed=True,checks=errors,live_constraints=0))
    return objects
