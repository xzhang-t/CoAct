"""Reference camera of an example as a Blender camera (used by prepare_direct_pose_scene.py)."""
import json, re
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Quaternion


def camera_for(ex,info):
    if info.get('reference_camera'):
        # an explicit posed camera (intrinsics + Blender camera-to-world matrix) instead of a COLMAP image
        rc=json.loads(Path(info['reference_camera']).read_text());intr=rc['intrinsics'];T=np.array(rc['blender_camera_matrix_world'],float)
        cam=bpy.data.objects.new('Targets_reference_camera',bpy.data.cameras.new('Targets_reference_camera'))
        bpy.context.scene.collection.objects.link(cam);cam.matrix_world=Matrix(T.tolist())
        w,h=intr['w'],intr['h'];fx,fy=intr['fl_x'],intr['fl_y']
        cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=fx*36/w
        cam.data.shift_x=(w/2-intr['cx'])/w;cam.data.shift_y=(intr['cy']-h/2)*fx/fy/w
        s=bpy.context.scene;s.camera=cam;s.render.resolution_x=w;s.render.resolution_y=h;s.render.pixel_aspect_x=s.render.pixel_aspect_y=1
        return cam,dict(image=str(ex/info['image']['name']),intrinsics=intr,blender_camera_matrix_world=T.tolist(),pose_source=info['reference_camera'],pose_image=info['image']['name'],intrinsics_source=info['reference_camera'])
    name=info['image']['name']
    base=re.sub(r'_f\d+(?=\.)','',name)
    intrfile=ex/(Path(name).stem+'_intrinsics.json')
    intr=json.loads(intrfile.read_text()) if intrfile.exists() else info['intrinsics']
    lines=Path(info['paths']['colmap_images']['path']).read_text().splitlines()
    row=next(line.split() for line in lines if line.strip().endswith(' '+base))
    R=np.array(Quaternion(tuple(map(float,row[1:5]))).to_matrix());t=np.array(list(map(float,row[5:8])))
    T=np.eye(4);T[:3,:3]=R.T;T[:3,3]=-R.T@t;T[:3,1:3]*=-1
    cam=bpy.data.objects.new('Targets_reference_camera',bpy.data.cameras.new('Targets_reference_camera'))
    bpy.context.scene.collection.objects.link(cam);cam.matrix_world=Matrix(T.tolist())
    w,h=intr['w'],intr['h'];fx,fy=intr['fl_x'],intr['fl_y']
    cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=fx*36/w
    cam.data.shift_x=(w/2-intr['cx'])/w;cam.data.shift_y=(intr['cy']-h/2)*fx/fy/w
    s=bpy.context.scene;s.camera=cam;s.render.resolution_x=w;s.render.resolution_y=h
    # Blender clamps each pixel-aspect component to >= 1; preserve their ratio.
    s.render.pixel_aspect_x=max(1,fy/fx);s.render.pixel_aspect_y=max(1,fx/fy)
    return cam,dict(image=str(ex/name),intrinsics=intr,blender_camera_matrix_world=T.tolist(),pose_source=info['paths']['colmap_images']['path'],pose_image=base,intrinsics_source=str(intrfile) if intrfile.exists() else str(ex/'scene_info.json'))
