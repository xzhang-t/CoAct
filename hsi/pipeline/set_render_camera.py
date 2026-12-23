"""Copy a scene .blend with its render camera moved to a new pose.
    blender-python set_render_camera.py <in.blend> <out.blend> <T_cam2world_opencv.json>
Only the pose changes; lens, sensor and resolution stay those of the original reference camera.
"""
import json, sys
import bpy, mathutils
src, dst, pose = sys.argv[-3:]
bpy.ops.wm.open_mainfile(filepath=src)
spec = json.load(open(pose))  # 4x4 T_cam2world (OpenCV) or {"T": ..., "lens_mm": ...}
M = spec['T'] if isinstance(spec, dict) else spec
T = mathutils.Matrix(M) @ mathutils.Matrix.Diagonal((1, -1, -1, 1))  # OpenCV -> Blender camera axes
bpy.context.scene.camera.matrix_world = T
if isinstance(spec, dict) and spec.get('lens_mm'): bpy.context.scene.camera.data.lens = float(spec['lens_mm'])
bpy.ops.wm.save_as_mainfile(filepath=dst)
print('CAMERA_SET', dst)
