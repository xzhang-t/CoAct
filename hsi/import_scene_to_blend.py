"""Import scan meshes into a .blend, with their vertex colours actually visible.

A ScanNet++ scan carries its texture as a PLY vertex-colour attribute. Blender
imports that attribute but shows nothing without a material that reads it, so the
file opens flat grey. Each object here gets a Principled BSDF whose Base Color is
driven by a Color Attribute node.

Runs headless through the `bpy` module (no Blender binary needed):

    $HSI_PY_BLENDER import_scene_to_blend.py \\
        --ply <scan.ply> [--ply <focus_region.ply> ...] --output scene.blend \\
        [--camera mv_setup/camera.npz --intrinsics <intr.json>]

`--camera` adds the pipeline's camera as a real Blender camera: the npz holds
T_cam2world in OpenCV convention (x right, y DOWN, z forward) while Blender uses
x right, y UP, z BACKWARD, so the rotation is flipped on y and z.
"""
from __future__ import annotations


import bpy






def vertex_color_material(obj, name):
    """Principled BSDF whose Base Color comes from the mesh's colour attribute."""
    me = obj.data
    attrs = [a.name for a in me.color_attributes] if hasattr(me, "color_attributes") else []
    mat = bpy.data.materials.new(f"{name}_vcol")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None and attrs:
        node = nt.nodes.new("ShaderNodeVertexColor")
        node.layer_name = attrs[0]
        node.location = (bsdf.location.x - 300, bsdf.location.y)
        nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.9
    me.materials.clear()
    me.materials.append(mat)
    return attrs






