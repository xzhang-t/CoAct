"""World-space body meshes of a decoded motion and their PLY / GLB exports (used by gvhmr_step5_scene.py)."""
import hsi_paths

import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCANNETPP_BASE = hsi_paths.SCANNETPP + '/'




def _body_color_for_frame(i: int, total: int, n_verts: int) -> np.ndarray:
    """Red → blue gradient over time. Matches the convention used by
    `human2scene.py` (legacy) and `optimize_motion.py`."""
    a = i / max(total - 1, 1)
    rgb = np.array([255 * (1 - a), 80, 255 * a, 255], dtype=np.uint8)
    return np.tile(rgb, (n_verts, 1))


def _build_body_meshes(verts_world: np.ndarray, faces: np.ndarray) -> list:
    """One trimesh.Trimesh per frame, coloured red → blue along time."""
    L, V, _ = verts_world.shape
    bodies = []
    for i in tqdm(range(L), desc='build bodies'):
        bodies.append(trimesh.Trimesh(
            vertices=verts_world[i],
            faces=faces,
            vertex_colors=_body_color_for_frame(i, L, V),
            process=False,
        ))
    return bodies


def _export_fused_ply(scene_mesh, body_meshes, out_path: Path) -> None:
    """Concatenate scene + every body frame into one PLY (all geometry in a
    single mesh — bodies are not separately toggleable). Mirrors the layout
    `human2scene.py` produced."""
    combined = trimesh.util.concatenate([scene_mesh] + body_meshes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.export(out_path)
    print(f"[ply]    {out_path}  "
          f"({len(combined.vertices)} verts, scene + {len(body_meshes)} body frames)")


def _export_glb(scene_mesh, body_meshes, out_path: Path) -> None:
    """Build a GLB with one named node per body frame + a scene node. A glTF
    viewer (Blender, gltf-viewer.donmccurdy.com, Three.js) can then toggle
    each body independently."""
    s = trimesh.Scene()
    s.add_geometry(scene_mesh, geom_name="scene", node_name="scene")
    for i, body in enumerate(body_meshes):
        name = f"frame_{i:04d}"
        s.add_geometry(body, geom_name=name, node_name=name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s.export(out_path, file_type="glb")
    print(f"[glb]    {out_path}  "
          f"({1 + len(body_meshes)} nodes: scene + {len(body_meshes)} body frames)")




