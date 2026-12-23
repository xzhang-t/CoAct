"""Load scannetpp scene segmentation and run name → world-point queries.

ScanNet++ ships per-vertex semantic segmentation for every scene under
`<scene_dir>/scans/`:
  segments.json         - per-vertex segment IDs (one int per mesh vertex)
  segments_anno.json    - segment-group → label mapping (sofa, sink, ...)
  mesh_aligned_0.05.ply - the labeled mesh (vertex order matches segments.json)

This module replaces the bbox + raycast target-resolution that
`optimize_motion._resolve_scene_target` / `_nearest_point_on_object` use today
with a direct vertex-filter lookup against the segmentation labels.

Three functions are exposed:

- `load_scene_segmentation(scene_dir)` → {label: vertex_indices_array}
- `match_label(query, label_dict)` → matched label (fuzzy match) or None
- `nearest_point_on_label(body_part_world, label, mesh_vertices, label_dict)`
  → 3D world point on the named object's surface closest to the body part

Env-agnostic: only depends on json + pathlib + numpy.
"""

from __future__ import annotations

from pathlib import Path









def labeled_mesh_path(scene_dir: Path) -> Path:
    """Return the path to the mesh whose vertex order matches the segmentation
    files. ScanNet++ uses `scans/mesh_aligned_0.05.ply`."""
    return Path(scene_dir) / "scans" / "mesh_aligned_0.05.ply"