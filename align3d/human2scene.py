"""Compose GVHMR-predicted SMPL bodies into a scannetpp scene.

Provides `decode_motion` — the shared GVHMR-output → world-frame SMPL bodies
helper used by `cache_motion.py`.

`cache_motion.py` now writes BOTH the .npz cache AND the fused PLY/GLB in a
single run, so this script's standalone `main` is DEPRECATED. Use:

    python align3d/cache_motion.py \\
        --scene_img <...>.JPG \\
        --output_path <run dir>

The legacy `python align3d/human2scene.py ...` invocation still works for
back-compat, but it just delegates to cache_motion's exporter.
"""
import hsi_paths
import os
import json
import sys
import numpy as np
import torch
import trimesh

GVHMR_ROOT = hsi_paths.GVHMR
sys.path.insert(0, GVHMR_ROOT)

from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.net_utils import to_cuda


SCANNETPP_BASE = hsi_paths.SCANNETPP + '/'




# ------------------------------- camera pose -------------------------------
def get_transform_matrix(transforms_json_path, image_name):
    """Look up a frame's transform_matrix by file basename.

    Searches both `frames` and `test_frames` (scannetpp splits its frames between them).
    Returns a (4, 4) numpy array (camera-to-world in nerfstudio's OpenGL convention:
    +X right, +Y up, -Z forward).
    """
    with open(transforms_json_path) as f:
        meta = json.load(f)
    for frame in meta.get('frames', []) + meta.get('test_frames', []):
        if os.path.basename(frame['file_path']) == image_name:
            return np.array(frame['transform_matrix'], dtype=np.float32)
    raise KeyError(f"{image_name} not found in {transforms_json_path}")


def _foot_xy_per_frame(verts_world, k=30):
    """(L, 2) foot-centre XY per frame, from the lowest-`k` vertices of each
    frame (the part of the body actually near the ground)."""
    out = []
    for v in verts_world:
        idx = np.argsort(v[:, 2])[:k]
        out.append(v[idx, :2].mean(axis=0))
    return np.stack(out)


def _make_local_floor_fn(scene_verts, radius=0.30, pct=5.0):
    """Return a fn xy -> local floor Z: the `pct`-percentile scene-mesh Z within
    `radius` m of `xy`. A low percentile (not the raw min) rejects stray
    sub-floor vertices; the radius grows if too few scene points are nearby, and
    falls back to the global min only when the footprint is off the mesh.

    This replaces the old `scene_verts[:, 2].min` floor, which used a single
    global-minimum vertex (often a low outlier metres away from the person) and
    so sank the body wherever the local floor was higher than that global min."""
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(scene_verts[:, :2])

        def local_floor(xy):
            for r in (radius, radius * 2, radius * 4):
                idx = tree.query_ball_point(xy, r)
                if len(idx) >= 50:
                    return float(np.percentile(scene_verts[idx, 2], pct))
            return float(scene_verts[:, 2].min())
    except Exception:
        def local_floor(xy):
            dxy = np.linalg.norm(scene_verts[:, :2] - np.asarray(xy), axis=1)
            for r in (radius, radius * 2, radius * 4):
                near = scene_verts[dxy < r, 2]
                if near.size >= 50:
                    return float(np.percentile(near, pct))
            return float(scene_verts[:, 2].min())
    return local_floor


def decode_motion(scene_img_path, output_path, snap_floor='global', pt_path=None,
                  scene_id=None, image_name=None, scene_mesh_path=None, T_cam2world=None):
    """Decode GVHMR results into per-frame SMPL body vertices in scene-world coords.

    Returns a dict with:
        scene_mesh:        trimesh.Trimesh of the static scan.
        verts_world:       ndarray (L, V_smpl, 3) of body vertices per frame in scene world frame.
        faces:             ndarray (F, 3) SMPL face indices.
        smpl_params_incam: dict of cpu torch tensors (body_pose, betas, global_orient, transl)
                           — the raw SMPLX/SMPL params GVHMR predicts, in the OpenCV camera frame.
        T_cam2world:       ndarray (4, 4) transforming OpenCV-cam points to scene-mesh world frame.
                           Pass `T_cam2world=` to supply it directly (an exact render camera in
                           the mesh frame, e.g. an astra camera.json) and skip the scannetpp lookup.
                           With snap_floor='off' this is the pure GT-camera placement.
                           Includes the `snap_floor='global'` Z shift, so re-evaluating SMPL with
                           `verts_world = verts_cam @ T_cam2world[:3, :3].T + T_cam2world[:3, 3]`
                           matches the returned `verts_world` exactly.
    """
    scene_img_path = os.path.abspath(scene_img_path) if scene_img_path else None
    output_path = os.path.abspath(output_path)

    # `scene_id` / `image_name` override the path-sniffing defaults below. The
    # sniffing only works for the agent_refine layout
    # (<anywhere>/<scene_id>/<FRAME>.JPG); it silently picks the wrong scene when
    # the parent dir is named for the action (experiments/<run>/treadmill/...),
    # and the wrong frame when the image is a crop_focal.py crop (`*_f12.JPG` is
    # not a key in transforms_undistorted.json). Pass them explicitly instead.
    explicit_T = T_cam2world is not None
    if explicit_T and scene_mesh_path is None and scene_id is None:
        raise ValueError('decode_motion: an explicit T_cam2world needs scene_mesh_path '
                         '(or scene_id for the default scannetpp mesh)')
    scene_name = scene_id or (None if (explicit_T and scene_img_path is None)
                              else os.path.basename(os.path.dirname(scene_img_path)))
    transform_dir = (None if scene_name is None else os.path.join(
        SCANNETPP_BASE, scene_name, 'dslr/nerfstudio/transforms_undistorted.json'))
    img_name = image_name or (None if scene_img_path is None else os.path.basename(scene_img_path))
    # Not every scene has the release `scans/` dir (252652d5ba ships only a raw
    # capture mesh). scene_info.json records the real path — pass it in.
    scene_mesh_path = scene_mesh_path or os.path.join(
        SCANNETPP_BASE, scene_name, 'scans/mesh_aligned_0.05.ply')

    # Default GVHMR result location; override with pt_path for a non-default run
    # dir (e.g. a gvhmr_flf/ run alongside the original gvhmr/).
    hmr4d_path = (os.path.abspath(pt_path) if pt_path
                  else os.path.join(output_path, '3d/gvhmr/hmr4d_results.pt'))

    if scene_img_path is not None:
        assert os.path.isfile(scene_img_path), f'Missing scene image: {scene_img_path}'
    if not explicit_T:
        assert os.path.isfile(transform_dir), f'Missing transforms: {transform_dir}'
    assert os.path.isfile(scene_mesh_path), f'Missing scene mesh: {scene_mesh_path}'
    assert os.path.isfile(hmr4d_path), f'Missing GVHMR result: {hmr4d_path}'

    if explicit_T:
        # Already OpenCV camera -> scene-mesh world (e.g. astra camera.json, whose
        # world IS the mesh frame). Copy: snap_floor='global' edits it in place.
        T_cam2world = np.array(T_cam2world, dtype=np.float64).copy()
        assert T_cam2world.shape == (4, 4), f'T_cam2world must be 4x4, got {T_cam2world.shape}'
        print('[camera] explicit T_cam2world (render camera, mesh frame) — no scannetpp lookup')
    else:
        # Compose three things so the result maps OpenCV-camera points (GVHMR's
        # smpl_params_incam) directly into the scan-mesh world frame:
        #   T_final = M_world @ T_cam2world(json) @ M_cam
        # M_cam   : OpenGL camera -> OpenCV camera (flip Y and Z columns)
        # M_world : transforms.json world -> mesh world. ScanNet++ ships the mesh
        #           in a frame that differs from the nerfstudio JSON by
        #           (mesh_X, mesh_Y, mesh_Z) = (json_Y, json_X, -json_Z).
        T_cam2world = get_transform_matrix(transform_dir, img_name)
        T_cam2world[0:3, 1:3] *= -1                                   # M_cam (column flip)
        T_cam2world[2, :] *= -1                                       # M_world part 1: negate Z row
        T_cam2world = T_cam2world[np.array([1, 0, 2, 3]), :]          # M_world part 2: swap X/Y rows

    # ------------------------------- SMPL bodies -------------------------------
    print(f'[load] {hmr4d_path}')
    pred = torch.load(hmr4d_path, map_location='cpu', weights_only=False)
    smplx = make_smplx('supermotion').cuda()
    smplx2smpl = torch.load(os.path.join(GVHMR_ROOT, 'hmr4d/utils/body_model/smplx2smpl_sparse.pt')).cuda()
    faces_smpl = make_smplx('smpl').faces

    with torch.no_grad():
        out = smplx(**to_cuda(pred['smpl_params_incam']))
    verts_cam = torch.stack([smplx2smpl @ v for v in out.vertices]).cpu().numpy()  # (L, 6890, 3) OpenCV cam
    L = verts_cam.shape[0]
    print(f'[smpl] {L} frames, {verts_cam.shape[1]} verts, {len(faces_smpl)} faces')

    R, t = T_cam2world[:3, :3], T_cam2world[:3, 3]
    verts_world = verts_cam @ R.T + t  # (L, V, 3)

    print(f'[load] {scene_mesh_path}')
    scene_mesh = trimesh.load(scene_mesh_path, process=False)

    if snap_floor != 'off':
        
        
        scene_verts = np.asarray(scene_mesh.vertices)
        foot_xy = _foot_xy_per_frame(verts_world)          # (L, 2)
        local_floor = _make_local_floor_fn(scene_verts)
        global_min = float(scene_verts[:, 2].min())
        if snap_floor == 'global':
            # Reference floor = median of the per-frame local floor under the
            # feet (robust to the person crossing regions of differing floor
            # height). Single global shift so the trajectory stays rigid.
            per_frame_floor = np.array([local_floor(foot_xy[i]) for i in range(L)])
            floor_z = float(np.median(per_frame_floor))
            shift = floor_z - float(verts_world[:, :, 2].min())
            verts_world[:, :, 2] += shift
            # Bake the world-frame Z shift into T_cam2world so a downstream
            # re-evaluation of SMPL (e.g. optimize_motion.py) reproduces the
            # same verts_world without an extra snap step.
            T_cam2world[2, 3] += shift
            print(f'[snap_floor=global] local floor under footprint={floor_z:.3f} '
                  f'(global-min was {global_min:.3f}); shifted body Z by {shift:+.3f} m; '
                  f'baked into T_cam2world')
        else:  # per_frame
            for i in range(L):
                fz = local_floor(foot_xy[i])
                verts_world[i, :, 2] += (fz - float(verts_world[i, :, 2].min()))
            print(f'[snap_floor=per_frame] each frame snapped to its LOCAL scene '
                  f'floor under the feet (global-min was {global_min:.3f}; '
                  f'not baked into T_cam2world)')

    return {
        'scene_mesh': scene_mesh,
        'verts_world': verts_world,
        'faces': faces_smpl,
        'smpl_params_incam': pred['smpl_params_incam'],
        'T_cam2world': T_cam2world,
    }




