#!/usr/bin/env python3
"""GVHMR workflow — Step 5: place the GVHMR result back into the 3D scene using
the GROUND-TRUTH camera, with NO floor snapping.

Steps 1-2 already gave GVHMR the GT *intrinsics* (`f_mm`), so its
`smpl_params_incam` live in a camera whose FOV matches the real one. This step
adds the GT *extrinsics* — the scannetpp DSLR pose of the scene frame — and maps
the bodies straight into the scan's world frame:

    verts_world = verts_cam @ T_cam2world[:3,:3].T + T_cam2world[:3,3]

`T_cam2world` composes the nerfstudio pose with the json-world -> mesh-world
correction (see `human2scene.decode_motion`).

**`--snap_floor off` is the default here, on purpose.** The usual `global` snap
slides the whole trajectory in Z until the lowest vertex meets the scene floor,
which HIDES how well the GT camera actually placed the body. With snapping off
the placement is the camera's alone, so the reported floor gap is a real
measurement: it is the monocular along-ray depth error that GT intrinsics cannot
fix, and it is exactly what the downstream contact grounding
(`optimize_frame_pose.py`) exists to remove.
A large gap here is a finding, not a failure of this step.

Outputs (under ``<gvhmr_dir>/scene/`` by default):
    motion_decoded.npz    verts_world + SMPL params + T_cam2world (+ scene_mesh_path)
    human_in_scene.ply    scene mesh fused with every body frame (red->blue over time)
    human_in_scene.glb    same, one node per frame so a viewer can toggle bodies
    scene_placement.json  the floor-gap diagnostic + provenance

Usage
-----
    GV=$HSI_PY_GVHMR
    $GV align3d/gvhmr_step5_scene.py \
        --gvhmr_dir   results/<scene>/.../gvhmr_diff_masked1 \
        --scene_id    120acffd90 \
        --scene_image f7226bb3_DSC00241_f12.JPG      # crop suffix is stripped

`--scene_image` pins the camera POSE, so a `crop_focal.py` crop is fine: cropping
changes intrinsics only, never the pose, and the `_f<N>` suffix is stripped
before the transforms lookup. Run in the `gvhmr` env.

astra inputs (gvhmr_workflow_astra.py): pass `--camera_json <keyframe_dir>/camera.json`
plus `--scene_mesh`. The render camera's pose is exact and already in the mesh
frame, so no scannetpp lookup happens and --scene_id/--scene_image are not needed.
"""
import hsi_paths
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CROP_SUFFIX = re.compile(r'_f\d+$')
SCANNETPP_BASE = hsi_paths.SCANNETPP + '/'


def canonical_frame_name(scene_image: str) -> str:
    """`.../f7226bb3_DSC00241_f12.JPG` -> `f7226bb3_DSC00241.JPG`.

    Accepts a full path or a bare name, with or without the extension, and
    strips a crop_focal.py `_f<N>` suffix — that suffix names a re-cropped
    FOV, not a different shot, so the pose key is the uncropped frame.
    """
    stem = Path(scene_image).stem
    return CROP_SUFFIX.sub('', stem) + '.JPG'


def floor_gap_stats(verts_world, scene_mesh):
    """Per-frame signed distance from the lowest body vertex to the LOCAL scene
    floor under that frame's footprint. Positive = body floating above it."""
    from human2scene import _foot_xy_per_frame, _make_local_floor_fn
    scene_verts = np.asarray(scene_mesh.vertices)
    foot_xy = _foot_xy_per_frame(verts_world)
    local_floor = _make_local_floor_fn(scene_verts)
    gaps = np.array([
        float(verts_world[i, :, 2].min()) - float(local_floor(foot_xy[i]))
        for i in range(verts_world.shape[0])
    ])
    return dict(
        floor_gap_min_m=float(gaps.min()),
        floor_gap_median_m=float(np.median(gaps)),
        floor_gap_max_m=float(gaps.max()),
        floor_gap_mean_abs_m=float(np.abs(gaps).mean()),
        n_frames=int(len(gaps)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gvhmr_dir', required=True, type=Path,
                   help='GVHMR out_dir holding hmr4d_results.pt (the PASSING one).')
    p.add_argument('--scene_id', default=None,
                   help='scannetpp scene id, e.g. 120acffd90 (required without --camera_json).')
    p.add_argument('--scene_image', default=None,
                   help='Scene DSLR frame that pins the camera pose. Path or bare '
                        'name; a crop_focal.py `_f<N>` suffix is stripped '
                        '(required without --camera_json).')
    p.add_argument('--camera_json', default=None,
                   help='astra camera.json (fixed render camera): its OpenCV pose is used '
                        'verbatim as T_cam2world. Needs --scene_mesh.')
    p.add_argument('--scene_mesh', default=None,
                   help='Scene mesh override. Default '
                        '<SCANNETPP_BASE>/<scene_id>/scans/mesh_aligned_0.05.ply; '
                        'some scenes ship no release scans/ dir and scene_info.json '
                        'records a raw-capture mesh instead.')
    p.add_argument('--out_dir', default=None, type=Path,
                   help='Where to write (default <gvhmr_dir>/scene).')
    p.add_argument('--snap_floor', choices=['off', 'global', 'per_frame'], default='off',
                   help="Default 'off': placement by the GT camera alone, so the "
                        "reported floor gap is meaningful. 'global' hides it.")
    p.add_argument('--no_ply', action='store_true')
    p.add_argument('--no_glb', action='store_true')
    a = p.parse_args()

    pt = a.gvhmr_dir / 'hmr4d_results.pt'
    assert pt.is_file(), f'no GVHMR result at {pt}'
    out_dir = (a.out_dir or a.gvhmr_dir / 'scene').resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    T_explicit, frame, cam_rec = None, None, None
    if a.camera_json:
        if not a.scene_mesh:
            raise SystemExit('--camera_json needs --scene_mesh (the camera does not name the scan)')
        from gvhmr_astra_camera import load_camera
        cam_rec = load_camera(a.camera_json)
        T_explicit = np.asarray(cam_rec['T_cam2world'], dtype=np.float64)
        print(f'[step 5] camera={a.camera_json}  (astra render camera, OpenCV cam -> mesh world)  '
              f'snap_floor={a.snap_floor}')
    else:
        if not (a.scene_id and a.scene_image):
            raise SystemExit('pass --scene_id + --scene_image (scannetpp pose) or --camera_json')
        frame = canonical_frame_name(a.scene_image)
        print(f'[step 5] scene={a.scene_id}  camera frame={frame}  snap_floor={a.snap_floor}')

    # imported here: human2scene chdir's / loads torch+smplx at import time
    from human2scene import decode_motion
    from cache_motion import _build_body_meshes, _export_fused_ply, _export_glb

    motion = decode_motion(None, str(out_dir), snap_floor=a.snap_floor,
                           pt_path=str(pt), scene_id=a.scene_id, image_name=frame,
                           scene_mesh_path=a.scene_mesh, T_cam2world=T_explicit)
    verts_world = motion['verts_world']
    faces = np.asarray(motion['faces'], dtype=np.int32)
    scene_mesh = motion['scene_mesh']
    smpl = motion['smpl_params_incam']
    T_cam2world = motion['T_cam2world']

    stats = floor_gap_stats(verts_world, scene_mesh)
    print(f"[step 5] floor gap (lowest vertex vs local floor under the feet): "
          f"median {stats['floor_gap_median_m'] * 100:+.1f} cm  "
          f"[min {stats['floor_gap_min_m'] * 100:+.1f}, "
          f"max {stats['floor_gap_max_m'] * 100:+.1f}]")
    if a.snap_floor == 'off':
        print("[step 5] (snap off — this gap is the GT camera's raw placement error; "
              "contact grounding is what removes it)")

    scene_mesh_path = a.scene_mesh or os.path.join(
        SCANNETPP_BASE, a.scene_id, 'scans/mesh_aligned_0.05.ply')
    to_np = lambda t: t.detach().cpu().numpy().astype(np.float32)
    npz = out_dir / 'motion_decoded.npz'
    np.savez_compressed(
        npz,
        verts_world=verts_world.astype(np.float32),
        faces=faces,
        scene_mesh_path=np.array(scene_mesh_path),
        body_pose=to_np(smpl['body_pose']),
        betas=to_np(smpl['betas']),
        global_orient=to_np(smpl['global_orient']),
        transl=to_np(smpl['transl']),
        T_cam2world=T_cam2world.astype(np.float32),
    )
    print(f'[step 5] wrote {npz}  verts={verts_world.shape}')

    record = dict(gvhmr_dir=str(a.gvhmr_dir.resolve()), scene_id=a.scene_id,
                  camera_frame=frame, scene_image_arg=a.scene_image,
                  camera_json=(str(Path(a.camera_json).resolve()) if a.camera_json else None),
                  camera_origin=(cam_rec['origin'] if cam_rec else
                                 f'scannetpp DSLR pose of {frame} ({a.scene_id})'),
                  snap_floor=a.snap_floor, scene_mesh_path=scene_mesh_path,
                  T_cam2world=T_cam2world.tolist(), **stats)
    (out_dir / 'scene_placement.json').write_text(json.dumps(record, indent=2))

    if not (a.no_ply and a.no_glb):
        bodies = _build_body_meshes(verts_world, faces)
        if not a.no_ply:
            _export_fused_ply(scene_mesh, bodies, out_dir / 'human_in_scene.ply')
        if not a.no_glb:
            _export_glb(scene_mesh, bodies, out_dir / 'human_in_scene.glb')

    print(f'[step 5 done] {out_dir}')


if __name__ == '__main__':
    main()
