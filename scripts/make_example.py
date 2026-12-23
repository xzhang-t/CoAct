"""Create an input example from a ScanNet++ DSLR photo.

    python scripts/make_example.py --name climb_bunk --scene <scene id> --image DSC01234.JPG --action "The person climbs ..."
      -> examples/<name>/{<image>, scene_info.json, motion_prompt.txt}
Uses the aligned mesh (metres, Z up), the COLMAP pose of the photo and the undistorted intrinsics. Poses in transforms*.json live in
another frame than the mesh, so only the intrinsics are taken from that file.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hsi_paths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--scene', required=True, help='ScanNet++ scene id')
    p.add_argument('--image', required=True, help='file name in dslr/resized_undistorted_images')
    p.add_argument('--action', required=True, help='one sentence: what the person does, with which object')
    a = p.parse_args()
    scene = Path(hsi_paths.SCANNETPP) / a.scene
    mesh, colmap = scene / 'scans/mesh_aligned_0.05.ply', scene / 'dslr/colmap/images.txt'
    image = scene / 'dslr/resized_undistorted_images' / a.image
    transforms = scene / 'dslr/nerfstudio/transforms_undistorted.json'
    for f in (mesh, colmap, image, transforms):
        if not f.exists():
            raise SystemExit(f'missing: {f}')
    if not any(line.strip().endswith(' ' + a.image) for line in colmap.read_text().splitlines()):
        raise SystemExit(f'{a.image} has no COLMAP pose')
    t = json.loads(transforms.read_text())
    out = Path(hsi_paths.EXAMPLES) / a.name
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(image, out / a.image)
    info = dict(scene=a.scene, image=dict(name=a.image), intrinsics={k: t[k] for k in ('fl_x', 'fl_y', 'cx', 'cy', 'w', 'h')},
                paths=dict(mesh=dict(path=str(mesh)), colmap_images=dict(path=str(colmap))))
    (out / 'scene_info.json').write_text(json.dumps(info, indent=2) + '\n')
    (out / 'motion_prompt.txt').write_text(a.action.strip() + '\n')
    print(out)


if __name__ == '__main__':
    main()
