"""Unsimplified scene crop for optimization.

Every original triangle of the example's official mesh (scene_info paths.mesh) inside a
box is kept. Simplified display meshes (scene_crop/*_static_crop.ply,
*_interaction_detail.ply) lose thin parts such as bike hoods and must not be used as
collision/SDF/contact geometry.

    python full_scene_crop.py --example exercise_bike --bounds-from OLD_CROP.ply --output OUT.ply
    python full_scene_crop.py --example climb_bunk --around POSES_DIR --padding 1.0 --output OUT.ply
"""
import hsi_paths
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
SIMPLIFIED_SUFFIXES=('_static_crop.ply','_interaction_detail.ply')


def is_simplified(path):
    return str(path).endswith(SIMPLIFIED_SUFFIXES)


def full_crop(example, lo, hi, dest):
    src=Path(json.loads((Path(hsi_paths.EXAMPLES)/example/'scene_info.json').read_text())['paths']['mesh']['path'])
    mesh=trimesh.load(src,process=False);tri=mesh.vertices[mesh.faces]
    keep=np.flatnonzero(((tri.max(1)>=lo)&(tri.min(1)<=hi)).all(1))
    crop=mesh.submesh([keep],append=True);dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True);crop.export(dest)
    meta=dict(source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),bounds=[np.asarray(lo).tolist(),np.asarray(hi).tolist()],
              faces=len(crop.faces),vertices=len(crop.vertices),simplified=False,crop_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--example',required=True);p.add_argument('--output',type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--bounds-from',type=Path);g.add_argument('--around',type=Path)
    p.add_argument('--padding',type=float,default=1.0);a=p.parse_args()
    if a.bounds_from:lo,hi=trimesh.load(a.bounds_from,process=False).bounds
    else:
        v=np.concatenate([np.load(f)['verts_world'].reshape(-1,3) for f in sorted(a.around.glob('*.npz'))]);lo,hi=v.min(0)-a.padding,v.max(0)+a.padding
    print(json.dumps(full_crop(a.example,lo,hi,a.output)))
