"""Unsimplified official-mesh crop for an example, sized from the draft motion.

    python ensure_full_crop.py <example> <hypothesis folder>
Bounds = this hypothesis' whole draft motion (planned_motion.npz vertices) + 1.5 m. An existing
scene_full/<example>_full_crop.ply is kept when it already contains the motion + 0.5 m; otherwise
it is rebuilt on the union (hypotheses optimized before keep their own SDF/scene hash records).
"""
import hsi_paths
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,hsi_paths.ROOT)
from hsi.full_scene_crop import full_crop
RUN=Path(hsi_paths.RUN_DIR);ex,h=sys.argv[1],Path(sys.argv[2])
v=np.load(h/'draft'/ex/'planned_motion.npz')['vertices_world'].reshape(-1,3);lo,hi=v.min(0),v.max(0)
dest=RUN/'scene_full'/f'{ex}_full_crop.ply';meta=dest.with_suffix('.json')
src=json.loads((Path(hsi_paths.EXAMPLES)/ex/'scene_info.json').read_text())['paths']['mesh']['path']
if dest.exists() and meta.exists() and json.loads(meta.read_text()).get('source')!=src:
    # (treadmill mural removed in a new mesh): a crop of another source mesh is moved aside and rebuilt, never grown
    old=json.loads(meta.read_text()).get('source');tag='before_'+Path(old or 'unknown').parent.parent.name+'_'+__import__('time').strftime('%m%d_%H%M%S')
    dest.rename(dest.with_name(dest.stem+'.'+tag+'.ply'));meta.rename(meta.with_name(meta.stem+'.'+tag+'.json'));print('FULL_CROP_SOURCE_CHANGED',old,'->',src)
if dest.exists() and meta.exists():
    b=np.asarray(json.loads(meta.read_text())['bounds'])
    if (b[0]<=lo-.5).all() and (b[1]>=hi+.5).all():print('FULL_CROP_OK',dest);sys.exit()
    lo,hi=np.minimum(lo-1.5,b[0]),np.maximum(hi+1.5,b[1]);print('FULL_CROP_GROW',dest)
else:lo,hi=lo-1.5,hi+1.5
m=full_crop(ex,lo,hi,dest);print('FULL_CROP_WRITTEN',dest,m['faces'],'faces')
