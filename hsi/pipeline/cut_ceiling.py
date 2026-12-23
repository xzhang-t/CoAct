"""Remove the ceiling from a render .blend's scan. Deletes scan faces that face DOWN (world normal z < -NZ, default 0.3: flat and sloped ceilings,
not walls) and whose centre is more than ZMIN (default 1.2 m) above the floor (floor = 2nd percentile of scan vertex z, so table / board
undersides stay). Only the render scene changes; A/B/C, scores and the SDF never read this file.
    blender-python cut_ceiling.py <in.blend> <out.blend> env CEIL_NZ, CEIL_ZMIN"""
import os, sys
import bpy, bmesh, numpy as np
src, dst = sys.argv[-2:]
NZ = float(os.environ.get('CEIL_NZ', .3)); ZMIN = float(os.environ.get('CEIL_ZMIN', 1.2))
bpy.ops.wm.open_mainfile(filepath=src)
scan = bpy.data.objects['Original scene scan']; me = scan.data; M = np.array(scan.matrix_world)
v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
floor = float(np.percentile(v[:, 2], 2))
bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
R = M[:3, :3]; up, down, kill = 0, 0, []
for f in bm.faces:
    n = R @ np.array(f.normal); n /= max(np.linalg.norm(n), 1e-9); cz = (R @ np.array(f.calc_center_median()) + M[:3, 3])[2] - floor
    if cz <= ZMIN: continue
    if n[2] < -NZ: kill.append(f); down += 1
    elif n[2] > NZ: up += 1
print('CEILING_CUT floor_z %.3f; faces above %.2f m: facing down %d (removed), facing up %d (kept, e.g. shelf tops)' % (floor, ZMIN, down, up), flush=True)
bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(me); bm.free(); me.update()
bpy.ops.wm.save_as_mainfile(filepath=dst, relative_remap=True, copy=True)
