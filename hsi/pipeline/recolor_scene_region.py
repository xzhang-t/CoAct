"""Paint a wall decal out of the scan's vertex colours in a render .blend.
    blender-python recolor_scene_region.py <in.blend> <out.blend> <spec.json>
spec: {"points": <npy of 3D points on the decal>, "plane_tol_m": .04, "margin_m": .15, "max_luma": .6}
Vertices within plane_tol of the plane fitted to the points, inside their in-plane extent (+margin),
and darker than max_luma get the median colour of the bright wall vertices in that region.
Geometry is unchanged; only the render colour of the scan changes."""
import json, sys
import bpy, numpy as np
src, dst, spec_path = sys.argv[-3:]
spec = json.load(open(spec_path)); P = np.load(spec['points'])
bpy.ops.wm.open_mainfile(filepath=src)
scan = bpy.data.objects['Original scene scan']; me = scan.data
v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
if 'Col' not in me.attributes:   # textured (Sketchfab) scenes have no scan vertex colours -> nothing to repaint; the .blend stays as is
    print('RECOLOR_SKIPPED no Col vertex-colour attribute on', scan.name); sys.exit(0)
col = me.attributes['Col']; c = np.empty(len(col.data) * 4); col.data.foreach_get('color', c); c = c.reshape(-1, 4)
# Wall plane by RANSAC (vertical planes only: |n_z| < .2); the decal points may include other geometry.
rng = np.random.default_rng(0); best = None
for _ in range(2000):
    t = P[rng.choice(len(P), 3, replace=False)]; nn = np.cross(t[1] - t[0], t[2] - t[0])
    if np.linalg.norm(nn) < 1e-9: continue
    nn /= np.linalg.norm(nn)
    if abs(nn[2]) > .2: continue
    inl = np.abs((P - t[0]) @ nn) < .03
    if best is None or inl.sum() > best.sum(): best = inl
P = P[best]; print('RANSAC wall inliers', int(best.sum()), 'of', len(best))
ctr = P.mean(0); _, _, vt = np.linalg.svd(P - ctr); n, a, b = vt[2], vt[0], vt[1]
d = (v - ctr) @ n; uv = np.stack([(v - ctr) @ a, (v - ctr) @ b], 1); puv = np.stack([(P - ctr) @ a, (P - ctr) @ b], 1)
lo, hi = puv.min(0) - spec.get('margin_m', .15), puv.max(0) + spec.get('margin_m', .15)
region = (np.abs(d) < spec.get('plane_tol_m', .04)) & (uv >= lo).all(1) & (uv <= hi).all(1)
luma = c[:, :3] @ np.array([.2126, .7152, .0722])
dark = region & (luma < spec.get('max_luma', .6)); bright = region & ~dark
fill = np.median(c[bright], 0) if bright.sum() > 50 else np.array([.8, .8, .8, 1.])
c[dark] = fill; col.data.foreach_set('color', c.ravel()); me.update()
bpy.ops.wm.save_as_mainfile(filepath=dst)
print('RECOLORED', int(dark.sum()), 'of', int(region.sum()), 'region vertices; fill', np.round(fill, 3).tolist(), 'plane normal', np.round(n, 3).tolist())
