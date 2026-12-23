"""GPU ray casting against a triangle mesh: NVIDIA Warp BVH (wp.Mesh + mesh_query_ray), nearest hit
along each ray, both triangle sides (same as trimesh / Embree with multiple_hits=False). Needs warp-lang 1.9.x with a
CUDA 12 driver (warp >= 1.10 wheels need a CUDA 13 driver); see README.md.
    C = Caster(trimesh_mesh) # builds the BVH once on the GPU (3.6 M triangles: ~1 s)
    t, face = C.cast(origins, dirs) # origins [n,3] or [3], unit dirs [n,3] -> distance (inf = miss), face id (-1 = miss)
    C.first_hit(o, d) # distances only
    C.intersects_location(o, d) # (locations, index_ray, index_tri) like trimesh.ray.intersects_location(multiple_hits=False)
GPU_RAY=0 (env) -> Caster falls back to trimesh (Embree when installed): the CPU reference."""
import os
import numpy as np

_K = None


def _kernel():
    global _K
    if _K is None:
        import warp as wp

        @wp.kernel
        def cast(mesh: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), tmax: float,
                 t: wp.array(dtype=float), f: wp.array(dtype=int)):
            i = wp.tid()
            q = wp.mesh_query_ray(mesh, o[i], d[i], tmax)
            if q.result:
                t[i] = q.t
                f[i] = q.face
            else:
                t[i] = -1.0
                f[i] = -1
        _K = cast
    return _K


class Caster:
    def __init__(self, mesh, device='cuda:0', chunk=1 << 22):
        self.mesh, self.chunk = mesh, chunk
        self.gpu = os.environ.get('GPU_RAY', '1') != '0'
        if self.gpu:
            import warp as wp
            wp.config.quiet = True; wp.init(); self.wp, self.dev = wp, device
            V = np.ascontiguousarray(np.asarray(mesh.vertices), np.float32); F = np.ascontiguousarray(np.asarray(mesh.faces), np.int32).ravel()
            self.m = wp.Mesh(points=wp.array(V, dtype=wp.vec3, device=device), indices=wp.array(F, dtype=wp.int32, device=device))
        else:
            try:
                from trimesh.ray.ray_pyembree import RayMeshIntersector; self.ray = RayMeshIntersector(mesh)
            except Exception:
                self.ray = mesh.ray

    def cast(self, o, d, tmax=1e4):
        d = np.ascontiguousarray(np.asarray(d, float).reshape(-1, 3)); o = np.broadcast_to(np.asarray(o, float), d.shape)
        n = len(d); t = np.full(n, np.inf); face = np.full(n, -1, int)
        if n == 0: return t, face
        if not self.gpu:
            loc, ri, ti = self.ray.intersects_location(np.ascontiguousarray(o), d, multiple_hits=False)
            t[ri] = np.linalg.norm(loc - o[ri], axis=1); face[ri] = ti; return t, face
        wp, k = self.wp, _kernel()
        for s in range(0, n, self.chunk):
            e = min(n, s + self.chunk); m = e - s
            oa = wp.array(np.ascontiguousarray(o[s:e], np.float32), dtype=wp.vec3, device=self.dev)
            da = wp.array(np.ascontiguousarray(d[s:e], np.float32), dtype=wp.vec3, device=self.dev)
            ta = wp.empty(m, dtype=float, device=self.dev); fa = wp.empty(m, dtype=int, device=self.dev)
            wp.launch(k, dim=m, inputs=[self.m.id, oa, da, float(tmax), ta, fa], device=self.dev)
            tt = ta.numpy().astype(float); ff = fa.numpy()
            hit = ff >= 0; t[s:e][hit] = tt[hit]; face[s:e] = ff
        return t, face

    def first_hit(self, o, d):
        return self.cast(o, d)[0]

    def intersects_location(self, origins, dirs, multiple_hits=False):
        assert not multiple_hits, 'Caster returns the nearest hit only'
        o = np.asarray(origins, float); d = np.asarray(dirs, float); t, face = self.cast(o, d)
        ri = np.nonzero(face >= 0)[0]; return np.broadcast_to(o, d.shape)[ri] + d[ri] * t[ri, None], ri, face[ri]
