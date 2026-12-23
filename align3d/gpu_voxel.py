"""GPU (torch) voxel ops with scipy.ndimage semantics, for build_scene_sdf.py / scene_sdf.py.
    closing(x, iterations) == scipy binary_closing(x, generate_binary_structure(3,1), iterations) (border_value 0)
    fill_holes(x) == scipy binary_fill_holes(x) (6-connected background reachable from the border stays empty)
    edt(x, sampling) == scipy distance_transform_edt(x, sampling): exact Euclidean distance of every nonzero cell to the nearest zero
                               cell (separable exact squared-distance passes, brute force per 1-D line; integer squared distances are exact
                               in float32 up to 2^24)
All return numpy arrays. CUDA when available, else the same torch code on CPU."""
import numpy as np


def _dev():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _shift_or(x, op):
    """6-neighbour (cross) dilation (op='or') / erosion (op='and') of a bool tensor, outside the grid = 0 (scipy border_value=0)."""
    import torch
    y = x.clone()
    for ax in range(3):
        for s in (1, -1):
            z = torch.zeros_like(x)
            src = [slice(None)] * 3; dst = [slice(None)] * 3
            if s == 1: src[ax], dst[ax] = slice(0, -1), slice(1, None)
            else: src[ax], dst[ax] = slice(1, None), slice(0, -1)
            z[tuple(dst)] = x[tuple(src)]
            y = (y | z) if op == 'or' else (y & z)
    return y


def closing(x, iterations=1):
    import torch
    t = torch.as_tensor(np.asarray(x, bool), device=_dev())
    for _ in range(iterations): t = _shift_or(t, 'or')
    for _ in range(iterations): t = _shift_or(t, 'and')
    return t.cpu().numpy()


def fill_holes(x):
    import torch
    t = torch.as_tensor(np.asarray(x, bool), device=_dev()); free = ~t
    reach = torch.zeros_like(t)
    for ax in range(3):
        for i in (0, -1):
            idx = [slice(None)] * 3; idx[ax] = i; reach[tuple(idx)] = free[tuple(idx)]
    while True:
        for _ in range(16): reach = _shift_or(reach, 'or') & free
        nxt = _shift_or(reach, 'or') & free
        if torch.equal(nxt, reach): break
        reach = nxt
    return (~reach).cpu().numpy()


def _pass(g, ax, chunk_elems=2 ** 27):
    """Exact 1-D lower envelope along axis ax by brute force: out[i] = min_j g[j] + (i - j)^2 (float32, exact integers)."""
    import torch
    g = g.movedim(ax, -1); shp = g.shape; L = shp[-1]; g2 = g.reshape(-1, L); out = torch.empty_like(g2)
    j = torch.arange(L, device=g.device, dtype=torch.float32); D = (j[:, None] - j[None]) ** 2   # [i, j]
    rows = max(1, chunk_elems // (L * L))
    for r in range(0, len(g2), rows):
        out[r:r + rows] = (g2[r:r + rows, None, :] + D[None]).min(-1).values
    return out.reshape(shp).movedim(-1, ax)


def edt(x, sampling=1.):
    """scipy.ndimage.distance_transform_edt(x, sampling=sampling) for an isotropic sampling, float32 numpy."""
    import torch
    t = torch.as_tensor(np.asarray(x, bool), device=_dev())
    big = float(sum(s * s for s in t.shape)) + 1.
    g = torch.where(t, torch.tensor(big, device=t.device), torch.tensor(0., device=t.device))
    for ax in range(3): g = _pass(g, ax)
    return (torch.sqrt(g.double()) * float(sampling)).float().cpu().numpy()


def voxelize_subdivide_hits(vertices, faces, pitch, max_iter=10, edge_factor=2.0, point_chunk=2 ** 25):
    """Unique voxel indices round(v / pitch) of trimesh voxelize_subdivide (remesh.subdivide_to_size, max_edge = pitch / edge_factor), on
    the GPU: a face whose longest edge needs k halvings contributes exactly the barycentric lattice points (i, j) / 2^k, i + j <= 2^k
    (the vertices of its k-fold midpoint subdivision). float64 lattice coordinates; returns an int64 numpy array [n, 3]."""
    import torch
    dev = _dev(); V = torch.as_tensor(np.asarray(vertices, np.float64), device=dev); F = torch.as_tensor(np.asarray(faces, np.int64), device=dev)
    T = V[F]; e = torch.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], 1).norm(dim=-1).max(1).values
    max_edge = pitch / edge_factor
    k = torch.clamp(torch.ceil(torch.log2(torch.clamp(e / max_edge, min=1.))), min=0).long()
    # halvings until every child edge <= max_edge (guard the log2 rounding both ways)
    k = torch.where(e / (2. ** k) > max_edge, k + 1, k); k = torch.where((k > 0) & (e / (2. ** (k - 1)) <= max_edge), k - 1, k)
    if int(k.max()) > max_iter: raise ValueError('max_iter exceeded!')
    hits = []
    for lev in sorted(set(k.tolist())):
        n = 2 ** lev; ij = torch.tensor([(i, j) for i in range(n + 1) for j in range(n + 1 - i)], dtype=torch.float64, device=dev) / n
        sel = torch.nonzero(k == lev).squeeze(1); rows = max(1, point_chunk // len(ij))
        for s in range(0, len(sel), rows):
            t = T[sel[s:s + rows]]; P = t[:, None, 0] + ij[None, :, :1] * (t[:, None, 1] - t[:, None, 0]) + ij[None, :, 1:] * (t[:, None, 2] - t[:, None, 0])
            hits.append(torch.unique(torch.round(P.reshape(-1, 3) / pitch).long(), dim=0))
    return torch.unique(torch.cat(hits), dim=0).cpu().numpy()


def watertight_winding(faces):
    """(is_watertight, is_winding_consistent) with trimesh.graph.is_watertight semantics: every undirected edge used exactly twice, and in
    each pair the two directed edges oppose -- on the GPU."""
    import torch
    F = torch.as_tensor(np.asarray(faces, np.int64), device=_dev())
    E = torch.cat([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); n = int(F.max()) + 1
    key = E.min(1).values * n + E.max(1).values; order = torch.argsort(key); ks = key[order]
    u, cnt = torch.unique_consecutive(ks, return_counts=True); start = torch.cumsum(cnt, 0) - cnt
    pairs = start[cnt == 2]; watertight = bool(int((cnt == 2).sum()) * 2 == len(E))
    a, b = E[order[pairs]], E[order[pairs + 1]]
    return watertight, bool((a[:, 1] == b[:, 0]).all()) if len(pairs) else True


def marching_cubes(volume, level, spacing):
    """Isosurface (verts, faces) of a dense volume: pytorch3d on the GPU when available, else skimage."""
    try:
        import torch
        from pytorch3d.ops import marching_cubes as mc
        v = torch.as_tensor(np.ascontiguousarray(np.asarray(volume, np.float32).transpose(2, 1, 0)), device=_dev())[None]
        verts, faces = mc(v, isolevel=level, return_local_coords=False)
        V = verts[0].double().cpu().numpy() * np.asarray(spacing, float); return V, faces[0].cpu().numpy()
    except Exception:
        from skimage.measure import marching_cubes as skmc
        V, F, _, _ = skmc(volume, level, spacing=spacing, allow_degenerate=False); return V, F
