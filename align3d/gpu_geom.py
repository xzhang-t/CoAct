"""GPU (torch) replacements for the CPU geometry queries of the metric / scorer.

    tree(points) -> NNTree on CUDA (scipy cKDTree fallback when no GPU): query(x) / query_ball_point(x, r) with the
                               cKDTree semantics used here (k=1 nearest: exact float64 distance + index; ball: index lists)
    nearest(ref, q) -> (dist, idx) of each q's nearest ref point (float64, exact distances)
    segment_hits(F_xyz, A, B, lo, hi) -> Moller-Trumbore of segment A->B against triangles on the GPU (float64)
Exact semantics: argmin over the same point set as cKDTree, distances recomputed in float64 from the coordinates (no matrix-product
cancellation), so results equal the CPU version up to exact distance ties."""
import numpy as np

_DEV = None


def device():
    global _DEV
    if _DEV is None:
        try:
            import os, torch
            _DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('GPU_GEOM', '1') != '0' else ''   # GPU_GEOM=0: CPU reference (tests)
        except Exception: _DEV = ''
    return _DEV or None


def _t(x):
    import torch
    return x if torch.is_tensor(x) else torch.as_tensor(np.ascontiguousarray(x, np.float64), device=device())


def nearest(ref, q, ref_chunk=1 << 20, q_chunk=8192, k=4):
    """Nearest ref point of every query point: (dist float64 numpy, idx int numpy). float32 search on centred coordinates keeps the k best
    candidates (consumer GPUs run float64 ~64x slower), then their exact float64 distances pick the winner -- same result as cKDTree."""
    import torch
    R = _t(ref); Q = _t(q).reshape(-1, 3); n = len(Q)
    if n == 0 or len(R) == 0: return np.zeros(n), np.zeros(n, int)
    c = Q.mean(0); R32 = (R - c).float(); Q32 = (Q - c).float(); kk = min(k, len(R))
    try:   # pytorch3d's fused CUDA kNN kernel (much faster than cdist + topk); exact float64 re-check below
        from pytorch3d.ops import knn_points
        bi = torch.cat([knn_points(Q32[i:i + 65536][None], R32[None], K=kk, return_sorted=True).idx[0] for i in range(0, n, 65536)])
        ex = torch.linalg.norm(R[bi] - Q[:, None], dim=-1); w = ex.argmin(1)
        return ex.gather(1, w[:, None]).squeeze(1).cpu().numpy(), bi.gather(1, w[:, None]).squeeze(1).cpu().numpy()
    except ImportError: pass
    bd = torch.full((n, kk), float('inf'), device=R.device); bi = torch.zeros((n, kk), dtype=torch.long, device=R.device)
    for i in range(0, n, q_chunk):
        qi = Q32[i:i + q_chunk]; D, I = bd[i:i + q_chunk], bi[i:i + q_chunk]
        for j in range(0, len(R), ref_chunk):
            d = torch.cdist(qi, R32[j:j + ref_chunk]); v, kidx = d.topk(min(kk, d.shape[1]), dim=1, largest=False)
            D2 = torch.cat([D, v], 1); I2 = torch.cat([I, kidx + j], 1); o = D2.topk(kk, dim=1, largest=False).indices
            D, I = D2.gather(1, o), I2.gather(1, o)
        bd[i:i + q_chunk], bi[i:i + q_chunk] = D, I
    ex = torch.linalg.norm(R[bi] - Q[:, None], dim=-1); w = ex.argmin(1)
    return ex.gather(1, w[:, None]).squeeze(1).cpu().numpy(), bi.gather(1, w[:, None]).squeeze(1).cpu().numpy()


class NNTree:
    """Drop-in for the cKDTree calls used by pose_metric / score (k=1 query, query_ball_point)."""
    def __init__(self, points):
        self.data = np.asarray(points, np.float64); self.T = _t(self.data)

    def query(self, x, k=1, distance_upper_bound=np.inf):
        assert k == 1
        x = np.asarray(x, np.float64); one = x.ndim == 1
        d, i = nearest(self.T, x.reshape(-1, 3))
        if np.isfinite(distance_upper_bound): far = d > distance_upper_bound; d[far] = np.inf; i[far] = len(self.data)
        return (d[0], i[0]) if one else (d, i)

    def query_ball_point(self, x, r):
        import torch
        x = np.asarray(x, np.float64); one = x.ndim == 1; Q = _t(x.reshape(-1, 3)); out = []
        if not hasattr(self, 'T32'): self.c = self.T.mean(0); self.T32 = (self.T - self.c).float()
        for qi in Q:   # float32 prefilter (r + 1 mm), exact float64 check on the survivors
            cand = torch.nonzero(torch.linalg.norm(self.T32 - (qi - self.c).float(), dim=1) <= r + 1e-3).squeeze(1)
            out.append(cand[torch.linalg.norm(self.T[cand] - qi, dim=1) <= r].cpu().tolist())
        return out[0] if one else out


def tree(points):
    if device():
        return NNTree(points)
    from scipy.spatial import cKDTree
    return cKDTree(points)


class TriSet:
    """Scene triangles on the GPU (float64) with per-triangle bounding boxes, for segment tests."""
    def __init__(self, P, F):
        T = _t(np.asarray(P, np.float64)[np.asarray(F, np.int64)])
        self.v0, self.e1, self.e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        self.lo, self.hi = T.min(1).values.float(), T.max(1).values.float()   # float32 box filter (fast); exact float64 test on the candidates


def segment_hits(ts, A, B, end_m, faces=False, start_m=None):
    """Crossings of segment A->B with the triangle set (same Moller-Trumbore test and end trims as pose_metric._segment_hits;
    candidates = triangles whose bounding box overlaps the segment's, a superset of every triangle the segment can cross)."""
    import torch
    start_m = end_m if start_m is None else start_m
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64); L = float(np.linalg.norm(B - A))
    if L < 1e-6: return []
    a, b = _t(A), _t(B); lo, hi = (torch.minimum(a, b) - 1e-4).float(), (torch.maximum(a, b) + 1e-4).float()   # 0.1 mm margin covers float32 rounding
    near = torch.nonzero(((ts.hi >= lo) & (ts.lo <= hi)).all(1)).squeeze(1)
    if not len(near): return []
    d = (b - a) / L; v0, e1, e2 = ts.v0[near], ts.e1[near], ts.e2[near]
    h = torch.cross(d.expand_as(e2), e2, dim=1); det = (e1 * h).sum(1); ok = det.abs() > 1e-12
    f = torch.where(ok, 1. / torch.where(ok, det, torch.ones_like(det)), torch.zeros_like(det))
    s = a - v0; u = f * (s * h).sum(1); q = torch.cross(s, e1, dim=1); v = f * (q @ d); t = f * (e2 * q).sum(1)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > start_m) & (t < L - end_m)
    tt = t[hit].cpu().numpy(); ii = near[hit].cpu().numpy()
    if faces: return sorted({(round(float(x), 4), int(i)) for x, i in zip(tt, ii)})
    return sorted(set(np.round(tt, 4).tolist()))


def _closest_on_triangles(P, A, B, C):
    """Exact closest point of each P (n,3) on each of its candidate triangles A/B/C (n,k,3), float64 (Ericson, Real-Time Collision
    Detection 5.1.5, vectorised). Returns (n,k,3)."""
    import torch
    P = P[:, None].expand_as(A); ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B; d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C; d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = (va + vb + vc); den = torch.where(den.abs() < 1e-30, torch.full_like(den, 1e-30), den)
    v = vb / den; w = vc / den; out = A + ab * v[..., None] + ac * w[..., None]   # interior
    def put(mask, val):
        nonlocal out; out = torch.where(mask[..., None], val, out)
    # edge regions (later assignments win in the reverse order of Ericson's early returns)
    t = (d4 - d3) / torch.where(((d4 - d3) + (d5 - d6)).abs() < 1e-30, torch.full_like(d4, 1e-30), (d4 - d3) + (d5 - d6))
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), B + (C - B) * t[..., None])
    t = d2 / torch.where((d2 - d6).abs() < 1e-30, torch.full_like(d2, 1e-30), d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * t[..., None])
    t = d1 / torch.where((d1 - d3).abs() < 1e-30, torch.full_like(d1, 1e-30), d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * t[..., None])
    put((d6 >= 0) & (d5 <= d6), C); put((d3 >= 0) & (d4 <= d3), B); put((d1 <= 0) & (d2 <= 0), A)
    return out


def closest_points(vertices, faces, q, ks=(64, 512, 4096), budget=1 << 26):
    """(flop h1 scoring ran 2 h on CPU in trimesh.proximity.closest_point): exact closest point on a triangle mesh for every
    query, on the GPU. Candidates = the k faces with the nearest centroids; a query is certified exact when its k-th candidate centroid is
    farther than (best distance + the largest centroid-to-vertex radius) -- no unseen triangle can be closer. Uncertified queries retry
    with the next larger k; those still uncertified after the last k are returned in `need_cpu` for the caller's exact CPU fallback.
    Returns (points (n,3), dist (n), need_cpu int array)."""
    import torch
    from pytorch3d.ops import knn_points
    V = _t(np.asarray(vertices)); F = torch.as_tensor(np.asarray(faces), dtype=torch.long, device=V.device)
    T = V[F]; Cn = T.mean(1); rad = float(torch.linalg.norm(T - Cn[:, None], dim=-1).max())
    Q = _t(np.asarray(q, np.float64).reshape(-1, 3)); n = len(Q)
    c = Q.mean(0); C32 = (Cn - c).float()[None]; pts = torch.zeros_like(Q); dist = torch.full((n,), float('inf'), dtype=Q.dtype, device=Q.device)
    todo = torch.arange(n, device=Q.device)
    for k in ks:
        kk = min(k, len(F)); chunk = max(1, budget // (kk * 9)); left = []
        for i in range(0, len(todo), chunk):
            ids = todo[i:i + chunk]; qq = Q[ids]; r = knn_points((qq - c).float()[None], C32, K=kk, return_sorted=True)
            idx = r.idx[0]; kth = r.dists[0][:, -1].double().sqrt(); tri = T[idx]
            cp = _closest_on_triangles(qq, tri[:, :, 0], tri[:, :, 1], tri[:, :, 2])
            d = torch.linalg.norm(cp - qq[:, None], dim=-1); w = d.argmin(1); best = d.gather(1, w[:, None]).squeeze(1)
            pts[ids] = cp[torch.arange(len(qq), device=Q.device), w]; dist[ids] = best
            if kk < len(F): left.append(ids[kth <= best + rad + 1e-4])   # 0.1 mm float32 margin
        todo = torch.cat(left) if left else todo[:0]
        if not len(todo): break
    return pts.cpu().numpy(), dist.cpu().numpy(), todo.cpu().numpy()
