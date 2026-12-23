"""Option B alignment: per-frame 3D translation of the aligned GVHMR motion,
fit to the video's 2D AND the re-planned contacts together.

Why: depth_align.py moves the body along the pelvis ray until the still contacts reach the surfaces their rays hit. That fixes depth but
also rescales the body in the image (vf125: 2D error to ViTPose 11.9 -> 22.2 px), and some of its observations came from limbs with no
re-planned contact. B keeps the 2D as a term instead of assuming it is exact:

  unknown delta_t in R^3 per frame; every vertex of frame t moves by delta_t (pose and body unchanged)
  2D ViTPose joints (conf > CONF; shoulders, elbows, wrists, knees, ankles) vs the projected SMPL-X joints, Huber (HUBER_PX), / SIGMA_PX
  contact only the final grounded plan rows (contact_replan + scan-hole completion, rows with a target, frames start..end):
            the along-ray gap ((target - patch point) . r_patch, r = unit camera ray through the patch point), / SIGMA_C_M.
            Along the ray only -- the image already fixes the lateral position; plan targets are exact draft points that need not sit
            under the video limb sideways.
  smooth second difference of delta / SIGMA_ACC_M, plus a weak prior |delta| / SIGMA_PRIOR_M
Solved with torch L-BFGS on GPU. Writes <out>/motion_B.npz (base_verts_world / base_transl shifted, plus delta_m) and report.json
(per-frame 2D error, per-row ray gap and 3D distance to target, before and after). The chain's own motion_fit is not touched.
    python -m hsi.video_chain.align_2d_contact <chain> --grounded G.json [--motion base.npz] [--vitpose P] [--out DIR] (gvhmr env, GPU)"""
import hsi_paths
import argparse, json
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
CONF, HUBER_PX, SIGMA_PX, SIGMA_C_M, SIGMA_ACC_M, SIGMA_PRIOR_M = .5, 10., 6., .03, .01, .5
SMPL_J = [16, 17, 18, 19, 20, 21, 4, 5, 7, 8]; COCO_J = [5, 6, 7, 8, 9, 10, 13, 14, 15, 16]


def jl(p): return json.loads(Path(p).read_text())


def run(chain, grounded, vitpose=None, out=None, motion=None):
    O = Path(chain).resolve(); out = Path(out or O / 'align_B').resolve(); out.mkdir(parents=True, exist_ok=False)
    cfg = jl(O / 'audit_config.json'); hyp = Path(cfg['hypothesis_dir'])
    vitpose = Path(vitpose or hyp / 'video_gen/gvhmr_astra/preprocess/vitpose.pt')
    cam = jl(O / 'video_audit/camera.json'); W = np.asarray(cam['world_to_camera_opencv'], float); K = np.asarray(cam['K'], float); C = -W[:3, :3].T @ W[:3, 3]
    mf = dict(np.load(motion or O / 'motion_fit/motion_fit.npz')); V0 = mf['base_verts_world'].astype(float); T = len(V0)   # chain: --motion = base_motion/motion.npz
    Jr = np.load(Path(hsi_paths.smplx('neutral')), allow_pickle=True)['J_regressor'][:22]
    J0 = np.einsum('jv,tvc->tjc', Jr, V0)[:, SMPL_J]
    vp = np.asarray(torch.load(vitpose, map_location='cpu'), float)[:T][:, COCO_J]
    R = jl(hyp / 'anatomical_patch_definitions.json'); rows = [r for r in jl(grounded) if r.get('target') is not None and r.get('source') not in ('released_no_surface', 'unresolved', 'scan_hole', 'moving_part')]   # pedal rows have a placeholder target
    ct, cp, cy = [], [], []                                                                   # contact: frame, patch point (orig), target
    for r in rows:
        idx = R[r['part']]['vertices']
        for t in range(int(r['start']), min(int(r['end']), T - 1) + 1): ct.append(t); cp.append(V0[t, idx].mean(0)); cy.append(r['target'])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; f64 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64, device=dev)
    Wt, Kt, J0t, uv_obs, conf = f64(W), f64(K), f64(J0), f64(vp[..., :2]), f64(vp[..., 2] > CONF)
    ctt = torch.as_tensor(ct, device=dev, dtype=torch.long); cpt, cyt = f64(cp), f64(cy); Ct = f64(C)

    def proj(X): q = (X @ Wt[:3, :3].T + Wt[:3, 3]) @ Kt.T; return q[..., :2] / q[..., 2:]

    def terms(d):
        e = torch.linalg.norm(proj(J0t + d[:, None]) - uv_obs, dim=-1)
        hub = torch.where(e < HUBER_PX, .5 * e ** 2, HUBER_PX * (e - .5 * HUBER_PX)) / SIGMA_PX ** 2
        x = cpt + d[ctt]; rr = (x - Ct) / torch.linalg.norm(x - Ct, dim=-1, keepdim=True); gap = ((cyt - x) * rr).sum(-1)
        acc = d[2:] - 2 * d[1:-1] + d[:-2]
        return dict(e2d=(hub * conf).sum(), contact=.5 * (gap / SIGMA_C_M).pow(2).sum(), smooth=.5 * (acc / SIGMA_ACC_M).pow(2).sum(),
                    prior=.5 * (d / SIGMA_PRIOR_M).pow(2).sum()), e, gap

    d = torch.zeros(T, 3, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([d], lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad(); L = sum(terms(d)[0].values()); L.backward(); return L
    with torch.no_grad(): t0, e0, g0 = terms(torch.zeros_like(d))
    for _ in range(5): opt.step(closure)
    with torch.no_grad(): t1, e1, g1 = terms(d)
    D = d.detach().cpu().numpy()
    res = dict(mf); res['base_verts_world'] = (V0 + D[:, None]).astype(np.float32); res['base_transl'] = (mf['base_transl'] + D).astype(np.float32); res['delta_m'] = D.astype(np.float32)
    res['source_motion'] = np.asarray(str(motion or O / 'motion_fit/motion_fit.npz')); np.savez_compressed(out / 'motion_B.npz', **res)
    ok = vp[..., 2] > CONF; med = lambda e: [round(float(np.median(e[t][ok[t]])), 2) if ok[t].any() else None for t in range(T)]
    e0n, e1n = e0.cpu().numpy(), e1.cpu().numpy(); g0n, g1n = g0.cpu().numpy(), g1.cpu().numpy()
    per_row, k = [], 0
    for r in rows:
        idx = R[r['part']]['vertices']; n = min(int(r['end']), T - 1) - int(r['start']) + 1; ts = np.arange(int(r['start']), int(r['start']) + n)
        y = np.asarray(r['target'], float); d0 = np.linalg.norm(V0[ts][:, idx].mean(1) - y, axis=1); d1 = np.linalg.norm(V0[ts][:, idx].mean(1) + D[ts] - y, axis=1)
        per_row.append(dict(part=r['part'], start=int(r['start']), end=int(r['end']), source=r['source'], surface_id=r.get('surface_id'),
                            ray_gap_cm_before=round(float(np.median(g0n[k:k + n])) * 100, 1), ray_gap_cm_after=round(float(np.median(g1n[k:k + n])) * 100, 1),
                            dist3d_cm_before=round(float(np.median(d0)) * 100, 1), dist3d_cm_after=round(float(np.median(d1)) * 100, 1))); k += n
    rep = dict(chain=str(O), grounded=str(grounded), motion=str(motion or O / 'motion_fit/motion_fit.npz'), vitpose=str(vitpose), device=dev,
               settings=dict(conf=CONF, huber_px=HUBER_PX, sigma_px=SIGMA_PX, sigma_contact_m=SIGMA_C_M, sigma_acc_m=SIGMA_ACC_M, sigma_prior_m=SIGMA_PRIOR_M),
               energy_before={k: round(float(v), 2) for k, v in t0.items()}, energy_after={k: round(float(v), 2) for k, v in t1.items()},
               delta_cm=(D * 100).round(2).tolist(), err2d_px_before=med(e0n), err2d_px_after=med(e1n), rows=per_row,
               summary=dict(err2d_px_before=round(float(np.median(e0n[ok])), 2), err2d_px_after=round(float(np.median(e1n[ok])), 2),
                            abs_ray_gap_cm_before=round(float(np.median(np.abs(g0n))) * 100, 2), abs_ray_gap_cm_after=round(float(np.median(np.abs(g1n))) * 100, 2),
                            delta_norm_cm_max=round(float(np.linalg.norm(D, axis=1).max()) * 100, 1)))
    (out / 'report.json').write_text(json.dumps(rep, indent=1)); print(json.dumps(rep['summary']), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('chain', type=Path); ap.add_argument('--grounded', type=Path, required=True)
    ap.add_argument('--vitpose', type=Path); ap.add_argument('--out', type=Path)
    ap.add_argument('--motion', type=Path, help='base motion npz (base_verts_world, base_transl); default <chain>/motion_fit/motion_fit.npz')
    a = ap.parse_args(); run(a.chain, a.grounded, a.vitpose, a.out, a.motion)


if __name__ == '__main__': main()
