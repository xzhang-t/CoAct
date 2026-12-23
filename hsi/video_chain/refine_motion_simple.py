"""Simple motion refine.
    python -m hsi.video_chain.refine_motion_simple <chain dir> [--out-dir DIR] (gvhmr env, GPU)
Starts from <chain>/motion_fit/motion_fit.npz (GVHMR + keyframe corrections; keyframes pinned, their A/B/C pose kept exactly) and optimises
per-frame residuals (root translation, root rotation, body joints) of all frames jointly with ONLY:
  1 contact anchoring shared refine_anchor_matching: semantic contact identity or nearby targets on the same object/surface;
                        continuous fixed hand episodes share an interpolated pinned-patch path, release gaps remain free, feet use planted
                        stretches, no-slip where no keyframe target + body-surface contacts (MotionContactSurfaces) -- w_contact / w_slip
  2 smoothness second difference in time of the corrections (w_rsmooth, rs_rot), vertex acceleration (w_acc), small prior to stay
                        near the fit (w_prior)
                        + a keyframe smoothing window: extra 22-joint acceleration
                        penalty within +-8 frames of every keyframe (--kf-smooth-window / --w-kf-smooth 3000; 0 = old default)
  + stay near the input motion: every body joint within motion_tol of the fit is free, beyond it a squared
                        penalty, so one crossing or contact cannot drag a whole limb through a big detour
  3 no limb crossing (a) limb bones passing THROUGH a thin scene surface (pose_metric limb crossings; plane hinge per crossing segment,
                        refreshed every --crossing-refresh iterations; contact-target neighbourhoods exempt) -- w_crossing
                        (b) limbs inside each other (cross-body self collision torso / arms / legs, shared cross_body_v1 detector at its
                        max weight 0.05, scaled by --w-limb-self so it competes with the contact term) -- w_limb_self
NO scene penetration / support / ceiling / scan-in-body / forbidden-pair terms (penetration is tolerated). Moving assets (pedals) are not anchored.
Writes <out>/motion_refined.npz (same keys as refine_motion_collision) + refine_metrics.json; default out = <chain>/motion_fit."""
import hsi_paths
import argparse, json, sys, os
from pathlib import Path
import numpy as np, torch, smplx, trimesh
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'align3d'))
from motion_contact_surface import MotionContactSurfaces, chain_records
from body_contact_surface import enabled as surface_contact
from native_motion_self_collision import NativeMotionSelfCollision
from hsi.video_chain.refine_regression import crossing_inventory, crossing_weights
from hsi.video_chain.refine_crossing_joints import CrossingJoints
import pose_metric
p = argparse.ArgumentParser(); p.add_argument('chain', type=Path); p.add_argument('--out-dir', type=Path)
p.add_argument('--iters', type=int, default=800); p.add_argument('--lr', type=float, default=5e-3)
p.add_argument('--w_contact', type=float, default=1e6, help='contact anchor weight'); p.add_argument('--w_slip', type=float, default=1e5)
p.add_argument('--w_rsmooth', type=float, default=2e5); p.add_argument('--rs_rot', type=float, default=.5); p.add_argument('--w_acc', type=float, default=300.)
p.add_argument('--w_prior', type=float, default=1.)
p.add_argument('--w_motion', type=float, default=1e4, help='joint positions stay '
               'near the input motion (motion_fit): sum over the 22 body joints of (distance beyond --motion-tol)^2, mean over frames; 0 = off')
p.add_argument('--motion-tol', type=float, default=.03, help='free deviation per joint (m) before the motion term applies')
p.add_argument('--w_crossing', type=float, default=2e3, help='scene limb crossing hinge (= old refine); bunk h0 sweep: 1e4 / 1e5 broke contacts and smoothness (jerk 8 / 25 cm/frame2) without removing crossings')
p.add_argument('--crossing-margin', type=float, default=.015); p.add_argument('--crossing-ramp', type=int, default=4); p.add_argument('--crossing-refresh', type=int, default=50)
p.add_argument('--new-crossing-multiplier', type=float, default=3.)
p.add_argument('--w_limb_self', type=float, default=1e3, help='multiplier on the cross-body self-collision loss (detector weight 0.05); 0 = off')
p.add_argument('--w-forbidden', type=float, default=None, help='plan forbidden pairs '
               '(contact_decisions forbidden_episodes) only in their phases\' video frames: object points of the forbidden object part within '
               'plan_locks.CLEARANCE_M of / inside the forbidden body region; default plan_locks.forbidden_weight_mult() (10) x w_motion; 0 = off')
p.add_argument('--forbidden-unpin', action=argparse.BooleanOptionalAction, default=True, help='a pinned keyframe inside a forbidden pair is freed')
p.add_argument('--moving-anchor', action=argparse.BooleanOptionalAction, default=os.environ.get('MOVING_ANCHOR', '1') != '0', help='contact '
               'episodes on rotating assets (pedals): sole anchored to the pedal posed at the crank angle fitted to the motion (moving_contacts, '
               '= refine_motion_collision --moving-anchor); the crank is re-fitted after --iters and --moving-iters2 more iterations run')
p.add_argument('--moving-iters2', type=int, default=200); p.add_argument('--moving-max-dev', type=float, default=.20)
p.add_argument('--scene', type=Path, help='scene mesh for the crossing test; default <chain>/motion_fit/scene_static.ply')
p.add_argument('--model', default=str(Path(hsi_paths.smplx('neutral'))), help=
               'SMPL-X model file')
p.add_argument('--gender', default='neutral')
p.add_argument('--kf-smooth-window', type=int, default=8, help='+-W frames around every keyframe get an extra 22-joint acceleration penalty (a pinned keyframe no longer snaps); 0 = off (old default)')
p.add_argument('--w-kf-smooth', type=float, default=3000.)
a = p.parse_args()
dev = 'cuda'; O = a.chain.resolve(); m = np.load(O / 'motion_fit/motion_fit.npz'); n = len(m['transl'])
kw = dict(gender=a.gender, ext='npz', use_pca=False, num_betas=10, num_expression_coeffs=10, use_face_contour=False, batch_size=n)
model = smplx.SMPLX(str(a.model), flat_hand_mean=True, **kw).to(dev).eval()
T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
base = dict(betas=T(m['betas']), global_orient=T(m['global_orient']), body_pose=T(m['body_pose']), transl=T(m['transl']), left_hand_pose=T(m['left_hand_pose']), right_hand_pose=T(m['right_hand_pose']))
free = torch.ones(n, 1, device=dev); free[torch.as_tensor(m['keyframe_video_frames'], device=dev)] = 0   # keyframes pinned
d_tr = torch.zeros(n, 3, device=dev, requires_grad=True); d_go = torch.zeros(n, 3, device=dev, requires_grad=True); d_bp = torch.zeros(n, 63, device=dev, requires_grad=True)
def run():
    o = model(**dict(base, transl=base['transl'] + free * d_tr, global_orient=base['global_orient'] + free * d_go, body_pose=base['body_pose'] + free * d_bp)); return o.vertices, o.joints
dec = json.loads((O / 'video_audit/contact_decisions.json').read_text())
# ---------------------------------------------------------------- 1 shared semantic/distance contact anchors
cfg = json.loads((O / 'audit_config.json').read_text()); REG = json.loads((Path(cfg['hypothesis_dir']) / 'anatomical_patch_definitions.json').read_text())
from hsi.video_chain.refine_anchor_matching import compile_anchors
# moving assets (bike pedals) -- same as refine_motion_collision.py's --moving-anchor (anchors only: penetration is tolerated here, so no
# posed-pedal collision term). Static anchoring skips these episodes (compile_anchors moving=).
MOV = None
if a.moving_anchor:
    sys.path.insert(0, str(ROOT / 'hsi')); import moving_contacts as mc
    _mp = mc.find_manifest(cfg.get('hypothesis_dir'), cfg.get('example'), cfg.get('scene_assets'))
    if _mp:
        MAN = json.loads(_mp.read_text())
        MOV_EPS = [e for e in dec.get('contact_episodes', []) if mc.part_for_surface(MAN, e.get('surface_id'))]
        if MOV_EPS:
            MOV = mc.case_feet(MAN, MOV_EPS, REG, n); PID2F = {mc.part_for_surface(MAN, e['surface_id']): e['feature'] for e in MOV_EPS}
            MCLR = mc.clearance_of(_mp.parent, list(PID2F)); MPARTS = mc.moving_parts(MAN)
            print('moving contacts', _mp, {g: [(pid, PID2F[pid], int(ac.sum())) for pid, _, ac in F] for g, F in MOV.items()}, 'clearance', MCLR, flush=True)
def is_moving(e): return MOV is not None and mc.part_for_surface(MAN, e.get('surface_id')) is not None
ANCHOR_MAX_DEV = .15
KF = [int(k) for k in m['keyframe_video_frames']]
anchor_contacts = {int(cf.parent.name[3:]): json.loads(cf.read_text())['contacts']
                   for cf in sorted((O / 'abc').glob('vf_*/contacts.json'))}
ANCH, SLIP, DROPPED_ANCH, ANCHOR_REPORT = compile_anchors(
    m['verts_world'], KF, anchor_contacts, dec.get('contact_episodes', []), REG,
    surface_contact=surface_contact, moving=is_moving)
anchor_out = a.out_dir or O / 'motion_fit'
anchor_out.mkdir(parents=True, exist_ok=True)
(anchor_out / 'anchor_report.json').write_text(json.dumps(ANCHOR_REPORT, indent=1))
print('anchor matching', ANCHOR_REPORT['version'], 'links', ANCHOR_REPORT['links'], flush=True)


SURFACE = MotionContactSurfaces(dec, chain_records(O), n, moving_surfaces=[e.get('surface_id') for e in dec.get('contact_episodes', []) if is_moving(e)])
ANCH_STATIC = list(ANCH); MOVREP = {}
def moving_anchors(Vnp, tag):
    """pedal anchors from the crank fitted to motion Vnp (copy of refine_motion_collision.moving_anchors, no pedal boxes)."""
    out, rep_ = [], {}; held = {(x[0], x[1]) for x in ANCH_STATIC}; drop = 0
    for g, F in MOV.items():
        x = mc.estimate_crank(MAN, Vnp, F, MCLR); th = x['theta_deg']
        rep_[g] = dict(direction=x['direction'], rpm=round(x['rpm'], 1), theta_first_last=[round(float(th[0]), 1), round(float(th[-1]), 1)],
                       residual_cm={k: dict(median=round(float(np.nanmedian(v)), 2), max=round(float(np.nanmax(v)), 2)) for k, v in x['residual_cm'].items()})
        for pid, vi, act in F:
            part = MPARTS[pid]; Tp = x['poses'][pid]; f = PID2F[pid]
            if surface_contact({'feature': f}): continue
            fr = np.nonzero(act)[0]
            if part['motion'].get('type') == 'carried':   # the object follows the hand -- anchor only the pickup (object still at rest)
                fr = fr[np.linalg.norm(x['disp'][fr], axis=1) < .02]
                if not len(fr): continue
            # grasped parts -> the draft grip point of THIS hand (feature from its patch vertices), not the nearest box point
            P = Vnp[fr][:, vi]; c = P.mean(1); t = mc.grip_target(part, Tp[fr], mc.feature_of(vi, REG) or f, c, MCLR)
            dist = np.linalg.norm(t - c, axis=1); rep_.setdefault('sole_to_pedal_cm', {})[f] = dict(mean=round(float(dist.mean() * 100), 2), max=round(float(dist.max() * 100), 2))
            for i, q in enumerate(fr):
                if (f, int(q)) in held: continue
                if dist[i] > (max(a.moving_max_dev, .4) if x.get('prescribed') else a.moving_max_dev): drop += 1; continue   # ramped (min_turn) controller -> the hand must travel around the handle
                out.append((f, int(q), t[i].tolist(), vi, P[i] + (t[i] - c[i])))
    rep_['dropped_far'] = drop; print(f'moving anchors [{tag}]', {g: r for g, r in rep_.items() if isinstance(r, dict) and 'rpm' in r}, rep_.get('sole_to_pedal_cm'), 'dropped', drop, flush=True)
    return out, rep_
def set_anchors():
    global AN_F, AN_G
    AN_F = torch.as_tensor([x[1] for x in ANCH], device=dev, dtype=torch.long); AN_V = {}
    for i, x in enumerate(ANCH): AN_V.setdefault(tuple(x[3]), []).append(i)
    AN_G = [(torch.as_tensor(list(k), device=dev), torch.as_tensor(v, device=dev), torch.tensor(np.stack([ANCH[i][4] for i in v]), dtype=torch.float32, device=dev)) for k, v in AN_V.items()]
if MOV:
    _mv, MOVREP['fit'] = moving_anchors(m['verts_world'], 'fit'); ANCH = ANCH_STATIC + _mv
set_anchors()
SL = [(torch.as_tensor(vi, device=dev), a0, b0) for _, a0, b0, vi in SLIP]
print('contact anchors', sorted({(x[0], min(y[1] for y in ANCH if y[0] == x[0]), max(y[1] for y in ANCH if y[0] == x[0])) for x in ANCH}), 'no-slip', [(f, a0, b0) for f, a0, b0, _ in SLIP], 'dropped', len(DROPPED_ANCH), flush=True)
def contact_terms(V):
    an = torch.zeros(len(ANCH), device=dev); sl = torch.zeros(0, device=dev)
    for vi, idx, tv in AN_G: an = an.index_put((idx,), (V[AN_F[idx]][:, vi] - tv).norm(dim=-1).mean(-1))
    if SL: sl = torch.cat([(lambda c: (c[1:] - c[:-1]).norm(dim=-1).mean(-1))(V[a0:b0 + 1][:, vi]) for vi, a0, b0 in SL])
    return torch.cat([an, SURFACE.distances(V)]), sl
# ---------------------------------------------------------------- 3a scene limb crossings (crossing_segments copied from refine_motion_collision.py)
scn = trimesh.load(a.scene or O / 'motion_fit/scene_static.ply', process=False)
if isinstance(scn, trimesh.Scene): scn = trimesh.util.concatenate(tuple(scn.geometry.values()))
CROSS_SCENE = pose_metric.Scene(scn.vertices, scn.faces); _ctg = {}
CROSS_JOINTS = CrossingJoints(m['verts_world'].shape[1], dev)
for fr in dec.get('frames', []):
    for c in fr.get('contacts', []):
        if c.get('target_world'): _ctg.setdefault(c['feature'], []).append(c['target_world'])
CROSS_LIVE = [(e['feature'], int(e['active_interval'][0]), int(e['active_interval'][1])) for e in dec.get('contact_episodes', [])]
def crossing_segments(Jn):
    """Jn [n, >=22, 3] joints (numpy) -> segments [dict(limb, bone, a, b, frames [(f, weight)], s, p0, n)]."""
    from self_collision_policy import region
    per = {}
    for f in range(n):
        targets = [np.asarray(t, float) for ft, a0, b0 in CROSS_LIVE if a0 <= f <= b0 for t in _ctg.get(ft, [])]
        for limb, chain in pose_metric.CHAINS.items():
            near = [q for q, ft in ((np.asarray(t, float), ft) for ft, a0, b0 in CROSS_LIVE if a0 <= f <= b0 for t in _ctg.get(ft, [])) if region(ft) == limb]
            for index, (a_, b_) in enumerate(zip(chain, chain[1:])):
                A, B = Jn[f, a_], Jn[f, b_]; L = float(np.linalg.norm(B - A))
                for t, fi in pose_metric.limb_segment_hits(CROSS_SCENE, A, B, chain, index, faces=True):
                    P = A + (B - A) / L * t
                    if any(np.linalg.norm(P - q) <= pose_metric.CROSSING_CONTACT_M for q in near): continue
                    per.setdefault((limb, a_, b_), []).append((f, t / L, P, fi)); break
    segs = []
    for (limb, a_, b_), hits in per.items():
        hits.sort(key=lambda h: h[0]); runs = [[hits[0]]]
        for h in hits[1:]:
            (runs[-1].append(h) if h[0] - runs[-1][-1][0] <= 2 else runs.append([h]))
        for r in runs:
            f, f0, P, fi = min(r, key=lambda h: h[1])   # the frame with the most of the bone past the surface
            Tr = CROSS_SCENE.P[CROSS_SCENE.F[fi]]; nv = np.cross(Tr[1] - Tr[0], Tr[2] - Tr[0]); nv /= max(np.linalg.norm(nv), 1e-12)
            if (Jn[f, a_] - P) @ nv < 0: nv = -nv
            lo, hi = r[0][0], r[-1][0]; R = a.crossing_ramp; fw = []
            for g in range(max(0, lo - R), min(n - 1, hi + R) + 1):
                d_ = lo - g if g < lo else g - hi if g > hi else 0
                fw.append((g, 1. if d_ == 0 else .5 * (1 + np.cos(np.pi * d_ / (R + 1)))))
            segs.append(dict(limb=limb, bone=pose_metric.BONE_NAMES[(a_, b_)], a=a_, b=b_, frames=fw, s=[f0 + (1 - f0) * q for q in (.25, .5, .75, 1.)],
                             p0=T(P), n=T(nv), hit_frames=[int(h[0]) for h in r], span=[lo + 1, hi + 1]))
    return segs

def crossing_loss(J, segs, base_inv):
    if not segs: return torch.zeros((), device=dev)
    terms = []
    for c in segs:
        fr = torch.as_tensor([g for g, _ in c['frames']], device=dev); w = T(crossing_weights(c, base_inv, a.new_crossing_multiplier))
        A, B = J[fr, c['a']], J[fr, c['b']]; pts = torch.stack([A + (B - A) * s_ for s_ in c['s']], 1)
        terms.append((w[:, None] * torch.relu(a.crossing_margin - ((pts - c['p0']) * c['n']).sum(-1)) ** 2).sum())
    return torch.stack(terms).sum() / n
# ---------------------------------------------------------------- 4 forbidden plan contact pairs Same pair geometry as
# refine_motion_collision.py (plan_locks localizers -> scan points of the object part; body region mask; signed clearance along the nearest
# body vertex normal) but ONLY inside the pair's own video frames (its plan phases, contact_decisions forbidden_episodes intervals) -- no
# strict collision of the object part elsewhere.
sys.path.insert(0, str(ROOT / 'hsi')); import plan_locks as pl
if a.w_forbidden is None: a.w_forbidden = pl.forbidden_weight_mult() * a.w_motion
FB, FBREP = [], {}
if a.w_forbidden > 0 and pl.forbidden_enabled() and dec.get('forbidden_episodes'):
    SV = np.asarray(scn.vertices); CAND = torch.nonzero(model.lbs_weights[:, [0, 1, 2, 3, 4, 5, 6, 9]].sum(1) > .2).squeeze(1); FACES = model.faces_tensor.long()
    for f in dec['forbidden_episodes']:
        fr = sorted({q for a0, b0 in f['intervals'] for q in range(max(0, a0), min(n - 1, b0) + 1)})
        loc = np.asarray(f.get('localizer_points') or [], float).reshape(-1, 3)
        if not fr or not len(loc): print('forbidden', f['id'], 'skipped: no frames' if not fr else 'skipped: no localizer', flush=True); continue
        idx = pl.object_points(SV, loc, cap=2000)
        if not len(idx): print('forbidden', f['id'], 'no object points', flush=True); continue
        FB.append((f['id'], T(SV[idx]), torch.as_tensor(pl.body_mask(f['body_parts'], model.lbs_weights.shape[0]), device=dev), torch.as_tensor(fr, device=dev)))
        FBREP[f['id']] = dict(body_parts=f['body_parts'], surface_ids=f.get('surface_ids'), phases=f.get('phases'), intervals=f['intervals'], frames=len(fr), object_points=int(len(idx)))
def _vnormals(Vb):
    t = Vb[:, FACES]; fn = torch.cross(t[:, :, 1] - t[:, :, 0], t[:, :, 2] - t[:, :, 0], dim=-1); nv = torch.zeros_like(Vb)
    for k in range(3): nv.index_add_(1, FACES[:, k], fn)
    return nv / nv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
def forbidden_clear(V):
    """per pair: (n) squared clearance violation summed over object points, (n) min signed clearance (m; inf outside its frames)."""
    out = []
    for fid_, P, vm, fr in FB:
        loss = torch.zeros(n, device=dev); mn = torch.full((n,), float('inf'), device=dev)
        for i in range(0, len(fr), 16):
            q = fr[i:i + 16]; Vq = V[q]
            with torch.no_grad():
                d = torch.cdist(P[None].expand(len(q), -1, -1), Vq[:, CAND]); dmin, j = d.min(-1); nn = CAND[j]; Nq = _vnormals(Vq.detach())
                ok = vm[nn] & (dmin < pl.NEAR_M); nq = torch.gather(Nq, 1, nn[..., None].expand(-1, -1, 3))
            vq = torch.gather(Vq, 1, nn[..., None].expand(-1, -1, 3)); sgn = ((P[None] - vq) * nq).sum(-1)
            viol = torch.relu(pl.CLEARANCE_M - sgn) * ok
            loss = loss.index_put((q,), (viol ** 2).sum(1)); mn = mn.index_put((q,), torch.where(ok, sgn.detach(), torch.full_like(sgn, float('inf'))).min(1).values)
        out.append((loss, mn))
    return out
UNPIN = []
if FB:
    with torch.no_grad():
        for (fid, *_), (_, mn) in zip(FB, forbidden_clear(run()[0])):
            FBREP[fid]['before'] = dict(min_clearance_cm=round(float(mn.min()) * 100, 2), frames_inside=int((mn < 0).sum()), frames_within_clearance=int((mn < pl.CLEARANCE_M).sum()))
            if a.forbidden_unpin:
                for k in m['keyframe_video_frames']:
                    if float(mn[int(k)]) < pl.CLEARANCE_M: UNPIN.append(int(k)); free[int(k)] = 1
    UNPIN = sorted(set(UNPIN)); print('forbidden pairs', json.dumps(FBREP), 'unpinned keyframes', UNPIN, 'w_forbidden', a.w_forbidden, flush=True)
# ---------------------------------------------------------------- 3b limbs inside each other (cross-body self collision)
SELF_CONFIG = json.loads(pose_metric.config_path().read_text())
SELF = NativeMotionSelfCollision(model.faces, model.lbs_weights.detach().cpu().numpy(), SELF_CONFIG, dev, .05 if a.w_limb_self > 0 else 0.)
acc_sub = torch.nonzero((model.lbs_weights[:, [20, 21] + list(range(25, 55))].sum(1) < .5) & (model.lbs_weights[:, [7, 8, 10, 11]].sum(1) < .5) & (torch.arange(10475, device=dev) % 3 == 0)).squeeze(1)   # = refine_motion_collision acc samples (no hands / feet)
with torch.no_grad(): V0, J0 = run(); SELF_BEFORE = SELF.metrics(V0)
J0b = J0[:, :22].detach()
BASE_SEGS = crossing_segments(CROSS_JOINTS(V0).detach().cpu().numpy()); BASE_INV = crossing_inventory(BASE_SEGS); SEGS = BASE_SEGS; LOG = []
print('crossings before', [(c['limb'], c['bone'], c['span']) for c in BASE_SEGS], '| self collision before: max excess cm', round(SELF_BEFORE['max_excess_depth_cm'], 2), flush=True)
KFW = torch.zeros(n - 2, device=dev)   # keyframe smoothing window; dd index i = frame i+1
for _k in m['keyframe_video_frames']:
    KFW[max(0, int(_k) - a.kf_smooth_window - 1):max(0, min(n - 2, int(_k) + a.kf_smooth_window))] = 1
opt = torch.optim.Adam([d_tr, d_go, d_bp], lr=a.lr); dd = lambda x: x[2:] - 2 * x[1:-1] + x[:-2]
for it in range(a.iters + (a.moving_iters2 if MOV else 0)):
    if MOV and it == a.iters:   # re-fit the crank on the refined motion, then --moving-iters2 more iterations
        with torch.no_grad(): _mv, MOVREP['refined_pass1'] = moving_anchors(run()[0].cpu().numpy(), 'refined pass 1')
        ANCH = ANCH_STATIC + _mv; set_anchors()
    opt.zero_grad(); V, J = run()
    an, sl = contact_terms(V); hc = (an ** 2).mean() if len(an) else V.sum() * 0; sc = (sl ** 2).mean() if len(sl) else V.sum() * 0
    rs = (dd(free * d_tr) ** 2).sum(1).mean() + a.rs_rot * ((dd(free * d_go) ** 2).sum(1).mean() + (dd(free * d_bp) ** 2).sum(1).mean())
    acc = ((V[2:] - 2 * V[1:-1] + V[:-2])[:, acc_sub] ** 2).sum(-1).mean()
    prior = (d_tr ** 2).sum(1).mean() + .1 * (d_go ** 2).sum(1).mean() + .02 * (d_bp ** 2).sum(1).mean()
    Jcross = CROSS_JOINTS(V)
    if it % a.crossing_refresh == 0 and it > 0: SEGS = crossing_segments(Jcross.detach().cpu().numpy()); LOG.append(dict(iteration=it, segments=[(c['limb'], c['bone'], c['span']) for c in SEGS]))
    cl = crossing_loss(Jcross, SEGS, BASE_INV); sf = SELF.loss(V, it)
    keep = (torch.relu((J[:, :22] - J0b).norm(dim=-1) - a.motion_tol) ** 2).sum(1).mean()
    fbl = sum(l.mean() for l, _ in forbidden_clear(V)) if FB else V.sum() * 0
    kfs = ((dd(J[:, :22]) ** 2).sum(-1).sum(-1) * KFW).sum() / KFW.sum().clamp(min=1) if a.kf_smooth_window > 0 else V.sum() * 0
    loss = a.w_forbidden * fbl + a.w_contact * hc + a.w_slip * sc + a.w_rsmooth * rs + a.w_acc * acc * 1e2 + a.w_prior * prior + a.w_crossing * cl + a.w_limb_self * sf + a.w_motion * keep + a.w_kf_smooth * kfs * 1e2
    loss.backward(); opt.step()
    if it % 100 == 0: print(f'it {it} contact {hc.item():.2e} slip {sc.item():.2e} rsmooth {rs.item():.2e} acc {acc.item():.2e} crossing {cl.item():.2e} ({len(SEGS)} seg) self {sf.item():.2e} motion {keep.item():.2e} forbidden {fbl.item():.2e}', flush=True)
with torch.no_grad():
    V, J = run(); out = a.out_dir or O / 'motion_fit'; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'motion_refined.npz', verts_world=V.cpu().numpy().astype(np.float32), transl=(base['transl'] + free * d_tr).cpu().numpy(),
                        global_orient=(base['global_orient'] + free * d_go).cpu().numpy(), body_pose=(base['body_pose'] + free * d_bp).cpu().numpy(),
                        left_hand_pose=m['left_hand_pose'], right_hand_pose=m['right_hand_pose'], betas=m['betas'], faces=m['faces'], keyframe_video_frames=m['keyframe_video_frames'])
    an0, sl0 = [x.cpu().numpy() * 100 for x in contact_terms(V0)]; an1, sl1 = [x.cpu().numpy() * 100 for x in contact_terms(V)]
    segs1 = crossing_segments(CROSS_JOINTS(V).cpu().numpy()); SELF_AFTER = SELF.metrics(V)
    Jr = model.J_regressor
    def jerk(X):
        Jt = torch.einsum('jv,fvc->fjc', Jr[[0, 4, 5, 7, 8]], X); a2 = (Jt[2:] - 2 * Jt[1:-1] + Jt[:-2]).norm(dim=-1) * 100
        return dict(pelvis_max=round(float(a2[:, 0].max()), 2), pelvis_mean=round(float(a2[:, 0].mean()), 3), legs_max=round(float(a2[:, 1:].max()), 2), legs_mean=round(float(a2[:, 1:].mean()), 3))
    sfx = lambda r: dict(max_excess_cm=round(r['max_excess_depth_cm'], 2), frames_over_tol=sum(x['max_excess_depth_cm'] > 0 for x in r['per_frame']),
                         worst_frame=max(r['per_frame'], key=lambda x: x['max_excess_depth_cm'])['frame'])
    dev_j = ((J[:, :22] - J0b).norm(dim=-1) * 100).cpu().numpy()
    dev_rep = dict(max_cm=round(float(dev_j.max()), 1), max_joint=int(dev_j.max(0).argmax()), max_frame=int(dev_j.max(1).argmax()), mean_cm=round(float(dev_j.mean()), 2),
                   frames_any_joint_over_10cm=int((dev_j.max(1) > 10).sum()), frames_any_joint_over_20cm=int((dev_j.max(1) > 20).sum()))
    met = dict(joint_deviation_from_fit=dev_rep, script='refine_motion_simple.py', terms=['contact anchor', 'smoothness', 'scene limb crossing', 'cross-body self collision'], penetration='not optimised (tolerated)',
               args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
               contact_gap_cm=dict(before_mean=round(float(an0.mean()), 2), before_max=round(float(an0.max()), 2), after_mean=round(float(an1.mean()), 2), after_max=round(float(an1.max()), 2)) if len(an1) else None,
               slip_cm_per_frame=dict(before_max=round(float(sl0.max()), 2), after_max=round(float(sl1.max()), 2)) if len(sl1) else None,
               crossing_segments=dict(before=[dict(limb=c['limb'], bone=c['bone'], frames=c['span']) for c in BASE_SEGS], after=[dict(limb=c['limb'], bone=c['bone'], frames=c['span']) for c in segs1], history=LOG),
               self_collision=dict(before=sfx(SELF_BEFORE), after=sfx(SELF_AFTER)), jerk_cm_per_frame2=dict(fit=jerk(V0), refined=jerk(V)),
               mean_shift_from_fit_cm=round(float((V - V0).norm(dim=-1).mean() * 100), 2), max_shift_from_fit_cm=round(float((V - V0).norm(dim=-1).max() * 100), 1))
    if len(an1):
        labels = [(x[0], x[1]) for x in ANCH] + SURFACE.labels(); i = int(np.argmax(an1)); met['worst_contact_gap'] = dict(part=labels[i][0], frame=labels[i][1], cm=round(float(an1[i]), 2))
    if FB:
        for (fid, *_), (_, mn) in zip(FB, forbidden_clear(V)):
            FBREP[fid]['after'] = dict(min_clearance_cm=round(float(mn.min()) * 100, 2), frames_inside=int((mn < 0).sum()), frames_within_clearance=int((mn < pl.CLEARANCE_M).sum()))
    met['kf_smoothing'] = dict(window=a.kf_smooth_window, weight=a.w_kf_smooth, joints=22, note='extra acceleration penalty +-window frames around every keyframe')
    met['forbidden_contacts'] = dict(w_forbidden=a.w_forbidden, clearance_m=pl.CLEARANCE_M, scope='pair phases only', unpinned_keyframes=UNPIN, pairs=FBREP)
    if MOV:
        _, MOVREP['refined'] = moving_anchors(V.cpu().numpy(), 'refined final')
        met['moving_contacts'] = dict(clearance_m=MCLR, iters2=a.moving_iters2, report=MOVREP)
    met['anchor_matching'] = ANCHOR_REPORT
    met['crossing_geometry'] = CROSS_JOINTS.report()
    (out / 'refine_metrics.json').write_text(json.dumps(met, indent=1)); print('REFINED_SIMPLE', json.dumps({k: v for k, v in met.items() if k not in ('args', 'crossing_segments')}), flush=True)
    print('crossings after', [(c['limb'], c['bone'], c['span']) for c in segs1], flush=True)
