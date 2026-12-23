"""Geometry scores of a motion in a draft case's scene (gvhmr env). Shared by the auto-constraint loop and the final report.
Collision, per frame and limb group: max of (scan points inside the body mesh, nearest-vertex + normal test; catches thin-shell parts the
SDF misses) and (scene-SDF depth of body vertices). During every contact episode, overlap near that contact's target is accepted:
seat/back (gluteal, back) up to SEAT_ALLOW_CM within SEAT_RADIUS, every other contact up to CONTACT_ALLOW_CM within CONTACT_RADIUS.
Contact: numerical patch distances retain DETACH_CM. contact_accounting.py counts verified successes over ALL expected feature/frame pairs,
including unsolved targets and unknown evidence; released contacts are excluded. Separate verified-only success and coverage are reported.
Base GEO = 50 * (1 - weighted depth/crossing rate) + contact % / 2.
motion_geometry_score.py aggregates continuous depth severity and crossing across frames AND body groups.
Motion GEO additionally subtracts the shared motion_support external-support penalty; original GEO is preserved as geo_100_before_support.
Seated body-region allowance:
with SUPPORT_REGION_ALLOW_CM > 0, in every frame with an active seat/backrest episode (support_regions.SEAT_RE: gluteal, back, thigh...)
gluteal / posterior-thigh / back vertices (align3d/smplx_support_regions.npz) and scan points nearest to them get max(target allowance,
SUPPORT_REGION_ALLOW_CM); the rest stays strict. The strict scores are kept (*_strict) and limb_pass_through_worst_cm reports the
non-support depth per limb group. Setting: env SUPPORT_REGION_ALLOW_CM.
Unified metric: with env ABC_UNIFIED_METRIC=1 (or Scorer(..., unified=True)) the per-frame
depth is align3d/pose_metric.collision with hsi/abc_config.json 'metric' -- the SAME definition as the keyframe gate and the
optimizer report: target allowances (seat/knee/back support 3 cm / 15 cm, any contact 2 cm / 10 cm, during the episodes), the seated region
allowance (6 cm, frames with an active seat/backrest episode), scan points within 15 cm. GEO formula unchanged; *_strict and
limb_pass_through_worst_cm are always reported in this mode; 'unified' in SETTINGS names the config.
Moving contact surfaces: an episode on a rotating asset
(pedal treads in the case's contact_surface_assets.json) is measured against the pedal box posed at the crank angle theta(t) estimated
from the scored motion itself (hsi/moving_contacts.py: both soles on one rigid crank, least squares + monotone smoothing),
not against the static scan (which has no pedals). A foot off the crank circle still fails (its pedal is where the crank fit puts it).
Env MOVING_CONTACT_SCORE=0 = old behaviour; the old static-scan number stays per episode as in_contact_pct_static.
Plan contact locks: the seated region allowance applies
only in frames of a seat episode whose plan contact is FIXED (episodes labelled by video_chain/apply_plan_locks.py; unlabelled episodes: the
hypothesis' plan must have a fixed seat contact), and forbidden pairs (video: contact_decisions 'forbidden_episodes'; draft: the plan's
forbidden_contacts over the draft phases) are reported separately: per pair the frames, frames with object points inside the forbidden body
region (violated) / within the 1.5 cm clearance, worst depth and minimum clearance (cm). GEO formula unchanged. PLAN_CONTACT_LOCKS=0 = old.
SDF crop: the draft
case's scene SDF is cropped to the keyframe bodies + 0.55 m, so a whole motion (frames between keyframes) can leave it. Before
every group_depth the bounds of the frames to score are compared with the grid; when they leave it, a motion-covering SDF is built with
align3d/build_scene_sdf.py (the same source scene as the stage SDF, build_report.json 'source_scene'; ROI = every 5th frame + the extreme
frames, vertices ::25, + the bounding-box corners; padding 0.55 m; pitch 1 cm, then 1.5 / 2 cm when the builder's 100 M cell cap would be
exceeded) and cached next to the stage SDF under <stage>/sdf_motion/<md5 of the bounds rounded outward to 5 cm>/scene_sdf.npz (reused when the
same bounds recur). The score dict records sdf_pitch_m and, after a rebuild, sdf_rebuilt {bounds, pitch, path, cached} + a WARN line. Only if
every build fails is the stage SDF queried with SceneSDF.query(outside='free') (off-grid vertices = free space; the scan-point-in-body test still
runs there) and frames_outside_sdf {count, first_frames (1-based), max_vertices} reports them. 'warnings' and frames_outside_sdf are always
present in the score dict. Nothing else in the metric changes.
"""
import json, os
from pathlib import Path
import numpy as np, torch, smplx, trimesh
_DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('GPU_GEOM', '1') != '0' else 'cpu'
from scipy.spatial import cKDTree
from motion_score.common import read
from hsi.motion_geometry_score import weighted_penetration, base_geo, settings as geometry_settings, VERSION as GEO_VERSION

DEEP_CM, DETACH_CM = 2.0, 2.0
SEAT_FEATS, SEAT_ALLOW_CM, SEAT_RADIUS, CONTACT_ALLOW_CM, CONTACT_RADIUS = ('gluteal', 'back'), 3.0, .15, 2.0, .10
NAMES = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot', 'neck',
         'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye', 'right_eye'] + ['left_hand'] * 15 + ['right_hand'] * 15
GROUPS = {'right_leg': (['right_hip', 'right_knee', 'right_ankle', 'right_foot'], 'right-foot'), 'left_leg': (['left_hip', 'left_knee', 'left_ankle', 'left_foot'], 'left-foot'),
          'right_arm': (['right_shoulder', 'right_elbow', 'right_wrist', 'right_hand'], 'right-hand'), 'left_arm': (['left_shoulder', 'left_elbow', 'left_wrist', 'left_hand'], 'left-hand'),
          'trunk': (['pelvis', 'spine1', 'spine2', 'spine3', 'neck', 'head', 'left_collar', 'right_collar'], 'hips')}
SUPPORT_REGION_ALLOW_CM = float(os.environ.get('SUPPORT_REGION_ALLOW_CM', 3.))   # on by default at 3 cm (= abc_config metric); 0 = off
SETTINGS = dict(deep_cm=DEEP_CM, detach_cm=DETACH_CM, seat_feats=SEAT_FEATS, seat_allow_cm=SEAT_ALLOW_CM, seat_radius_m=SEAT_RADIUS,
                contact_allow_cm=CONTACT_ALLOW_CM, contact_radius_m=CONTACT_RADIUS)
SETTINGS['motion_geo'] = dict(version=GEO_VERSION, **geometry_settings())
if SUPPORT_REGION_ALLOW_CM > 0: SETTINGS['support_region_allow_cm'] = SUPPORT_REGION_ALLOW_CM
UNIFIED = os.environ.get('ABC_UNIFIED_METRIC', '1') == '1'   # default ON; env =0 restores the old behaviour.
MOVING_SCORE = os.environ.get('MOVING_CONTACT_SCORE', '1') != '0'
if MOVING_SCORE: SETTINGS['moving_contacts'] = 'posed pedal at theta(t) from the motion (moving_contacts.py)'


CROSSING_CM = 3.0   # depth a limb crossing counts as in the group depth (> DEEP_CM; = the gate's scene_cm)


def allowance(feature): return (SEAT_ALLOW_CM, SEAT_RADIUS) if feature in SEAT_FEATS else (CONTACT_ALLOW_CM, CONTACT_RADIUS)




class Scorer:
    def __init__(self, case, region_allow_cm=None, unified=None):
        from scene_sdf import SceneSDF
        self.case = case; self.region_cm = SUPPORT_REGION_ALLOW_CM if region_allow_cm is None else float(region_allow_cm)
        self.unified = UNIFIED if unified is None else bool(unified)
        if self.unified:   # pose_metric.py + abc_config.json 'metric' (region allowance from the config, not the env)
            import pose_metric
            self.pm = pose_metric; self.M = pose_metric.metric_config(); self.region_cm = self.M['support_region_allowance_cm']
        self.bm = smplx.SMPLX(case.model_path, gender=case.gender, ext='npz', use_pca=False, num_betas=10, flat_hand_mean=True).eval()
        self.part = np.array([NAMES[j] for j in self.bm.lbs_weights.numpy().argmax(1)]); self.gidx = {g: np.isin(self.part, ps) for g, (ps, _) in GROUPS.items()}
        self.scn = trimesh.load(case.scene_mesh, process=False); self.sdf = self.sdf0 = SceneSDF(case.scene_sdf, device=_DEV)   # GPU (was cpu)
        rep = Path(case.scene_sdf).parent / 'build_report.json'   # the stage SDF's source scene + cache dir of motion-covering rebuilds
        self.sdf_scene = (read(rep).get('source_scene') if rep.exists() else None) or case.scene_mesh; self.sdf_cache = Path(case.scene_sdf).parent.parent / 'sdf_motion'
        self.sdf_event = None; self.sdf_mode = 'raise'; self.sdf_warnings = []; self.outside = []; self._q_outside = None
        import gpu_geom; self.surf = gpu_geom.tree(np.concatenate([self.scn.vertices, self.scn.triangles_center]))   # GPU nearest point
        dec = case.episodes(); self.eps = dec['contact_episodes']; self.tg = {}
        for fr in dec['frames']:
            for c in fr['contacts']:
                if c.get('target_world'): self.tg.setdefault(c['feature'], []).append(c['target_world'])
        self.reg = read(case.patches); self.man = None; self.crank = None
        if MOVING_SCORE:   # pedals posed at the crank angle read off the motion
            import moving_contacts as mc
            mp = mc.find_manifest(getattr(case, 'hypothesis', None), scene_assets=getattr(case, 'scene_assets', None), draft_dir=getattr(case, 'draft_dir', None))
            if mp:
                self.mc = mc; self.man = read(mp); self.mparts = mc.moving_parts(self.man)
                self.mclr = mc.clearance_of(mp.parent, list(self.mparts))
        if self.region_cm > 0:
            import support_regions   # align3d (lazy, like scene_sdf)
            self.sup = support_regions.load(None, self.bm.lbs_weights.shape[0])['support'].astype(bool); self.is_seat = support_regions.is_seat
        if self.unified:
            self.regions = self.pm.load_regions(self.bm.lbs_weights.shape[0]); self.pscene = self.pm.Scene(self.scn.vertices)
            SETTINGS['unified'] = dict(metric=self.M['version'], config=str(self.pm.config_path()), deep_cm=self.M['geo']['deep_cm'])
        self._init_locks(dec)
        from motion_contact_surface import case_records
        from native_motion_self_collision import NativeMotionSelfCollision
        import pose_metric
        self.surface_decisions = dec; self.surface_records = case_records(case)
        self.surface_terms = None
        self.self_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.self_collision = NativeMotionSelfCollision(self.bm.faces, self.bm.lbs_weights.detach().numpy(),
            read(pose_metric.config_path()), self.self_device)
        # the keyframe gate's limb crossings per frame (pose_metric.limb_crossings; a crossing frame counts as a collision frame in GEO)
        # and, in the frames of a self-contact episode, the region pair it joins is exempt from cross-body self collision
        # (self_collision_policy.exempt_pairs)
        self.cscene = pose_metric.Scene(self.scn.vertices, self.scn.faces)
        from self_collision_policy import exempt_pairs
        self.self_exempt = [(int(e['active_interval'][0]), int(e['active_interval'][1]), exempt_pairs([dict(body_part=e['feature'], target_body_feature=e['target_body_feature'])]))
                            for e in self.eps if e.get('target_body_feature')]

    def _init_locks(self, dec):
        """plan contact locks: labels of the case's hypothesis + forbidden pairs as (id, frames, object points | None, body mask, info)."""
        import plan_locks as pl
        self.pl = pl; self.locks = pl.load(getattr(self.case, 'hypothesis', None)) if pl.enabled() else None; self.forb = []; self.dec_locked = bool(dec.get('plan_locks'))
        if not pl.forbidden_enabled(): return
        src = [(f, f['intervals'], np.asarray(f.get('localizer_points') or [], float).reshape(-1, 3)) for f in dec.get('forbidden_episodes', [])] if dec.get('plan_locks') else []
        if not src and self.locks and self.locks['forbidden'] and getattr(self.case, 'draft_dir', None) and (Path(self.case.draft_dir) / 'frame_specs.json').exists():
            for f in self.locks['forbidden']: src.append((f, pl.draft_intervals(f['phases'], self.case.draft_dir), pl.localizers(f, dec, None, self.case.hypothesis)[0]))
        for f, iv, loc in src:
            idx = pl.object_points(self.scn.vertices, loc, cap=3000) if len(loc) else None
            self.forb.append((f['id'], [q for a, b in iv for q in range(a, b + 1)], None if idx is None else np.asarray(self.scn.vertices)[idx],
                              pl.body_mask(f['body_parts'], self.bm.lbs_weights.shape[0]), dict(body_parts=f['body_parts'], surface_ids=f.get('surface_ids'), intervals=iv)))
        if self.forb: SETTINGS['forbidden_contacts'] = dict(clearance_cm=pl.CLEARANCE_M * 100, object_radius_m=pl.LOCAL_RADIUS_M, body_dilate_m=pl.DILATE_M)

    def seat_ok(self, e):
        """seat episode that turns on the seated region allowance."""
        import support_regions
        if not support_regions.is_seat(e.get('feature')): return False
        if not self.pl.enabled(): return True
        if 'plan_lock' in e: return e['plan_lock'] == 'fixed'
        return self.pl.seat_allowance(self.locks)

    def forbidden(self, Vs):
        """per forbidden pair: frames, violated (object point inside the body region), within clearance, worst depth / min clearance (cm)."""
        out = []
        for fid, frames, P, vm, info in self.forb:
            mins = []
            for f in frames:
                if f >= len(Vs): continue
                V = np.asarray(Vs[f], float); Q = P if P is not None else self.scn.vertices[np.all((self.scn.vertices > V.min(0) - .05) & (self.scn.vertices < V.max(0) + .05), 1)]
                c = self.pl.clearance(V, np.asarray(self.bm.faces, int), Q, vm); mins.append((f, c['min_m']))
            v = [(f, m) for f, m in mins if m is not None]; mn = min((m for _, m in v), default=None)
            out.append(dict(id=fid, **info, localized=P is not None, frames=len(mins), frames_violated=sum(m < 0 for _, m in v), frames_within_clearance=sum(m < self.pl.CLEARANCE_M for _, m in v),
                            worst_depth_cm=round(max(0., -mn) * 100, 1) if mn is not None else 0., min_clearance_cm=None if mn is None else round(mn * 100, 1),
                            violated_frames=[f for f, m in v if m < 0]))
        return out

    def verts(self, path):
        m = np.load(path)
        if 'verts_world' in m.files: return m['verts_world']
        if not hasattr(self, '_bm_dev'):   # whole-motion SMPL-X forward on the GPU (self.bm stays the CPU reference for its buffers)
            import copy; self._bm_dev = copy.deepcopy(self.bm).to(_DEV)
        n = len(m['transl']); Z = lambda d: torch.zeros(n, d, device=_DEV); T = lambda k: torch.as_tensor(m[k], dtype=torch.float32, device=_DEV)
        with torch.no_grad(): return self._bm_dev(betas=Z(10), transl=T('transl'), global_orient=T('global_orient'), body_pose=T('body_pose'), left_hand_pose=Z(45),
                                             right_hand_pose=Z(45), jaw_pose=Z(3), leye_pose=Z(3), reye_pose=Z(3), expression=Z(10)).vertices.cpu().numpy()

    # ---- SDF crop --------------
    SDF_PITCHES, SDF_PAD, SDF_CAP, SDF_KEY_M = (.01, .015, .02), .55, 100_000_000, .05

    @staticmethod
    def _covers(sdf, lo, hi):
        o = sdf.origin.cpu().numpy(); return bool((lo >= o - 1e-6).all() and (hi <= o + sdf.extent.cpu().numpy() + 1e-6).all())

    def _ensure_sdf(self, Vs, frames=None):
        """self.sdf = a scene SDF whose grid covers the frames to score: the stage SDF when it does, else a cached / freshly built motion-covering
        SDF (build_scene_sdf.py as motion_score/refine.py: gvhmr env subprocess, compute node, ~0.5-2 min), else (every build failed) the
        stage SDF with self.sdf_mode='free'. Sets self.sdf_event (None | dict for the score) and self.sdf_warnings."""
        import hashlib, itertools, os, shutil, subprocess, time
        import hsi_paths
        from motion_score.common import env_for, ROOT
        self.sdf_event = None; self.sdf_mode = 'raise'; self.sdf_warnings = []
        idx = list(range(len(Vs))) if frames is None else sorted({int(f) for f in frames if 0 <= int(f) < len(Vs)})
        if not idx: return
        mins = np.array([np.asarray(Vs[f]).min(0) for f in idx], float); maxs = np.array([np.asarray(Vs[f]).max(0) for f in idx], float); lo, hi = mins.min(0), maxs.max(0)
        if self._covers(self.sdf0, lo, hi): self.sdf = self.sdf0; return
        cell = np.concatenate([np.floor(lo / self.SDF_KEY_M), np.ceil(hi / self.SDF_KEY_M)]).astype(int); key = hashlib.md5(','.join(map(str, cell)).encode()).hexdigest()[:12]
        cd = self.sdf_cache / key; bounds = dict(lo=np.round(lo, 3).tolist(), hi=np.round(hi, 3).tolist(), key_cells_5cm=cell.tolist())
        if self.sdf is not self.sdf0 and self._covers(self.sdf, lo, hi):
            self.sdf_event = dict(bounds=bounds, pitch=round(float(self.sdf.pitch), 4), path=str(self.sdf.path), cached=True); return
        if not (cd / 'scene_sdf.npz').exists():
            ext = sorted({idx[i] for i in np.concatenate([mins.argmin(0), maxs.argmax(0)])} | set(idx[::5]) | {idx[-1]})
            roi = np.concatenate([np.asarray(Vs[f])[::25] for f in ext] + [np.array(list(itertools.product(*zip(lo, hi))))]).astype(np.float32)
            tmp = self.sdf_cache / f'{key}.tmp_{os.getpid()}'; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
            np.savez(tmp / 'roi_pose.npz', verts_world=roi[None]); errs = []; t0 = time.time()
            for pitch in self.SDF_PITCHES:
                glo, ghi = np.floor((lo - self.SDF_PAD) / pitch) * pitch, np.ceil((hi + self.SDF_PAD) / pitch) * pitch; cells = int(np.prod(np.rint((ghi - glo) / pitch) + 1))
                if cells > self.SDF_CAP: errs.append(f'pitch {pitch}: {cells / 1e6:.0f} M cells > {self.SDF_CAP / 1e6:.0f} M'); continue
                od = tmp / f'pitch_{pitch}'
                try:
                    with open(tmp / 'build.log', 'a') as lg:
                        subprocess.run([hsi_paths.python('gvhmr'), 'build_scene_sdf.py', '--scene', str(self.sdf_scene), '--pose', str(tmp / 'roi_pose.npz'), '--output-dir', str(od),
                                        '--pitch', str(pitch), '--padding', str(self.SDF_PAD)], cwd=ROOT / 'align3d', env=env_for(), stdout=lg, stderr=subprocess.STDOUT, check=True)
                    if not (od / 'scene_sdf.npz').exists(): raise RuntimeError('builder wrote no scene_sdf.npz')
                    (od / 'roi_bounds.json').write_text(json.dumps(dict(bounds, pitch_m=pitch, source_scene=str(self.sdf_scene), stage_sdf=str(self.sdf0.path), frames=len(idx),
                                                                        roi_points=len(roi), build_seconds=round(time.time() - t0, 1)), indent=1))
                    shutil.move(str(tmp / 'build.log'), str(od / 'build.log')); shutil.move(str(tmp / 'roi_pose.npz'), str(od / 'roi_pose.npz'))
                    if (cd / 'scene_sdf.npz').exists(): shutil.rmtree(od, ignore_errors=True)   # another process built the same key meanwhile
                    else: os.replace(od, cd)
                    break
                except Exception as e:
                    tail = ''.join((tmp / 'build.log').read_text().splitlines(True)[-3:]).strip() if (tmp / 'build.log').exists() else ''
                    errs.append(f'pitch {pitch}: {type(e).__name__}: {str(e)[-200:]} {tail[-300:]}'.strip())
            shutil.rmtree(tmp, ignore_errors=True)
            if not (cd / 'scene_sdf.npz').exists():   # last resort: free space off the stage grid, counted in frames_outside_sdf
                self.sdf = self.sdf0; self.sdf_mode = 'free'
                self.sdf_warnings.append(f'motion leaves the scene SDF crop (bounds {bounds["lo"]}..{bounds["hi"]}) and the SDF rebuild failed ({"; ".join(errs)}): off-grid vertices scored as free space')
                print('WARN score:', self.sdf_warnings[-1][:400], flush=True); return
            cached = False
        else: cached = True
        self.sdf = type(self.sdf0)(cd / 'scene_sdf.npz', device=_DEV); self.sdf_event = dict(bounds=bounds, pitch=round(float(self.sdf.pitch), 4), path=str(self.sdf.path), cached=cached)
        self.sdf_warnings.append(f'motion leaves the stage SDF crop: scored with the {"cached" if cached else "rebuilt"} motion-covering SDF {cd.name} (pitch {self.sdf.pitch} m)')
        print('WARN score:', self.sdf_warnings[-1], flush=True)

    def _sdf(self, V, f):
        """signed scene SDF of frame f's vertices (self.sdf from _ensure_sdf); a frame with off-grid vertices is noted in self.outside [(f, n)].
        Off-grid vertices only remain after _ensure_sdf when every rebuild failed (sdf_mode 'free') or by float32 rounding at the grid edge:
        they are free space and counted, never a raise. motion_tools.ops runs with the stage's
        optimization/source_snapshot first on PYTHONPATH, whose scene_sdf.py may predate query(outside=): same semantics emulated here."""
        import inspect
        sdf = self.sdf; P = torch.as_tensor(V, dtype=torch.float32, device=sdf.origin.device)
        if self._q_outside is None: self._q_outside = 'outside' in inspect.signature(type(sdf).query).parameters
        if self._q_outside:
            try: s = sdf.query(P, outside=self.sdf_mode)
            except ValueError: s = sdf.query(P, outside='free')
            k = int(sdf.last_outside_count)
        else:
            off = ((2 * (P - sdf.origin) / sdf.extent - 1).abs() > 1 + 1e-6).any(-1); k = int(off.sum())
            s = sdf.query(torch.where(off[:, None], torch.minimum(torch.maximum(P, sdf.origin + 1e-4), sdf.origin + sdf.extent - 1e-4), P)) if k else sdf.query(P)
            if k: s = torch.where(off, torch.full_like(s, max(float(sdf.grid.max()), 1.)), s)
        if k: self.outside.append((int(f), k))
        return s.detach().cpu().numpy()

    def _allow(self, X, act):
        a = np.zeros(len(X))
        for ft, T in act:
            cm, rad = allowance(ft); a = np.maximum(a, np.where(cKDTree(np.asarray(T)).query(X)[0] < rad, cm / 100, 0.))
        return a

    def group_depth(self, Vs, frames=None):
        from native_motion_self_collision import combine_scene_depth
        G, raw = self._scene_group_depth(Vs, frames)
        self.G_scene = G.copy()
        sr = self.self_collision.metrics(torch.as_tensor(np.asarray(Vs), dtype=torch.float32, device=self.self_device), frames)
        if self.self_exempt:
            from self_collision_policy import exempt_report_pair
            tol = 100 * float(sr['tolerance_m']); exempted = 0
            for row in sr['per_frame']:
                ex = [p for a0, b0, ps in self.self_exempt if a0 <= row['frame'] <= b0 for p in ps]
                if not ex: continue
                keep = [p for p in row['pairs'] if not exempt_report_pair(p['pair'], ex)]; exempted += len(row['pairs']) - len(keep)
                row['pairs'] = keep; row['max_depth_cm'] = max((p['max_depth_cm'] for p in keep), default=0.); row['max_excess_depth_cm'] = max(0., row['max_depth_cm'] - tol)
            sr['max_depth_cm'] = max((r['max_depth_cm'] for r in sr['per_frame']), default=0.); sr['max_excess_depth_cm'] = max((r['max_excess_depth_cm'] for r in sr['per_frame']), default=0.)
            sr['self_contact_exempt'] = dict(intervals=[[a0 + 1, b0 + 1, ps] for a0, b0, ps in self.self_exempt], pairs_removed=exempted)
        self.self_report = sr
        G = combine_scene_depth(G, sr, GROUPS)
        if self.region_cm > 0 or self.unified:
            self.G_strict = combine_scene_depth(self.G_strict, dict(sr, tolerance_m=0.), GROUPS)
        for row in sr['per_frame']: raw[row['frame']] = max(raw[row['frame']], row['max_depth_cm'])
        # a limb bone through the scan counts as a CROSSING_CM-deep penetration of that limb group in that frame, so segments, the
        # auto-constraint picks / source checks / gains and GEO all see it
        self.G_nocross = G.copy(); self._cross = self.crossings(Vs, frames)
        for f, xs in enumerate(self._cross):
            for x in xs:
                if x['limb'] in GROUPS: gi = list(GROUPS).index(x['limb']); G[f, gi] = max(G[f, gi], CROSSING_CM)
        return G, raw

    def _scene_group_depth(self, Vs, frames=None):
        """[n, groups] penetration depth (cm) after the contact allowances, and the raw per-frame max (cm). frames: only these (others stay 0)."""
        self.outside = []; self._ensure_sdf(Vs, frames)   # SDF covering these frames (rebuilt around the motion when the stage crop is left)
        if self.unified: return self._group_depth_unified(Vs, frames)
        n = len(Vs); G = np.zeros((n, len(GROUPS))); raw = np.zeros(n)
        live = [(e['feature'], int(e['active_interval'][0]), int(e['active_interval'][1])) for e in self.eps if e['feature'] in self.tg]
        seat = [(int(e['active_interval'][0]), int(e['active_interval'][1])) for e in self.eps if self.region_cm > 0 and self.seat_ok(e)]
        if self.region_cm > 0: self.G_strict = np.zeros_like(G); self.L = np.zeros_like(G)   # strict G, non-support (limb pass-through) depth
        for f in (range(n) if frames is None else frames):
            V = Vs[f]; body = trimesh.Trimesh(V, self.bm.faces, process=False)
            P = self.scn.vertices[np.all((self.scn.vertices > V.min(0) - .02) & (self.scn.vertices < V.max(0) + .02), 1)]
            d, nn = cKDTree(V).query(P); ins = (((P - V[nn]) * body.vertex_normals[nn]).sum(1) < -.005) & (d < .2)
            sd = -self._sdf(V, f)   # SDF from _ensure_sdf
            raw[f] = 100 * max(float(d[ins].max()) if ins.any() else 0., float(sd.max()), 0.)
            act = [(ft, self.tg[ft]) for ft, a0, b0 in live if a0 <= f <= b0]
            d0, sd0 = d, sd; aP, aV = np.zeros(len(P)), np.zeros(len(V))
            if act: aP, aV = self._allow(P, act), self._allow(V, act); d = d - aP; sd = sd - aV
            G[f] = self._groups(d, sd, nn, ins)
            if self.region_cm > 0:
                self.G_strict[f] = G[f]; self.L[f] = self._groups(d, np.where(self.sup, 0., sd), nn, ins & ~self.sup[nn])
                if any(a0 <= f <= b0 for a0, b0 in seat):
                    r = self.sup * self.region_cm / 100; G[f] = self._groups(d0 - np.maximum(aP, r[nn]), sd0 - np.maximum(aV, r), nn, ins)
        return G, raw

    def _group_depth_unified(self, Vs, frames=None):
        """per-frame pose_metric.collision (the unified metric); G = region-aware depth per group, G_strict / L as above."""
        n = len(Vs); G = np.zeros((n, len(GROUPS))); raw = np.zeros(n); self.G_strict = np.zeros_like(G); self.L = np.zeros_like(G)
        live = [(e['feature'], int(e['active_interval'][0]), int(e['active_interval'][1])) for e in self.eps if e['feature'] in self.tg]
        seat = [(int(e['active_interval'][0]), int(e['active_interval'][1])) for e in self.eps if self.seat_ok(e)]
        for f in (range(n) if frames is None else frames):
            V = np.asarray(Vs[f], np.float64); body = trimesh.Trimesh(V, self.bm.faces, process=False)
            sdf = self._sdf(V, f)   # SDF from _ensure_sdf
            groups = [(ft, self.tg[ft]) for ft, a0, b0 in live if a0 <= f <= b0]
            col = self.pm.collision(V, self.bm.faces, self.pscene, sdf, [], self.M, self.regions, seated=any(a0 <= f <= b0 for a0, b0 in seat),
                                    normals=body.vertex_normals, target_groups=groups)
            nn, ins, sup = col['nn'], col['inside'], self.regions['support'].astype(bool)
            raw[f] = self.pm.frame_depth_cm(col)[1]
            G[f] = self._groups(col['scan_ex'], col['sdf_ex'], nn, col['scan_ex'] > 0)
            self.G_strict[f] = self._groups(col['scan_raw'], col['sdf_raw'], nn, ins)
            self.L[f] = self._groups(col['scan_raw'], np.where(sup, 0., col['sdf_raw']), nn, ins & ~sup[nn] if len(nn) else ins)
        return G, raw

    def moving_targets(self, e):
        """[n_draft_frames, 3] target of a moving-object contact per draft frame (frame_specs contacts by id; nearest earlier frame fills gaps)."""
        if not hasattr(self, '_fs'):
            # KCase.draft or ChainCase.draft_dir
            dd = Path(self.case.draft).parent if getattr(self.case, 'draft', None) else getattr(self.case, 'draft_dir', None)
            fp = Path(dd) / 'frame_specs.json' if dd else None; self._fs = json.loads(fp.read_text()) if fp is not None and fp.exists() else None
        if not self._fs or not e.get('contact_id'): return None
        out, last = [], None
        for fr in self._fs:
            c = next((x for x in fr.get('contacts', []) if x.get('id') == e['contact_id'] and x.get('target_world')), None)
            last = np.asarray(c['target_world'], float) if c else last; out.append(last)
        if all(x is None for x in out): return None
        first = next(x for x in out if x is not None); return np.stack([first if x is None else x for x in out])

    def crossings(self, Vs, frames=None):
        """Per frame ([] for frames not scored): pose_metric.limb_crossings with the contacts active in that frame (episode targets) as exemptions."""
        live = [(e['feature'], int(e['active_interval'][0]), int(e['active_interval'][1])) for e in self.eps]
        out = [[] for _ in range(len(Vs))]
        for f in (range(len(Vs)) if frames is None else frames):
            cs = [dict(body_part=ft, target_position_world=t) for ft, a0, b0 in live if a0 <= f <= b0 for t in self.tg.get(ft, [])]
            try: out[f] = self.pm_crossing(np.asarray(Vs[f], np.float64), cs)
            except Exception as e: self.sdf_warnings.append(f'limb crossing check failed at frame {f + 1}: {e}')
        return out

    def pm_crossing(self, V, contacts):
        import pose_metric
        return pose_metric.limb_crossings(V, self.bm.faces, self.cscene, contacts)

    def _groups(self, d, sd, nn, ins):
        out = np.zeros(len(GROUPS)); dv = np.where(ins, d, 0.)
        for gi, g in enumerate(GROUPS):
            m = self.gidx[g]; a = dv[m[nn]] if len(dv) else np.zeros(1)
            out[gi] = 100 * max(float(a.max()) if len(a) else 0., float(sd[m].max()), 0.)
        return out

    def contact(self, Vs):
        from motion_contact_surface import MotionContactSurfaces
        from body_contact_surface import enabled as surface_contact
        if self.surface_terms is None or self.surface_terms.nframes != len(Vs):
            moving = [e.get('surface_id') for e in self.eps if self.man is not None and self.mc.part_for_surface(self.man, e.get('surface_id'))]
            self.surface_terms = MotionContactSurfaces(self.surface_decisions, self.surface_records, len(Vs), moving)
        ok, tot, gaps, per, self.surface_report = self.surface_terms.contact_score(Vs, DETACH_CM)
        measured = {(g['episode_index'],f):float(d) for g in self.surface_report.get('groups',[]) for f,d in zip(g['frames'],g['region_error_cm'])}
        cr = None
        if self.man is not None and any(self.mc.part_for_surface(self.man, e.get('surface_id')) for e in self.eps):
            cr = self.mc.crank_for_motion(self.man, self.eps, self.reg, np.asarray(Vs), self.mclr); self.crank = cr
        for ei,e in enumerate(self.eps):
            if surface_contact(e): continue
            vi = (self.reg.get(e['feature']) or {}).get('vertices')
            if not vi: continue
            a0, b0 = max(0, e['active_interval'][0]), min(len(Vs) - 1, e['active_interval'][1])
            if a0 > b0: continue
            partner = (e.get('target_body_patch') or {}).get('vertices') or (self.reg.get(e.get('target_body_feature')) or {}).get('vertices') if e.get('target_body_feature') else None
            mt = self.moving_targets(e) if e.get('moving_object_id') else None
            if partner:   # self contact -> distance to the partner body part as posed in that frame, not to the static scan
                g = np.array([cKDTree(np.asarray(Vs[f])[partner]).query(np.asarray(Vs[f])[vi])[0].min() * 100 for f in range(a0, b0 + 1)])
            elif mt is not None:   # target on a moving scan object (iron) -> the moved target of that draft frame
                g = np.array([np.linalg.norm(np.asarray(Vs[f])[vi] - mt[min(f, len(mt) - 1)], axis=1).min() * 100 for f in range(a0, b0 + 1)])
            else:   # (profile: 349 per-frame GPU queries = 80 of 109 s): all frames of the episode in ONE nearest query, same result
                n_ = b0 - a0 + 1; g = self.surf.query(np.concatenate([np.asarray(Vs[f])[vi] for f in range(a0, b0 + 1)]))[0].reshape(n_, len(vi)).min(1) * 100
            mv = None
            pid = self.mc.part_for_surface(self.man, e.get('surface_id')) if cr else None
            if pid:   # moving surface -> distance of the patch to the posed pedal box
                gs = g; ctl = self.mparts[pid]['motion'].get('controller_id') or pid; x = cr[ctl]
                g = self.mc.box_distance(self.mparts[pid], x['poses'][pid][a0:b0 + 1], np.asarray(Vs)[a0:b0 + 1][:, vi]).min(1) * 100
                mv = dict(part=pid, in_contact_pct_static=round(100 * float((gs <= DETACH_CM).mean()), 1), crank_residual_median_cm=round(float(np.nanmedian(x['residual_cm'][pid])), 1),
                          theta_first_last_deg=[round(float(x['theta_deg'][0]), 1), round(float(x['theta_deg'][-1]), 1)])
            measurement_valid = not (e.get('target_body_feature') and not partner) and not (e.get('moving_object_id') and mt is None and not pid)
            measured.update({(ei,a0+i):float(v) if measurement_valid else None for i,v in enumerate(g)})
            inc = g <= DETACH_CM
            tot += len(g); ok += int(inc.sum()); gaps += g.tolist()
            det, s = [], None
            for i, v in enumerate(list(~inc) + [False]):
                if v and s is None: s = i
                if not v and s is not None: det.append([s + a0 + 1, i - 1 + a0 + 1]); s = None
            per.append(dict(feature=e['feature'], surface=e.get('surface_id'), interval=[a0 + 1, b0 + 1], in_contact_pct=round(100 * float(inc.mean()), 1),
                            detached_frames=det, max_gap_cm=round(float(g.max()), 1), **({'moving': mv} if mv else {})))
        from hsi.contact_accounting import account_contacts
        self.contact_accounting = account_contacts(self.surface_decisions,len(Vs),measured,DETACH_CM)
        self.contact_accounting['legacy_geometry_contact_pct'] = 100 * ok / max(1,tot)
        for row in per:
            row['in_contact_pct_geometry_only'] = row.pop('in_contact_pct')
            a,b=row['interval']
            samples=[x for x in self.contact_accounting['samples'] if x['feature']==row['feature'] and x['surface_id']==row.get('surface') and a-1<=x['frame']<=b-1]
            row['in_contact_pct']=round(100*sum(x['status']=='success' for x in samples)/max(1,len(samples)),1)
        return self.contact_accounting['geo_contact_pct'], per, (float(np.mean(gaps)) if gaps else None)

    def score(self, path):
        Vs = self.verts(path); G, raw = self.group_depth(Vs)
        scene_depth = self.G_scene.max(1).copy(); sr = self.self_report
        depth = G.max(1); cp, per, gap = self.contact(Vs)
        cross = self._cross   # computed (and folded into G) by group_depth
        # Use measured depth before the crossing floor, to avoid counting the
        # invented 3 cm as a second physical penetration measurement.
        weighted = weighted_penetration(self.G_nocross, cross, GROUPS)
        no_cross = weighted_penetration(self.G_nocross, [[] for _ in cross], GROUPS)
        f2 = 100 * float((depth > DEEP_CM).mean()); extra = {}
        if self.region_cm > 0 or self.unified:
            ds = self.G_strict.max(1); f2s = 100 * float((ds > DEEP_CM).mean())
            strict_weighted = weighted_penetration(self.G_strict, cross, GROUPS)
            extra = dict(support_region_allow_cm=self.region_cm, collision_frames_over_2cm_pct_strict=round(f2s, 1), collision_worst_cm_strict=round(float(ds.max()), 1),
                         geo_100_strict=base_geo(strict_weighted, cp), weighted_penetration_strict=strict_weighted, limb_pass_through_worst_cm={g: round(float(self.L[:, gi].max()), 1) for gi, g in enumerate(GROUPS)},
                         **({'unified_metric': SETTINGS.get('unified')} if self.unified else {}))
        fo = [f + 1 for f, _ in self.outside]; warns = list(self.sdf_warnings)   # SDF rebuild / crop warnings of this motion's group_depth (after the extra= reset above)
        extra.update(sdf_pitch_m=round(float(self.sdf.pitch), 4), frames_outside_sdf=dict(count=len(fo), first_frames=fo[:10], max_vertices=max([n for _, n in self.outside], default=0)))
        if self.sdf_event: extra['sdf_rebuilt'] = self.sdf_event
        if fo:
            warns.append(f'{len(fo)}/{len(Vs)} frames have vertices outside the scene SDF grid (scored as free space; up to {extra["frames_outside_sdf"]["max_vertices"]} vertices; first frames {fo[:5]})')
            print('WARN score:', warns[-1], flush=True)
        extra['warnings'] = warns
        cf = [i + 1 for i, x in enumerate(cross) if x]; per_limb = {}
        for i, x in enumerate(cross):
            for c in x: per_limb.setdefault(f"{c['limb']} {c['bone']}", []).append(i + 1)
        import pose_metric
        extra['limb_crossing'] = dict(version=getattr(pose_metric, 'CROSSING_VERSION', 'legacy_shin_only_v1'), chains=pose_metric.CHAINS,
                                      frames=len(cf), frames_pct=round(100 * len(cf) / max(1, len(Vs)), 1), first_frames=cf[:20],
                                      per_bone={k: dict(frames=len(v), first=v[:10]) for k, v in per_limb.items()},
                                      geo_100_without_crossing=base_geo(no_cross, cp),
                                      definition=f'pose_metric.limb_crossings per frame (bone axis through a scan triangle, not within 10 cm of an active contact target of that limb); separate weighted GEO term; folded into group depth as >= {CROSSING_CM} cm for segments and auto constraints')
        extra.update(self_collision=sr, body_surface_contacts=self.surface_report, contact_accounting=self.contact_accounting,
            scene_collision_per_frame=scene_depth.round(1).tolist(),
            scene_collision_worst_cm=round(float(scene_depth.max()), 1),
            collision_definition='max(scene effective depth, cross-body self depth minus shared overlap tolerance)')
        if self.forb:   # plan contact locks: forbidden pairs, separate from GEO
            fb = self.forbidden(Vs); extra.update(forbidden_contacts=fb, forbidden_worst_depth_cm=max(x['worst_depth_cm'] for x in fb), forbidden_frames_violated=sum(x['frames_violated'] for x in fb))
        if self.pl.enabled() and (self.locks is not None or self.dec_locked):
            extra['plan_locks'] = dict(source=(self.locks or {}).get('source'), fixed_seat=(self.locks or {}).get('fixed_seat'), seat_episodes=[e.get('id') for e in self.eps if self.seat_ok(e)])
        result = dict(frames=len(Vs), collision_mean_cm=round(float(depth.mean()), 2), collision_frames_over_2cm_pct=round(f2, 1), collision_worst_cm=round(float(depth.max()), 1),
                    collision_raw_mean_cm=round(float(raw.mean()), 2), collision_per_frame=depth.round(1).tolist(), contact_pct=round(cp, 1),
                    contact_mean_gap_cm=round(gap, 2) if gap is not None else None, episodes=per, geo_100=base_geo(weighted, cp),
                    geo_version=GEO_VERSION, weighted_penetration=weighted,
                    total_penetration_cm_frames=round(float(depth.sum()), 1), **extra)
        from hsi.motion_support import score_support, apply_penalty
        return apply_penalty(result, score_support(self, Vs)), G
