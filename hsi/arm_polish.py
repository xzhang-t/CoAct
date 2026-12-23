"""Arm polish after the five-point VPoser first fit.

VPoser fills the unconstrained arm with its mean elbow (~66 deg, forearm forward): relaxed arms lift off the body. For every keyframe with a
hand WITHOUT a contact:
  1. render draft + current fit from body-relative views (front, left, right: both arms always visible)
  2. ONE low-effort agent call picks a style per free arm: keep_current | draft | hang_side | rest_thigh | rest_lap | rest_belly
     (a coordinated two-arm action gets the same choice for both arms)
  3. arm-only IK (shoulder, elbow, wrist local rotations; collar, torso, legs, root untouched): wrist/elbow targets from body anchors, palm
     toward the resting surface; 'draft' copies shoulder + elbow only (draft wrists are ~100 deg twisted); every free wrist <= 15 deg;
     relaxed finger curl on free hands
  4. numeric checks: a changed arm whose forearm/hand ends > 2 cm inside the torso falls back to keep_current (a same-style pair falls back
     together); a kept arm whose curled fingers go into the body keeps the fit's hand
Hands with a contact are never touched. Any failure keeps the unpolished pose (never kills the case). ARM_POLISH=0 disables.
Draft first fit: polish_candidate(hypothesis_dir, candidate_dir) from guided_motion/fit.py (gvhmr env, compute node).
Every other VPoser fit (fit candidate 'fixed', keyframe repair naturalize, the director vposer_fit tool): vposer_fit_keep_joints /
reuse_fitted_pose(..., arm_polish=context(hypothesis, frame, work)) -> polish_params after the fit; kept arm joints are never polished."""
import hsi_paths
import json, os, time, traceback
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(hsi_paths.smplx('male'))
STYLES = ('keep_current', 'draft', 'hang_side', 'rest_thigh', 'rest_lap', 'rest_belly')
SIDES = {'left': dict(sh=16, el=18, wr=20, bp=[15, 17, 19], hip=1, knee=4, sign=1., skin=[16, 18, 20] + list(range(25, 40))),
         'right': dict(sh=17, el=19, wr=21, bp=[16, 18, 20], hip=2, knee=5, sign=-1., skin=[17, 19, 21] + list(range(40, 55)))}
WRIST_MAX = float(np.radians(15.)); PEN_MAX_CM = 2.
# (beanbag h1 f120 / sofa f68: hands left 2.8 cm in the belly + both on ONE belly point were pushed out by stage B's self collision (2 cm
# tolerance) -> forearms lifted, then C raised them further): a resting hand must end on the skin, <= 1.5 cm in (was 3.5 cm); it is lifted
# off the surface in steps (REST_LIFTS, extra wrist offset along the skin normal) until it is; the two hands must not touch (HAND_GAP_CM)
# stage B pulls free arms toward VPoser's mean (forearms lifted) and C projects them onto it; every polished pose records its free-arm
# joints (npz 'arm_protect') and A/B/C soft-preserves them (weight 600, the 'fixed' candidate mechanism: B pose_reg to the B input, C keeps
# them out of the VPoser projection). ARM_PROTECT_BC=0 disables.
ARM_PROTECT = ('collar', 'shoulder', 'elbow', 'wrist'); PROTECT_WEIGHT = 600.
PEN_REST_CM = 1.5; REST_LIFTS = (0., .01, .02, .03, .04); HAND_GAP_CM = .5; PALM_REST_M = .02; BELLY_X_M = .13
_S = {}


def _setup():
    if _S: return _S
    import torch, smplx
    body = smplx.create(str(MODEL), model_type='smplx', gender='male', use_pca=False, flat_hand_mean=True, num_betas=10, num_expression_coeffs=10)
    M = np.load(MODEL, allow_pickle=True); part = M['weights'].argmax(1)
    trunk = ~np.isin(part, [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24] + list(range(25, 55)))
    tv = np.isin(part, [0, 3, 6, 9])
    from hsi.ik_pose_math import PATCHES
    _S.update(torch=torch, body=body, part=part, trunk=trunk, hands_mean=(M['hands_meanl'], M['hands_meanr']), patches=PATCHES,
              torso_faces=body.faces[tv[body.faces].all(1)], faces=torch.as_tensor(body.faces.astype(np.int64)),
              leg_faces=body.faces[np.isin(part, [1, 2, 4, 5])[body.faces].all(1)])   # thighs + shins
    with torch.no_grad(): o = body(); V, J = o.vertices[0].numpy(), o.joints[0].numpy()
    def front(p, side_x=None, r=.06):   # rest template faces +z
        m = np.linalg.norm(V[:, :2] - p[:2], axis=1) < r
        if side_x is not None: m &= np.sign(V[:, 0]) == np.sign(side_x)
        idx = np.where(m & trunk)[0]; return int(idx[np.argmax(V[idx, 2])])
    a = {}
    for s, c in SIDES.items():
        mid = .55 * J[c['hip']] + .45 * J[c['knee']]; a[f'thigh_{s}'] = front(mid, mid[0])
        up = .8 * J[c['hip']] + .2 * J[c['knee']]; a[f'lap_{s}'] = front(np.array([up[0] * .45, up[1], 0.]))
    belly = .5 * J[0] + .5 * J[6]
    for s, c in SIDES.items(): a[f'belly_{s}'] = front(np.array([BELLY_X_M * c['sign'], belly[1] - .03, 0.]), c['sign'], r=.025)   # small radius: the highest point of a 6 cm disc slid to the midline   # one point per hand (both on one point overlapped)
    _S['anchors'] = a
    return _S


def _fk(bp, pose, hands):
    S = _setup(); t = S['torch']
    T = lambda k, n: t.as_tensor(np.asarray(pose[k], np.float32).reshape(1, n)) if k in pose else t.zeros(1, n)
    return S['body'](body_pose=bp.reshape(1, 63), global_orient=T('global_orient', 3), transl=T('transl', 3), betas=T('betas', 10),
                     expression=T('expression', 10), jaw_pose=T('jaw_pose', 3), leye_pose=T('leye_pose', 3), reye_pose=T('reye_pose', 3),
                     left_hand_pose=hands[0].reshape(1, 45), right_hand_pose=hands[1].reshape(1, 45))


def _vnormals(V):
    t = _setup()['torch']; F = _S['faces']; tri = V[F]; n = t.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    vn = t.zeros_like(V).index_add_(0, F[:, 0], n).index_add_(0, F[:, 1], n).index_add_(0, F[:, 2], n)
    return vn / vn.norm(dim=1, keepdim=True).clamp_min(1e-9)


def torso_depth(V, faces_key='torso_faces'):
    """per side: deepest forearm/hand vertex behind the torso skin (cm); the upper arm is left out (armpit = adjacency noise)."""
    import trimesh
    S = _setup(); V = np.asarray(V).reshape(-1, 3); T = trimesh.Trimesh(V, S[faces_key], process=False); out = {}
    for s, c in SIDES.items():
        q = V[np.isin(S['part'], c['skin'][1:])]; cp, _, tri = trimesh.proximity.closest_point(T, q)
        out[s] = round(float(max(0., -((q - cp) * T.face_normals[tri]).sum(1).min()) * 100), 1)
    return out


def body_depth(V):
    """per side: deepest forearm/hand vertex inside the torso OR the legs (cm) -- what stage B's self collision pushes out"""
    t, l = torso_depth(V), torso_depth(V, 'leg_faces'); return {s: max(t[s], l[s]) for s in t}


def protect_joints(free): return [f'{s}_{j}' for s in free for j in ARM_PROTECT]


ARM_CONTACT_KEYS = ('palm', 'hand', 'finger', 'forearm', 'elbow', 'arm', 'wrist', 'shoulder', 'knuckle')


def free_arm_protection(contacts, b_input):
    """ONE B/C rule for the draft AND the video drivers -- every arm with no
    arm/hand contact at this keyframe keeps its B-input local rotations (collar/shoulder/elbow/wrist joint_reg PROTECT_WEIGHT in B) and
    is kept out of C's VPoser projection. Without it B/C's VPoser prior lifts free forearms 10-30 cm (video beanbag h1 vf152: hand off
    the belly). Returns (extra B args, keep dict for finish_after_b / arm_protect.json, or None). ARM_PROTECT_BC=0 disables."""
    if os.environ.get('ARM_PROTECT_BC', '1') == '0': return [], None
    busy = {s for c in contacts for s in ('left', 'right')
            if str(c.get('body_part', '')).startswith(s + '_') and any(k in str(c.get('body_part', '')) for k in ARM_CONTACT_KEYS)}
    arms = protect_joints([s for s in ('left', 'right') if s not in busy])
    if not arms: return [], None
    import hashlib
    keep = dict(joints=arms, weight=float(PROTECT_WEIGHT), reference_npz=str(Path(b_input).resolve()),
                reference_sha256=hashlib.sha256(Path(b_input).read_bytes()).hexdigest(),
                reference='B input local rotations; unchanged through C (free arms: no arm/hand contact at this keyframe)')
    return [x for j in arms for x in ('--joint_reg_weight', f'{j}={PROTECT_WEIGHT:g}')], keep


def protected(npz):
    """free-arm joints A/B/C must preserve for this pose file ([] = none / not polished / ARM_PROTECT_BC=0)"""
    if os.environ.get('ARM_PROTECT_BC', '1') == '0' or not npz or not Path(npz).is_file(): return []
    with np.load(npz, allow_pickle=True) as z: return [str(j) for j in np.asarray(z['arm_protect']).reshape(-1)] if 'arm_protect' in z.files else []


def hand_gap(V):
    """closest distance between the two hands (cm); ~0 = the hands touch / pass into each other"""
    from scipy.spatial import cKDTree
    S = _setup(); V = np.asarray(V).reshape(-1, 3)
    L, R = V[np.isin(S['part'], SIDES['left']['skin'][2:])], V[np.isin(S['part'], SIDES['right']['skin'][2:])]
    return float(cKDTree(L).query(R)[0].min() * 100)


def apply_styles(pose, draft_bp, styles, no_curl=(), lift=None):
    """pose: dict of SMPL-X params (the fit). Returns (params dict with body_pose/hand poses, vertices, joints, report)."""
    S = _setup(); t = S['torch']
    bp0 = t.as_tensor(np.asarray(pose['body_pose'], np.float32).reshape(21, 3)).clone()
    hands = [t.as_tensor(np.asarray(pose.get(k, np.zeros(45)), np.float32).reshape(45)) for k in ('left_hand_pose', 'right_hand_pose')]
    act = {s: st for s, st in styles.items() if st != 'keep_current'}
    for s in styles:
        if s not in no_curl: hands[0 if s == 'left' else 1] = t.as_tensor(S['hands_mean'][0 if s == 'left' else 1], dtype=t.float32)
    for s in act:
        if act[s] == 'draft': bp0[SIDES[s]['bp'][:2]] = t.as_tensor(np.asarray(draft_bp, np.float32).reshape(21, 3)[SIDES[s]['bp'][:2]])
    for s in styles:
        w = bp0[SIDES[s]['bp'][2]]; a = float(w.norm())
        if a > WRIST_MAX: bp0[SIDES[s]['bp'][2]] = w * (WRIST_MAX / a)
    rep = dict(styles=styles)
    if act:
        idx = sum((SIDES[s]['bp'] for s in act), []); x = t.nn.Parameter(bp0[idx].clone()); start = bp0[idx].clone()
        with t.no_grad():
            o = _fk(bp0, pose, hands); V0, J0 = o.vertices[0], o.joints[0]; N0 = _vnormals(V0)
            up = J0[12] - J0[0]; up = up / up.norm(); lr = J0[17] - J0[16]; lr = lr / lr.norm(); fwd = t.cross(lr, up, dim=0); tg = {}
            for s, st in act.items():
                c = SIDES[s]; L1 = (J0[c['el']] - J0[c['sh']]).norm(); L2 = (J0[c['wr']] - J0[c['el']]).norm(); out = -lr * c['sign']
                if st == 'hang_side':
                    el = J0[c['sh']] - up * L1 * .98 + out * L1 * .12 - fwd * L1 * .05
                    tg[s] = (el, el - up * L2 * .97 + fwd * L2 * .15 + out * L2 * .05, None, None)
                elif st in ('rest_thigh', 'rest_lap', 'rest_belly'):
                    v = S['anchors'][{'rest_thigh': f'thigh_{s}', 'rest_lap': f'lap_{s}', 'rest_belly': f'belly_{s}'}[st]]
                    tg[s] = (J0[c['sh']] - up * L1 * .9 + out * L1 * .3, V0[v] + N0[v] * (PALM_REST_M + (lift or {}).get(s, 0.)), v, N0[v])
        opt = t.optim.Adam([x], lr=.02)
        for it in range(250):
            bp = bp0.clone(); bp[idx] = x; o = _fk(bp, pose, hands); V, J = o.vertices[0], o.joints[0]; N = _vnormals(V)
            loss = .02 * (x - start).square().sum() + .05 * x[2::3].square().sum()
            for s, tt in tg.items():
                c = SIDES[s]; el, wr, v, n = tt
                # resting styles place the PALM centre on the anchor (a wrist target let the fingers run on past the midline into the other hand)
                hp = J[c['wr']] if v is None else V[S['patches'][f'{s}_palm']].mean(0)
                loss = loss + (hp - wr).square().sum() + .3 * (J[c['el']] - el).square().sum()
                if v is not None:
                    pn = N[S['patches'][f'{s}_palm']].mean(0); pn = pn / pn.norm(); loss = loss + .01 * (1. + (pn * n).sum())
            opt.zero_grad(); loss.backward(); opt.step()
        with t.no_grad(): bp0[idx] = x.detach(); rep['rotation_change_deg'] = np.degrees((x - start).detach().norm(dim=1).numpy()).round(1).tolist()
    with t.no_grad(): o = _fk(bp0, pose, hands)
    params = dict(body_pose=bp0.reshape(1, 63).numpy(), left_hand_pose=hands[0].reshape(1, 45).numpy(), right_hand_pose=hands[1].reshape(1, 45).numpy())
    return params, o.vertices[0].numpy(), o.joints[0].numpy(), rep


def render_rows(path, scene_mesh, rows):
    """rows: [(label, vertices)]; body-relative front / left side / right side views, scan cropped to 1.3 m around the body."""
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    import trimesh, pyrender
    from PIL import Image, ImageDraw, ImageFont
    S = _setup(); Jr = np.load(MODEL, allow_pickle=True)['J_regressor']
    sm = trimesh.load(scene_mesh, process=False); font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18)
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[.35, .62, .95, 1.], metallicFactor=0., roughnessFactor=.7)
    Wd, Hd = 640, 480; r = pyrender.OffscreenRenderer(Wd, Hd); cam = pyrender.PerspectiveCamera(yfov=np.pi / 4, aspectRatio=Wd / Hd, znear=.03)
    def look_at(eye, tgt):
        f = tgt - eye; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x); u = np.cross(x, f)
        M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, u, -f, eye; return M
    out_rows = []
    for label, V in rows:
        V = np.asarray(V).reshape(-1, 3); J = Jr @ V; c = V.mean(0)
        lr = J[17] - J[16]; lr[2] = 0; lr /= max(np.linalg.norm(lr), 1e-6); fwd = np.cross(lr, [0, 0, 1.]); fwd /= max(np.linalg.norm(fwd), 1e-6)
        body = trimesh.Trimesh(V, S['body'].faces, process=False)
        keep = np.all(np.abs(sm.triangles_center - c) < 1.3, 1); crop = sm.submesh([np.where(keep)[0]], append=True)
        tiles = []
        for lab, d in (('front', fwd), ('left side', -lr), ('right side', lr)):
            P = look_at(c + 2.0 * d + np.array([0, 0, .35]), c)
            s1 = pyrender.Scene(bg_color=[.93, .93, .93, 1.], ambient_light=[1., 1., 1.]); s1.add(pyrender.Mesh.from_trimesh(crop, smooth=False)); s1.add(cam, pose=P)
            cs, ds = r.render(s1, flags=pyrender.RenderFlags.FLAT)
            s2 = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[.35, .35, .35]); s2.add(cam, pose=P); s2.add(pyrender.DirectionalLight(intensity=3.), pose=P)
            s2.add(pyrender.Mesh.from_trimesh(body, material=mat, smooth=True)); cb, db = r.render(s2)
            m = (db > 0) & ((ds == 0) | (db < ds)); img = cs.copy(); img[m] = (.85 * cb[m] + .15 * cs[m]).astype(np.uint8)
            hid = (db > 0) & ~m; img[hid] = (.55 * cs[hid] + .45 * cb[hid]).astype(np.uint8)
            im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 6), f'{label} · {lab}', fill='white', font=font, stroke_width=2, stroke_fill='black'); tiles.append(im)
        row = Image.new('RGB', (Wd * 3, Hd), 'white')
        for i, im in enumerate(tiles): row.paste(im, (i * Wd, 0))
        out_rows.append(row)
    img = Image.new('RGB', (Wd * 3, Hd * len(out_rows)), 'white')
    for i, rr in enumerate(out_rows): img.paste(rr, (0, i * Hd))
    img.save(path, quality=88); r.delete()


def choose(folder, phase_name, posture, free, image):
    """one low-effort agent call -> {side: {'style','reason'}}"""
    from hsi.canonical_motion.model_stages import invoke
    prompt = f"""Arm polish for one keyframe of a human motion ("{phase_name}"). Goal: arms and hands that look NATURAL for this posture.
Only these arms have no hand contact and may change: {free}. Hands with a contact are never changed.
Plan posture: {json.dumps(posture)}
Image rows: 1) DRAFT pose, 2) CURRENT FIT (what will be used); each row = front, left side, right side of the body.
For each free arm pick ONE style:
 keep_current - the current fit's arm already looks natural for this posture
 draft        - the draft's arm is the natural one
 hang_side    - arm hangs relaxed along the side of the body, elbow slightly bent (standing / walking idle arm)
 rest_thigh   - hand rests on top of the same-side thigh (sitting, reclining)
 rest_lap     - hand rests on the lap / upper thigh near the hip crease
 rest_belly   - hand rests on the belly (lying, reclining)
Deliberate arm actions in the plan (swing, reach, raised, holding, striking) -> keep_current or draft, whichever matches the plan better.
A coordinated two-arm action (running/walking arm swing, both hands together) must use the SAME choice for both arms (both draft or
both keep_current), so the two arms stay consistent with each other.
Return ONLY JSON: {{{', '.join(f'"{s}": {{"style": "...", "reason": "..."}}' for s in free)}}}"""
    def validate(d):
        for s in free: assert d.get(s, {}).get('style') in STYLES, f'{s}.style must be one of {STYLES}'
    old = os.environ.get('OPUS_EFFORT'); os.environ['OPUS_EFFORT'] = os.environ.get('ARM_POLISH_EFFORT', 'low')
    try: return invoke(Path(folder), prompt, [str(image)], validate, resume=True, max_new_tokens=1500)
    finally:
        if old is None: os.environ.pop('OPUS_EFFORT', None)
        else: os.environ['OPUS_EFFORT'] = old


def polish_pose(pose, draft_pose, free, phase_name, posture, scene_mesh, work):
    """the whole step for one pose; returns (params, vertices, joints, record) or None when nothing changes."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    S = _setup(); t = S['torch']
    with t.no_grad():
        cur = _fk(t.as_tensor(np.asarray(pose['body_pose'], np.float32).reshape(1, 63)), pose,
                  [t.as_tensor(np.asarray(pose.get(k, np.zeros(45)), np.float32).reshape(45)) for k in ('left_hand_pose', 'right_hand_pose')]).vertices[0].numpy()
        dv = _fk(t.as_tensor(np.asarray(draft_pose['body_pose'], np.float32).reshape(1, 63)), draft_pose,
                 [t.as_tensor(np.asarray(draft_pose.get(k, np.zeros(45)), np.float32).reshape(45)) for k in ('left_hand_pose', 'right_hand_pose')]).vertices[0].numpy()
    img = work / 'input.jpg'
    if not img.exists(): render_rows(str(img), scene_mesh, [('draft', dv), ('current fit', cur)])
    d = choose(work / 'agent', phase_name, posture, free, img); styles = {s: d[s]['style'] for s in free}
    params, V, J, rep = apply_styles(pose, draft_pose['body_pose'], styles)
    depth = torso_depth(V); lift = {}
    for step in REST_LIFTS[1:]:   # resting hands deeper than PEN_REST_CM: lift them off the skin step by step
        deep = [s for s in free if styles[s].startswith('rest_') and body_depth(V)[s] > PEN_REST_CM]
        if not deep: break
        lift.update({s: step for s in deep}); params, V, J, rep = apply_styles(pose, draft_pose['body_pose'], styles, lift=lift)
    d0 = body_depth(V); bad = [s for s in free if styles[s] != 'keep_current' and d0[s] > (PEN_REST_CM if styles[s].startswith('rest_') else PEN_MAX_CM)]
    if not bad and len(free) == 2 and any(styles[s] != 'keep_current' for s in free) and hand_gap(V) < HAND_GAP_CM: bad = [s for s in free if styles[s] != 'keep_current']
    if bad and len(free) == 2 and styles['left'] == styles['right']: bad = list(free)
    if bad:
        styles = {s: ('keep_current' if s in bad else st) for s, st in styles.items()}; lift = {s: l for s, l in lift.items() if s not in bad}
        params, V, J, rep = apply_styles(pose, draft_pose['body_pose'], styles, lift=lift)
    d1 = torso_depth(V); kept = [s for s in free if styles[s] == 'keep_current' and d1[s] > PEN_MAX_CM]; no_curl = []
    if kept:
        p2, V2, J2, r2 = apply_styles(pose, draft_pose['body_pose'], styles, no_curl=kept, lift=lift); d2 = torso_depth(V2)
        no_curl = [s for s in kept if d2[s] < d1[s]]
        if no_curl: params, V, J, rep = apply_styles(pose, draft_pose['body_pose'], styles, no_curl=no_curl, lift=lift)
    rec = dict(agent=d, styles_final=styles, fallback_to_keep_current=bad, fit_hand_kept=no_curl, torso_depth_cm_first=depth,
               torso_depth_cm_final=torso_depth(V), rest_lift_m=lift, hand_gap_cm=round(hand_gap(V), 2), report=rep)
    render_rows(str(work / 'result.jpg'), scene_mesh, [('draft', dv), ('current fit', cur), ('polished', V)])
    return params, V, J, rec


def context(hypothesis, frame, work, draft=None):
    """what vposer_fit_keep_joints(arm_polish=...) needs for one DRAFT
    keyframe of a hypothesis -- free arms (no palm in the plan's body_contacts), the draft pose, phase posture, scene mesh, work folder.
    draft: the pose the fit approximates when it is not the hypothesis draft (a keyframe-repair redraft); default initial_pose/frame_NNNN.npz.
    None = no polish: ARM_POLISH=0, the frame is not a plan keyframe (its contacts are unknown, so no arm counts as free), or no scene mesh."""
    if os.environ.get('ARM_POLISH', '1') == '0': return None
    b = Path(hypothesis)
    try: case = json.loads((b / 'case.json').read_text()); cfg = json.loads((b / 'run_config.json').read_text())
    except (OSError, ValueError): return None
    f = next((x for x in case.get('frames', []) if int(x['frame']) == int(frame)), None)
    inputs = b / 'draft' / cfg.get('example', '') / 'inputs.json'
    scene = json.loads(inputs.read_text()).get('mesh_source') if inputs.exists() else None
    draft = Path(draft) if draft else b / f'initial_pose/frame_{int(frame):04d}.npz'
    if f is None or not scene or not draft.exists(): return None
    feats = {c['feature'] for c in f.get('body_contacts', [])}
    return dict(free=[s for s in SIDES if f'{s}_palm' not in feats], draft=str(draft), phase_name=f.get('phase_name', f.get('phase')),
                posture=f.get('posture'), scene_mesh=scene, work=str(work), frame=int(frame))


def polish_params(pose, ctx, keep=()):
    """polish one fitted pose (dict of SMPL-X params) with a context; arms whose shoulder or elbow is a kept joint stay as they are.
    Returns (params with body_pose / hand poses, or None when nothing is polished, record)."""
    free = [s for s in ctx['free'] if not {f'{s}_shoulder', f'{s}_elbow'} & set(keep)]
    if not free: return None, dict(status='skipped', reason='no free arm (palm contact or kept arm joints)')
    draft = dict(np.load(ctx['draft'], allow_pickle=True))
    params, V, J, rec = polish_pose(pose, draft, free, ctx['phase_name'], ctx['posture'], ctx['scene_mesh'], ctx['work'])
    return params, dict(rec, status='polished', free=free, work=ctx['work'], protect_joints=protect_joints(free))


def polish_candidate(b, cand):
    """draft first fit: polish cand/frame_NNNN.npz + cand/fit_NNNN/output_pose.npz in place (originals kept as *_before_arm_polish.npz)."""
    if os.environ.get('ARM_POLISH', '1') == '0': return dict(status='disabled')
    b, cand = Path(b), Path(cand); case = json.loads((b / 'case.json').read_text())
    summary = {}
    for f in case['frames']:
        fr = int(f['frame']); rec_path = cand / 'arm_polish' / f'frame_{fr:04d}.json'
        if rec_path.exists(): summary[fr] = json.loads(rec_path.read_text()).get('status'); continue
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        ctx = context(b, fr, cand / 'arm_polish' / f'frame_{fr:04d}')
        if not ctx or not ctx['free']:
            rec_path.write_text(json.dumps(dict(status='skipped', reason='no free hand' if ctx else 'no scene mesh / draft pose'))); summary[fr] = 'skipped'; continue
        try:
            fp, op = cand / f'frame_{fr:04d}.npz', cand / f'fit_{fr:04d}' / 'output_pose.npz'
            pose = dict(np.load(fp, allow_pickle=True)); draft = dict(np.load(ctx['draft'], allow_pickle=True))
            res = polish_pose(pose, draft, ctx['free'], ctx['phase_name'], ctx['posture'], ctx['scene_mesh'], ctx['work'])
            params, V, J, rec = res
            for p, vshape in ((fp, (1, -1, 3)), (op, (-1, 3))):
                if not p.exists(): continue
                z = dict(np.load(p, allow_pickle=True)); np.savez_compressed(p.with_name(p.stem + '_before_arm_polish.npz'), **z)
                z.update({k: v.astype(np.float32) for k, v in params.items()}, vertices=V.reshape(vshape).astype(np.float32),
                         joints=J.reshape(1, -1, 3).astype(np.float32), arm_polished=np.array(True), arm_protect=np.array(protect_joints(ctx['free'])))
                np.savez_compressed(p, **z)
            rec.update(status='polished', time=time.time()); summary[fr] = 'polished'
            print('ARM_POLISH', fr, json.dumps(rec['styles_final']), 'fallback', rec['fallback_to_keep_current'], flush=True)
        except Exception as e:
            rec = dict(status='failed_kept_unpolished', error=f'{type(e).__name__}: {e}'[-1500:], traceback=traceback.format_exc()[-3000:]); summary[fr] = 'failed'
            print('ARM_POLISH_FAILED', fr, rec['error'][-300:], flush=True)
        rec_path.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    (cand / 'arm_polish' / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary


# after A/B/C / repair, a RESTING hand (rest_thigh / rest_lap / rest_belly of the first-fit polish) that drifted more than REPLACE_DRIFT_M
# from its resting point is placed again with the SAME style (no agent call, arm-only IK, same depth / hand-gap checks); body, legs, root
# and contacts unchanged. A failed check keeps the pose as it is. ARM_REPLACE=0 disables.
REPLACE_DRIFT_M = .03


def _rest_target(V, s, style, lift):
    S = _setup(); t = S['torch']; Vt = t.as_tensor(np.asarray(V, np.float32).reshape(-1, 3))
    v = S['anchors'][{'rest_thigh': f'thigh_{s}', 'rest_lap': f'lap_{s}', 'rest_belly': f'belly_{s}'}[style]]
    n = _vnormals(Vt)[v].numpy(); return Vt[v].numpy() + n * (PALM_REST_M + lift)


def replace_rest(pose_npz, polish_record, out=None):
    """re-place the resting hands of one final pose in place (backup *_before_arm_replace.npz); returns a record (changed True/False)."""
    if os.environ.get('ARM_REPLACE', '1') == '0': return dict(changed=False, reason='disabled')
    pose_npz = Path(pose_npz); rec = json.loads(Path(polish_record).read_text()) if polish_record and Path(polish_record).exists() else {}
    styles = {s: st for s, st in (rec.get('styles_final') or {}).items() if st.startswith('rest_')}
    if rec.get('status') != 'polished' or not styles: return dict(changed=False, reason='no resting hand in the first-fit polish')
    z = dict(np.load(pose_npz, allow_pickle=True)); S = _setup(); t = S['torch']
    with t.no_grad():
        V0 = _fk(t.as_tensor(np.asarray(z['body_pose'], np.float32).reshape(1, 63)), z,
                 [t.as_tensor(np.asarray(z.get(k, np.zeros(45)), np.float32).reshape(45)) for k in ('left_hand_pose', 'right_hand_pose')]).vertices[0].numpy()
    saved = np.asarray(z.get('verts_world', z.get('vertices'))).reshape(-1, 3)
    if np.abs(V0 - saved).max() > 1e-3: return dict(changed=False, reason=f'pose does not reconstruct with the polish body model ({np.abs(V0 - saved).max():.4f} m)')
    lift0 = rec.get('rest_lift_m') or {}
    drift = {s: float(np.linalg.norm(V0[S['patches'][f'{s}_palm']].mean(0) - _rest_target(V0, s, st, lift0.get(s, 0.)))) for s, st in styles.items()}
    todo = {s: st for s, st in styles.items() if drift[s] > REPLACE_DRIFT_M}
    if not todo: return dict(changed=False, reason='resting hands still on their surface', drift_m=drift)
    draft_bp = np.zeros((1, 63), np.float32); lift = {s: lift0.get(s, 0.) for s in todo}
    params, V, J, rep = apply_styles(z, draft_bp, todo, no_curl=tuple(todo), lift=lift)
    for step in REST_LIFTS[1:]:
        deep = [s for s in todo if body_depth(V)[s] > PEN_REST_CM]
        if not deep: break
        lift.update({s: max(lift[s], step) for s in deep}); params, V, J, rep = apply_styles(z, draft_bp, todo, no_curl=tuple(todo), lift=lift)
    depth = body_depth(V); gap = hand_gap(V)
    bad = [s for s in todo if depth[s] > PEN_REST_CM] or ([*todo] if gap < HAND_GAP_CM else [])
    if bad: return dict(changed=False, reason=f'checks failed for {bad}', depth_cm=depth, hand_gap_cm=round(gap, 2), drift_m=drift)
    out = Path(out or pose_npz)
    if out == pose_npz: np.savez_compressed(pose_npz.with_name(pose_npz.stem + '_before_arm_replace.npz'), **z)
    z.update(body_pose=params['body_pose'].reshape(np.asarray(z['body_pose']).shape).astype(np.asarray(z['body_pose']).dtype))
    for k in ('verts_world', 'vertices'):
        if k in z: z[k] = V.reshape(np.asarray(z[k]).shape).astype(np.asarray(z[k]).dtype)
    z['arm_replaced'] = np.array(json.dumps(sorted(todo)))
    np.savez_compressed(out, **z)
    return dict(changed=True, arms=sorted(todo), styles=todo, drift_m=drift, lift_m=lift, depth_cm=depth, hand_gap_cm=round(gap, 2), out=str(out))


def polish_record(hypothesis, frame):
    for d in ('vposer_fit', 'a/candidate_0000'):
        p = Path(hypothesis) / d / 'arm_polish' / f'frame_{int(frame):04d}.json'
        if p.exists(): return p
    return None


if __name__ == '__main__':
    # python -m hsi.arm_polish replace --hypothesis H (--stage STAGE_DIR | --pose NPZ --frame F) --report OUT.json   (gvhmr env, compute node)
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['replace']); p.add_argument('--hypothesis', required=True)
    p.add_argument('--stage'); p.add_argument('--pose', action='append', default=[]); p.add_argument('--frame', action='append', type=int, default=[]); p.add_argument('--report', required=True)
    a = p.parse_args(); jobs = []
    if a.stage: jobs += [(int(k.name[3:]), k / 'optimized.npz') for k in sorted((Path(a.stage) / 'optimization').glob('kf_*')) if (k / 'optimized.npz').exists()]
    jobs += [(f, Path(x)) for f, x in zip(a.frame, a.pose)]
    report = {}
    for f, x in jobs:
        try: report[str(f)] = dict(replace_rest(x, polish_record(a.hypothesis, f)), pose=str(x))
        except Exception as e: report[str(f)] = dict(changed=False, error=f'{type(e).__name__}: {e}'[-600:], pose=str(x))
        print('ARM_REPLACE', f, report[str(f)].get('changed'), report[str(f)].get('reason') or report[str(f)].get('arms'), flush=True)
    agg = Path(a.stage) / 'optimization/optimized_keyframes.npz' if a.stage else None
    if agg is not None and agg.exists() and any(r.get('changed') for r in report.values()):
        # keep the stage aggregate in step with the per-keyframe poses (same sync as fit_candidates.finish_stage)
        data = dict(np.load(agg, allow_pickle=True))
        for i, fr in enumerate(data['draft_frames']):
            if not report.get(str(int(fr)), {}).get('changed'): continue
            pose = np.load(Path(a.stage) / 'optimization' / f'kf_{int(fr):04d}' / 'optimized.npz', allow_pickle=True)
            for key in data:
                if key in pose and key not in ('faces', 'draft_frames', 'T_cam2world', 'scene_mesh_path') and data[key].ndim and len(data[key]) == len(data['draft_frames']): data[key][i] = pose[key][0]
        np.savez_compressed(agg, **data)
    Path(a.report).write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    print('ARM_REPLACE_CHANGED', ','.join(k for k, r in report.items() if r.get('changed')) or '-', flush=True)
