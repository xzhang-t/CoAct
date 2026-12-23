"""Model calls of the keyframe repair: the draft author re-authors the failed keyframe, and a judge picks among optimized candidates.
Both go through canonical_motion.model_stages.invoke (same backend as guided_motion/author.py; WORKFLOW_AGENT selects the model).
"""
import json
from pathlib import Path
import numpy as np
from hsi.canonical_motion.model_stages import invoke
from .common import JOINTS, POLICY, phase_name
from hsi.guided_motion.surface_repair_policy import exported_exception, POSE_REVIEW_INSTRUCTION


def evidence_exception_note(case):
    contacts = json.loads(case.contacts_path.read_text())['contacts']
    exceptions = [e for c in contacts if (e := exported_exception(c))]
    return POSE_REVIEW_INSTRUCTION+'\nAUTHORIZED CONTACTS:\n'+json.dumps(exceptions) if exceptions else ''

AUTHOR = '''You authored the procedural motion draft of this case. One of its keyframes failed after optimization (rigid A ->
rich-contact Stage B -> VPoser correction C).{context} Review the FAILED result and author a NEW whole-body initialization for this keyframe.
It is realized by native SMPL-X FK/IK from your world-joint guides, then made natural by the original five-point VPoser fit
(pelvis, both palms, both soles measured on your realized pose), then re-optimized (collision-first A, then B/C).
The default uses the fitted root and ALL fitted body rotations. "modified_joints" records your position-guide edits ONLY;
it neither restores local rotations after VPoser nor freezes them in B/C. Moving a head/neck or limb position does not prove
that its FK/IK local rotation is correct. Keep the planned phase and the contacts. If a contact target itself is unreachable or wrong
(e.g. the support surface is elsewhere), you may propose a revised target in "contact_revisions"; it is run as an extra candidate
next to the original targets, never instead of them.
Stage B runs the configured safe default variants with no implicit joint freezes. You also choose
ONE extra B variant in "b_params" (allowed ranges below) for what this keyframe needs, e.g. which joints to freeze, whether the root may
translate (support_root_shift_m: the body moves as a whole instead of bending limbs), how strongly to penalize scan points inside the
body (w_scene_in_body: the thin-shell scan hides sunk parts from the SDF; 0 = off) and the scene-SDF weight (w_pen, B default 50).
Optional w_self is in [0,0.05], default 0.01: weak cross-body self collision with a 2 cm allowance; excludes within-limb pairs.
Increase it only for substantial cross-body overlap, while checking contact, scene collision and posture; C inherits it.
Default freeze_joints to []. A nonempty list needs a plan-supported orientation requirement explained in rationale for each joint;
"I moved this joint" or "keep my correction" is not a reason to freeze. Neck/head are free unless that specific orientation is required.
Freezing also prevents Stage C from correcting those rotations. Do not freeze a joint you are asking VPoser to repair.
Every candidate is checked; one that is degenerate or worse than the failed pose is discarded, so a bad choice only costs a variant.

Images: 1) {img1}; then evidence sheets (scan points inside the body in red, joints in blue; views: case camera,
front oblique, side, back oblique, top, close-up of the deepest penetration) of the failed pose{prev}.

Return ONLY JSON:
{{"phase": str, "diagnosis": str (failing body parts/joints and why; global vs local), "posture_intent": str,
 "validation_criteria": str, "expected_tradeoffs": str,
 "root_yaw_delta_deg": number, "pelvis_offset_world_m": [dx,dy,dz] (|each| <= 0.25),
 "joint_targets_world": {{joint: [x,y,z]}} (after yaw/offset; only joints that move),
 "joint_weights": {{all 22 joints: weight >= 0}},
 "contact_joint_bindings": {{contact feature: joint}} (features: {features}),
 "modified_joints": [body joints, no "pelvis"] (authoring provenance only; no automatic keep or freeze),
 "contact_revisions": [{{"body_part": feature, "new_target_world": [x,y,z], "reason": str}}] (may be empty),
 "b_params": {{"freeze_joints": [body joints], "support_root_shift_m": number in {rs}, "w_scene_in_body": number in {sib},
   "w_pen": number in {wp}, "rationale": str}}}}
Joint names: {joints}. World Z up, metres.

DIAGNOSTICS OF THE FAILED POSE:
{diag}
{feedback}LOCAL SCAN POINTS (world, normal):
{scene}
'''

JUDGE = '''Choose the best repaired version of one keyframe of a procedural human-scene motion ("{phase}"). The images are evidence
sheets (scan points inside the body in red; case camera, orbit views, close-up of the deepest penetration), one per candidate, in the
order of CANDIDATES. Judge physical plausibility in the scene (no body part inside the scan, feet on the floor, contacts on their
surfaces), naturalness of the posture (no twisted wrists/feet, head and trunk orientation plausible for the phase) and agreement with
the phase. A candidate with a revised contact target is acceptable only if the revision is physically justified.
Return ONLY JSON: {{"choice": candidate id or null (none acceptable), "accepted": bool, "reason": str,
 "remaining_issues": str, "feedback_for_author": str (what the next initialization must change, if none is acceptable)}}
CANDIDATES (metrics):
{cands}
'''


def author(folder, case, diag, sheets, scene_points, feedback=None):
    contacts = json.loads(case.contacts_path.read_text())['contacts']; feats = [c['body_part'] for c in contacts]
    prev = '' if not feedback else ', then sheets of the previous attempt\'s optimized candidates'
    fb = '' if not feedback else 'PREVIOUS ATTEMPT (your last proposal, its optimized candidates and the judge):\n' + json.dumps(feedback) + '\n'
    sp = POLICY['b_param_space']
    prompt = AUTHOR.format(context=case.context, img1=case.image_note, rs=sp['support_root_shift_m'], sib=sp['w_scene_in_body'], wp=sp['w_pen'], prev=prev, features=feats, joints=JOINTS, diag=json.dumps(diag), feedback=fb, scene=json.dumps(scene_points))
    from .fixed_contacts import protected_features, validate_revisions
    protected = protected_features(case)
    from .common import VideoCase
    video = isinstance(case, VideoCase)
    if protected and not video: prompt += '\nFIXED CONTACTS: ' + json.dumps(sorted(protected)) + '. Preserve their original targets, feature identities and phase. Repair the pose; do not include these features in contact_revisions. A strained fixed contact is not evidence of a whole-motion strategy conflict.\n'
    vimgs = []
    if video:   # video strip + GVHMR motion + the main problems
        prompt += video_contact_note(case, contacts, protected)
        from hsi.video_chain.repair_evidence import author_context
        ctx, vimgs = author_context(case, diag, folder); prompt += ctx
    prompt += evidence_exception_note(case)
    from .contact_semantics import instruction
    prompt += instruction(case)
    prompt += '\nSevere scene/body collisions require only this frame\'s coordinated pose repair. Preserve the plan and contact semantics; do not propose whole-motion redrafting. Small penetration alone is not a reason to re-author the draft.\n'
    # contact_revisions are a target repair -> attach real DSLR context photos of this frame's targets (context_views.py), marked with the
    # feature names. Draft case only (needs the example's scene_info.json); any failure just means no extra photos.
    photos = []
    try:
        from hsi import context_views
        tg = [(c['body_part'], c.get('target_position_world') or c['target_world']) for c in contacts if (c.get('target_position_world') or c.get('target_world')) is not None]
        photos = [Path(v['path']) for v in context_views.pick(case.original_image, [p for _, p in tg], Path(folder).parent / 'context_photos', [(p, k, (255, 200, 0)) for k, p in tg])] if tg else []
    except Exception as e:
        Path(folder).parent.mkdir(parents=True, exist_ok=True); (Path(folder).parent / 'context_photos_error.txt').write_text(str(e))
    if photos:
        prompt += f'\nCONTEXT PHOTOS: the last {len(photos)} images are other real DSLR photos of this frame\'s contact regions (different viewpoints); each current contact target is drawn as a yellow dot labelled with its feature (projection ignores occlusion). Use them to judge whether a target is on the intended, unobstructed surface before proposing contact_revisions.\n'
    def validate(d):
        validate_author(d, feats, sp)
        validate_revisions(case, d)
    return invoke(folder, prompt, [case.original_image, *vimgs, *sheets, *photos], validate)


VIDEO_CONTACTS = '''
VIDEO CONTACTS: this keyframe's contacts were planned AUTOMATICALLY from the video
(a re-plan agent + ray grounding), not authored by you, and can be wrong: a contact the video does not show, or a target off the surface
the limb really rests on (e.g. a bedding roll or a mattress edge the scan lacks). Compare every contact with image 1 (the video frame).
Repair the POSE and, where the video disagrees, the CONTACTS in "contact_revisions":
  move  {{"body_part": f, "new_target_world": [x,y,z], "reason": str}}: where the frame shows the limb resting (keep the limb's visible height
        when the supporting thing is missing from the scan)
  drop  {{"body_part": f, "action": "drop", "reason": str}}: the frame shows this part free (not touching anything)
FIXED plan contacts {fixed} may be moved on their own surface but never dropped. Revised contacts run as an extra candidate next to the
original ones; the shared score (scene, contacts, VPoser, a VLM look against the video frame) picks. Contacts (agent confidence = the
re-plan agent's own; position = how the target was grounded; dist = failed pose to target):
{table}
'''


def video_contact_note(case, contacts, protected):
    import numpy as np
    V = np.load(case.selected, allow_pickle=True)['verts_world'][0]
    rows = []
    for c in contacts:
        t = c.get('target_position_world') or c.get('target_world'); ids = (c.get('body_patch') or {}).get('vertices') or []
        d = round(float(np.linalg.norm(V[ids].mean(0) - np.asarray(t, float))) * 100, 1) if t is not None and ids else None
        rows.append(dict(body_part=c['body_part'], surface=c.get('surface_id') or c.get('object_id'), target_world=[round(float(x), 3) for x in t] if t is not None else None,
                         agent_confidence=(c.get('confidence') or {}).get('agent'), position=(c.get('confidence') or {}).get('position'), dist_cm=d, fixed=c['body_part'] in protected))
    return VIDEO_CONTACTS.format(fixed=json.dumps(sorted(protected)), table=json.dumps(rows))


def validate_author(d, feats, sp):
    """Validation of the draft author's proposal (a failed assert = one of invoke's 2 tries, then ValueError). NUMERIC values outside their range are clamped in place and recorded in d['clamp_notes'] (pelvis offset +-0.25 m,
    negative joint weights -> 0, b_params into policy b_param_space, non-body freeze_joints dropped) instead of rejecting the proposal; only
    structure (missing keys, unknown joint / contact feature, duplicate binding, empty modified_joints, non-finite numbers) still retries.
    Returns the notes."""
    notes = []
    for k in ('phase', 'diagnosis', 'posture_intent', 'validation_criteria', 'expected_tradeoffs'): assert isinstance(d[k], str) and d[k], k
    assert np.isfinite(float(d['root_yaw_delta_deg']))
    off = np.asarray(d['pelvis_offset_world_m'], float); assert off.shape == (3,) and np.isfinite(off).all(), 'pelvis_offset_world_m: [dx,dy,dz]'
    cl = np.clip(off, -.25, .25)
    if not np.array_equal(cl, off): notes.append(f'pelvis_offset_world_m {off.tolist()} clamped to {cl.tolist()} (|each| <= 0.25)'); d['pelvis_offset_world_m'] = cl.tolist()
    for n, x in d['joint_targets_world'].items(): assert n in JOINTS and np.asarray(x, float).shape == (3,) and np.isfinite(x).all(), n
    assert set(d['joint_weights']) == set(JOINTS), 'joint_weights: all 22 joints'
    for n, w in list(d['joint_weights'].items()):
        assert np.isfinite(float(w)), f'joint_weights.{n}'
        if float(w) < 0: notes.append(f'joint_weights.{n} {w} clamped to 0'); d['joint_weights'][n] = 0.
    for f, j in d['contact_joint_bindings'].items(): assert f in feats and feats.count(f) == 1 and j in JOINTS, f
    assert d['modified_joints'] and all(j in JOINTS[1:] for j in d['modified_joints']), 'modified_joints: body joints'
    for r in d.get('contact_revisions', []):   # a video repair may also drop a contact (action 'drop'; fixed_contacts.validate_revisions: video only)
        assert r['body_part'] in feats and r['reason'] and (r.get('action') == 'drop' or np.asarray(r['new_target_world'], float).shape == (3,)), r
    b = d['b_params']; bad = [j for j in b['freeze_joints'] if j not in JOINTS[1:]]
    if bad: notes.append(f'b_params.freeze_joints: dropped non-body joints {bad}'); b['freeze_joints'] = [j for j in b['freeze_joints'] if j in JOINTS[1:]]
    for k in ('support_root_shift_m', 'w_scene_in_body', 'w_pen', *(['w_self'] if 'w_self' in b else [])):
        lo, hi = sp[k]; x = float(b[k]); assert np.isfinite(x), f'b_params.{k}'; y = min(max(x, lo), hi)
        if y != x: notes.append(f'b_params.{k}: {x} clamped to {y} (range [{lo}, {hi}])'); b[k] = y
    assert isinstance(b['rationale'], str) and b['rationale'], 'b_params.rationale'
    if notes: d['clamp_notes'] = notes; print('CLAMP author proposal:', notes, flush=True)
    return notes


def judge(folder, phase_name, candidates, sheets, case=None):
    ids = [c['id'] for c in candidates]
    prompt = JUDGE.format(phase=phase_name, cands=json.dumps(candidates))
    prompt += evidence_exception_note(case) if case is not None else POSE_REVIEW_INSTRUCTION

    def validate(d):
        assert d['choice'] is None or d['choice'] in ids, 'choice must be a candidate id or null'
        assert isinstance(d['accepted'], bool) and (d['choice'] is not None) == d['accepted'], 'accepted <=> choice'
        for k in ('reason', 'remaining_issues', 'feedback_for_author'): assert isinstance(d[k], str), k
    return invoke(folder, prompt, sheets, validate)


PARAMS = '''One keyframe of a procedural human-scene motion ("{phase}") fails the unified pose gate after optimization (collision-first rigid A ->
rich-contact Stage B -> VPoser correction C).{context} The pose itself is kept; you choose OPTIMIZER PARAMETERS for a re-run of A/B/C on the
same input. These variants run anyway (do not repeat them): {safe}.
Propose {n} different variant(s) inside these bounds (values outside are clamped):
  A (rigid, whole body): rigid_max_shift_m {a_shift} (pelvis translation cap), rigid_max_angle_deg {a_angle} (rotation cap).
  B (local joints, root fixed unless support_root_shift_m > 0): scene_in_body true/false (also penalize scan points inside the body: the
  thin-shell scan hides sunk parts from the scene SDF), w_scene_in_body {sib} (its weight), w_pen {wp} (scene-SDF weight, default 50),
  w_self {ws} (default .01; cross-body self collision only, ignore overlap up to 2 cm, excludes same-limb pairs).
  support_root_shift_m {rs} (the body may translate as a whole instead of bending limbs), freeze_joints (body joints B must not move; [] = none).
  support_region_allowance_m (A and/or B, [0, 0.03]): how deep gluteal / posterior-thigh / back may sink into a seat IN THE LOSS (default
  0.03; the gate always allows 3 cm there); 0 makes the optimizer push the seat contact fully out.
  C inherits B's flags. Defaults: A cap 0.10 m / 10 deg with scan-points-in-body ranking; B without scene_in_body.
Rule: when seated, back / back of the thighs / buttocks may sink a little into the seat (6 cm); a whole limb through the scene may not.
Images: 1) {img1}; 2) evidence sheet of the failed pose (scan points inside the body in red, joints in blue).
Return ONLY JSON: {{"diagnosis": str (what fails and which parameter addresses it), "variants": [{{"name": str, "A": {{...}}, "B": {{...}},
 "rationale": str}}] (exactly {n})}}
Body joint names: {joints}.
UNIFIED METRIC OF THE FAILED POSE (limbs: region-aware depth / raw / non-support pass-through; contacts: normal gap to the scan and tangential
offset from the target with their tolerances):
{diag}
'''


def param_author(folder, case, diag, sheets, conf, safe_names, n):
    """the model proposes n A/B/C parameter variants inside
    abc_config.json search_space for a keyframe that fails the unified gate (keyframe_repair/param_search.py clamps and records them)."""
    sa, sb = conf['search_space']['A'], conf['search_space']['B']
    u = diag['unified']; brief = dict(failures=u['gate']['failures'], limbs=u['limbs'], contacts=u['contacts'], seated=u['seated'],
                                      feet_below_floor_cm=u['feet_below_floor_cm'], vposer_mean_joint_deg=u.get('vposer_mean_joint_deg'),
                                      scene_in_body_by_part=diag.get('scene_in_body_by_part'),self_collision=u.get('self_collision'))
    prompt = PARAMS.format(phase=phase_name(case), context=case.context, safe=json.dumps({k: {x: v[x] for x in ('A', 'B')} for k, v in safe_names.items()}),
                           n=n, a_shift=sa['rigid_max_shift_m'], a_angle=sa['rigid_max_angle_deg'], sib=sb['w_scene_in_body'], wp=sb['w_pen'],
                           rs=sb['support_root_shift_m'], ws=sb['w_self'], img1=case.image_note, joints=JOINTS[1:], diag=json.dumps(brief))
    prompt += evidence_exception_note(case)

    def validate(d):
        assert isinstance(d['diagnosis'], str) and d['diagnosis'], 'diagnosis'
        assert isinstance(d['variants'], list) and len(d['variants']) == n, f'variants: exactly {n}'
        for v in d['variants']:
            assert isinstance(v.get('A', {}), dict) and isinstance(v.get('B', {}), dict), 'A/B must be objects'
            assert isinstance(v['rationale'], str) and v['rationale'], 'rationale'
            for k, x in v.get('A', {}).items(): assert k in sa and np.isfinite(float(x)), f'A.{k}'
            for k, x in v.get('B', {}).items():
                assert k in sb, f'B.{k} not a search dimension'
                if k == 'freeze_joints': assert all(j in JOINTS[1:] for j in x), 'B.freeze_joints: body joints'
                elif k == 'scene_in_body': assert isinstance(x, bool), 'B.scene_in_body: bool'
                else: assert np.isfinite(float(x)), f'B.{k}'
    return invoke(folder, prompt, [case.original_image, *sheets], validate)


NATURAL = '''Naturalness check of one keyframe of a procedural human-scene motion ("{phase}").{context}
The pose was drafted procedurally (DRAFT), then fitted by the VPoser body prior (VPOSER_FIT; it keeps the pelvis, palms and soles and makes
the rest "natural"), then optimized against the scene (OPTIMIZED: rigid A, contact Stage B, VPoser-guided C). VPoser has not seen every
pose (e.g. legs hooked under roman-chair rollers, crossed legs on a sofa) and can change a correct draft pose into a wrong one. The drift
measures below request inspection only; no centimetre difference alone rejects a fit.
Images: 1) {img1}; then one evidence sheet per pose, in this order: {order} (case camera, orbit views, close-up; scan points inside the
body in red, joints in blue).
Decide which pose best matches the planned action/phase and is anatomically plausible:
 - "keep_vposer": the VPoser/optimized joint configuration is right (or at least as good as the draft);
 - "revert_to_draft_joints": the draft is right for some joints and VPoser changed them wrongly; list exactly those body joints in "joints"
   (they will take the draft's local rotations and be kept fixed in Stage B);
 - "needs_redraft": none of the poses is acceptable for the phase (the keyframe must be re-authored).
Return ONLY JSON: {{"best_pose": "draft" | "vposer_fit" | "optimized", "verdict": "keep_vposer" | "revert_to_draft_joints" | "needs_redraft",
 "joints": [body joints] (non-empty only for revert_to_draft_joints), "reason": str}}
Body joint names: {joints}.
DRIFT AND GATE:
{brief}
'''


