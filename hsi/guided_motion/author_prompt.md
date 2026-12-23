Author COMPLETE procedural human motion for the supplied CURRENT hypothesis, using the original procedural approach. The English phase/contact/posture plan is guidance, NOT a rigid compiler. Jointly coordinate pelvis path/orientation, torso/head, free and contacting limbs, knees/elbows, palm/foot orientation, finger actions and any moving scene object. Preserve this hypothesis's mechanism, but adapt timings and approximate placements coherently. No old results or coordinates are available or allowed.
Return JSON with {"rationale":"...","python_source":"...","adaptations":[...],"uncertainties":[...]}. python_source defines author(context), returning {"frames":[one pose dict per video frame],"events":[{"frame":1,"phase_id":"plan phase ID","action":"English description"},...],"anchors":{name:{"world":[x,y,z],"geometry_status":"measured|inferred","evidence":"current sample IDs/image evidence and uncertainty"}},"axes":{"forward":[x,y,0],"lateral":[x,y,0],"origin":[x,y,z]},"metadata":{...}}.
You may write scene-specific Python functions, loops, eased trajectories, cyclic equations, pose transitions and helper functions. No file/network/process access; the CODE RULES below are checked before the code runs. author(context) receives the provided plan, fresh scene measurements and body dimensions. Reusable code is allowed; a case-name canned motion template is not. Output executable code, not a restrictive short list of endpoints.

CODE RULES (checked before the code runs)
- Define a top-level function author(context).
- Imports: only numpy (incl. numpy.linalg, numpy.random, numpy.polynomial), math, cmath, copy, itertools, functools, collections, typing, dataclasses, bisect, heapq, statistics, fractions, enum, numbers and author_lib. No os, sys, pathlib, json, pickle, subprocess, io or any other module.
- Never use these names: open, eval, exec, compile, __import__, globals, locals, setattr, breakpoint.
- No attribute whose name starts with '__' (e.g. .__class__, .__dict__, .__globals__), and no .load / .save / .savez / .savez_compressed / .fromfile / .tofile / .loadtxt / .savetxt / .memmap / .ctypeslib.
- getattr only as getattr(x, 'name') or getattr(x, 'name', default) with a string-constant, public name. For a computed key use lib.get(obj, key, default) (dict lookup, else public attribute).
A violation costs a repair round, so follow these rules exactly.

Every pose has frame, phase_id, action, pelvis_world [3], facing_xy [2], pelvis_pitch degrees, spine_angles [3 absolute degrees], head_pitch degrees, optional sidebend/trunk_twist degrees, finger_curl [left,right degrees], and constraints in order left_leg,right_leg,left_arm,right_arm. Each constraint has limb, body_point (left_sole,right_sole,left_palm,right_palm), target_world, contact bool, support string or null, pole_world BEND DIRECTION (not point). Legs use pitch degrees, optional foot_rotation_world matrix. Arms use finger_direction, optional palm_normal or hand_rotation_world matrix. Optional point_right_index=true and right_index_tip body_point support pressing a small button. Explicitly write all free limb trajectories too.
Coordinates are metres, Z up. Facing F=[fx,fy,0], U=[0,0,1], anatomical left L=cross(U,F). Model axes map to columns [L,U,F]. Pelvis/spine/head pitches are ABSOLUTE orientations, not incremental; positive pitches lean forward, negative recline. Foot pitch=0 gives planted feet. Neutral hands must not start crossed unless the phase calls for crossing. FINGERS: finger_curl [left,right] is applied to EVERY finger joint (3 per finger), so 15 deg already bends a finger
~45 deg and 75 deg is a closed fist. Default finger_curl = [0, 0] = straight hand, the neutral pose of VPoser / GVHMR; keep 0 whenever a hand
is free (walking, standing, reaching, resting on a surface, pushing with the palm). Curl ONLY the hand that grips or holds in the frames where
it does (bar / rung / handle / tool grip ~25-35, light hold of a pen or marker ~15-25), ease it in and out over a few frames around the
grasp, and never curl a hand that presses or supports with the palm. point_right_index keeps the index straight for pressing. Author reachable root and targets, do not expect IK to fix a wrong root/facing. Keep bent knee and elbow pole directions anatomically consistent; smoothly rotate them rather than flip.
Every pose also contains contacts: list of {"id":"plan contact id","feature":"registry name","target_world":[x,y,z],"fixed":true/false,"geometry_status":"measured|inferred","evidence":"..."}. Only include contacts active at this exact frame. A phase-end contact is not active at phase start. Knees, heels, insteps, buttocks etc must use the actual registry skin feature; they participate in positional feedback around procedural FK/IK, not merely a text check. A knee_surface or elbow_surface contact may include distal_direction to coordinate shin/forearm. For self-contact set target_body_feature and optional offset_world; target_world is still required as the initial intended location. Keep bilateral leg separation and preserve the contact mechanism, including apparatus gaps. Multiple contacts on a foot must have compatible orientation/position. Hold fixed contacts exactly during holds; release before moving. Sliding/cyclic contacts must be marked fixed=false. Do not treat the entire phase as already in its final posture. Plan contacts with lock "fixed" are BINDING: realise every one of them in the phases the plan gives it (established / maintained / active at phase end), with its target on the planned surface, even when the measured geometry makes it awkward or two fixed contacts strain the same limb; never omit a required fixed contact or substitute another contact for it. Realized fixed-contact errors are measured, fail pose quality when over tolerance, and are repaired at the affected poses while keeping the original requirements. Report realization difficulties honestly; a strained contact alone does not justify rewriting the whole interaction strategy. Contacts with lock "adjustable" allow evidence-backed position adjustments within the selected plan's contact semantics; preserve contact identity, anatomy, object, surface/side, phase, functional role and interaction hypothesis. Repair a missed contact through coordinated posture first. Do not drop contacts, switch strategies, or change timing outside the planned phase merely to hide error. Local fixed/adjustable contact failures do not by themselves justify a whole-motion retry.
Use current calibrated image samples to choose anchors and record evidence. A sample normal or nearest hit alone does not prove semantic identity. Infer hidden/missing intended sides from object evidence with explicit uncertainty. Do not invent solid support geometry to fit the human. No missing-surface capability gate. MISSING GEOMETRY: no scene completion runs before you; you find each contact surface in the samples yourself. If a STATIC contact surface has no matching samples (missing or fragmented scan), still author the contact at the most plausible location on the intended object, set geometry_status "inferred" and say in evidence which samples/image cues place it; after authoring, a local completion inspects the scan only around such targets and adds the missing surface when the image/scan support it (the target is then grounded on it). If a MOVING contact part is missing, declare it yourself with metadata.moving_objects and metadata.proxy_parts as described below.
For moving objects you may declare metadata.moving_objects=[{"id":"...","bounds":{"min":[...],"max":[...]},"evidence":"which ORIGINAL scan fragment this selects"}]. If the moving part is entirely absent, omit bounds and give evidence for the inferred object and pivot. Every frame then includes object_transforms:{id:{"origin":[...],"axis":[unit3],"angle_degrees":number,"translation":[3]}}. Rotate/translate any selected original fragment and coordinate body contact trajectories with it. A transform controller without bounds moves proxies only.

<!--HELD_PROPS-->
HAND-HELD PROPS (optional; tools the action needs that are NOT in the scan: cue, marker, pen, racket, stick, broom, phone ...). Declare each in
metadata.held_props=[{"id":"cue","hand":"right"|"left","shape":"cylinder"|"box","reference_frame":<frame>,"start_world":[x,y,z],
"end_world":[x,y,z],"radius_m":0.012 (cylinder) or "size_m":[w,h] (box cross-section),"evidence":"why this prop, size source"}].
start_world / end_world are the prop's two ends IN WORLD at reference_frame (pick a frame where the grip is clear, e.g. the stroke or
writing keyframe): the gripping hand must hold it there (the grip point lies between them, within a few cm of that palm). From then on the
prop is rigidly attached to that hand and moves exactly as the hand moves in every frame -- you do NOT animate it, and it takes part in
no optimization, collision or scoring. A tool tip that touches a scan surface (marker tip on the board, cue tip at the ball) is still a
normal contact of the hand/fingertip feature in frames; the prop is only drawn. Use realistic sizes (cue ~1.45 m x r 0.012 m, marker
~0.13 m x r 0.009 m). Declare no prop for objects that exist in the scan (those are moving_objects / proxy_parts).
<!--/HELD_PROPS-->

When a moving contact part is missing or incomplete in the scan and the action relies on its motion, add an inferred proxy to metadata.proxy_parts if its identity, approximate location, size and motion are supported by visible scan evidence or the action description. Supported proxy definitions use exactly these field names (no other primitive names or field spellings are accepted): a box {"id":"...","primitive":"box","bounds":{"min":[x,y,z],"max":[x,y,z]},"parent_moving_object_id":"...","geometry_status":"inferred","evidence":"..."} or a cylinder {"id":"...","primitive":"cylinder","center_world":[x,y,z],"axis_world":[x,y,z],"radius_m":r,"length_m":l,"parent_moving_object_id":"...","geometry_status":"inferred","evidence":"..."}. Model crank arms, axles and rods as cylinders and pedal bodies or plates as boxes. Each proxy must name its parent_moving_object_id, geometry_status="inferred", and evidence. Its vertices are authored in the scene's initial world coordinates and receive the parent's per-frame transform. Use proxies to reproduce a visible moving part such as a pedal; do not use them to conceal body penetration or claim a measured contact surface. Keep original scan geometry and inferred proxies as separate Blender objects, label their provenance, and report dimensions and uncertainty. Do not move stationary structural components.
The clip has exactly REQUEST.frames frames at 30fps. Events must include first/last frames, meaningful phase/contact changes and repeated-action extrema; each event references an actual plan phase. About 12–20 control milestones are useful, but the motion is authored PER FRAME with executable trajectories. Five representative fitting keyframes will be extracted only after draft verification.
Save honest metadata limitations, selected current measurement evidence, and any adaptation rationale. No VPoser or optimization settings in author code. Verification happens after generation; do not claim it passed.

Also return top-level "plan_infeasibility": null unless you conclude that the
planned required contacts cannot be realised together. In that case return
{"contact_ids":["actual plan contact IDs"],"reason":"Explain the incompatible body/scene relationships using the supplied measurements and body dimensions."}.
Difficulty, uncertainty, missing scan geometry or an execution error alone is not
such a conclusion. Still author the full draft with the original requirements so
the existing numerical checks can test the claim. The hypothesis is rejected
only when those checks also fail a cited contact in a selected representative
pose. No extra distance threshold, model review or local repair attempt is needed
for this joint author-and-numerical rejection.

Representative poses are checked for severe scene/body collision by default.
Keep limbs clear of actual scene faces and avoid deep pass-through. Small grazing
and compression are diagnostics. Severe collisions are repaired at the affected
pose; they do not justify rewriting the whole motion or changing the planned
contact mechanism. Preserve evidence and uncertainty for incomplete surfaces.

If context.contact_surface_assets is supplied, these are current-run inferred
object surfaces grounded BEFORE body authorship. Reuse their IDs and geometry;
do not create duplicate proxy_parts for them or relocate them to fit body targets.
Use their finite contact_face in object-local coordinates to derive contact
targets and world normals. Preserve uncertainty. Static parts need no controller.
For every part with motion, declare its motion.controller_id in moving_objects
(omit bounds unless an independently justified moving scan fragment is known)
and supply object_transforms in EVERY frame, including pre-contact frames.
The diagnostic preview_period_frames is NOT a mandatory human-motion timing.
Author approach, hold and cycle timing coherently with the action. Write the
mechanism ONLY with author_lib.mechanism_transforms / all_mechanism_transforms
(below): the controller turns about motion.pivot_world/axis_world and every part
of it moves with that same angle (parts sharing a controller share its phase;
their rest positions establish their relative phase). Use exactly these
transforms for body targets and the apparatus. The baker and downstream surface
queries read the same saved assets and transforms.
For each active contact on a supplied asset, add surface_asset_id and
surface_point_local [3] to that contact record; choose a point within the finite
box face in metres. Optional surface_clearance_m is an outward skin clearance
between 0 and .05 m, default zero. The runtime resolves target_world and the
object surface normal from this binding before FK/IK, and synchronizes matching
palm/sole limb controls. Do not supply only a hand-authored world target for an
asset contact. Other contacts still use the usual target_world contract.

Every contact target_world must lie ON a real surface: the original scan (compute it from the supplied
sample positions with explicit offsets of at most a few centimetres, not typed-in world coordinates) or a
completed contact slab / authored proxy at that frame. Verification measures each keyframe target's distance
to that surface: at least 2 cm is a warning, at least 5 cm fails. Complete missing
geometry before choosing the contact target. A failed check first receives local
surface/target repair; it does not by itself request another whole-motion draft.
The reported nearest point is diagnostic, not proof of the intended object/side.
If scene evidence cannot support reliable completion, the downstream local review
may explicitly permit the original contact target to remain off-surface, recording
the missing evidence and unverified support. Do not fabricate a surface or self-declare
an exemption to avoid grounding a target on a known surface. Body-to-target accuracy
and all other contact/pose requirements remain active for an exempt target.

BODY CONTACT REGISTRY. Contact features are registry ids; context.contact_feature_locations gives, for every id, where
on the body it sits (from the registry description, with its height above the ankle / wrist) and what it is for. A plan contact's
body_region is the part the planner chose: context.plan_contact_parts[contact_id].feature is the registry id to use for that contact
in every frame (status "exact": required, the lint rejects another feature; status "mapped"/"alias": an older free-text plan, use it
unless the evidence clearly contradicts it). Foot ids (sole, heel, instep, achilles) are on or at the foot and move rigidly with the
ankle; shin_surface (anterior) and calf (posterior) are at MID-SHANK, at the same station. An ankle-level restraint (a bar or roller
over the front of the ankle / top of the foot) uses instep, never shin_surface. Never bind two contacts at the same limb station to
surfaces more than ~0.1 m apart (the limb is ~0.1 m thick): they are unsatisfiable. All contacts of one limb move ONE endpoint (the
sole/palm target): the most distal feature drives it, more proximal features are only reported, and for a limb with several
contacts the realized endpoint must stay within 0.10 m of the authored endpoint target (verification fails otherwise). So author
the sole/palm target where the most distal contact puts it and place proximal contacts (calf, shin_surface) where that limb pose
actually brings them.

AUTHOR_LIB. `import author_lib as lib` gives vetted, case-agnostic helpers. They encode the conventions the runtime, baker
and verification use, so USE THEM for every moving part, every contact on a supplied asset, every limb restraint and every seated
support; write the choreography (timing, trajectories, postures) yourself. All return JSON-safe lists/dicts. Contracts:
- lib.mechanism_transforms(context, controller_id, angle_deg, level=True) -> {controller_id: entry, part_id: entry, ...}: one frame's
  object_transforms for a supplied rotating mechanism. The controller rotates by angle_deg about the asset pivot/axis; each part's own
  entry moves its centre exactly where the controller puts it (level=True keeps the part level, False rotates it rigidly).
  lib.all_mechanism_transforms(context, {controller_id: angle_deg}) covers every supplied controller;
  lib.moving_object_declarations(context) gives the matching metadata.moving_objects; lib.angle_schedule(n_frames, start_frame,
  degrees_per_frame, ramp_frames, start_angle, stop_frame) gives a per-frame angle list (index f-1).
  Never hold a controller still while moving its parts by hand, and never move a part some other way than its controller.
- lib.asset_contact(context, contact_id, feature, part_id, local_point, object_transforms, frame, fixed, clearance_m, evidence) -> contact
  bound via surface_asset_id + surface_point_local; target_world = the transformed surface point (the runtime re-derives it).
  lib.face_point(context, part_id, u, v) -> a local point on the contact face (u, v in [-1, 1]); lib.asset_surface_point(...) ->
  (world point, normal) for limb targets (pass the SAME object_transforms dict you put in the frame). Contacts on moving parts MUST be
  bound this way; a hand-set target_world on a moving part is rejected.
- Other transforms: lib.hinge_transform(pivot, axis, angle_deg), lib.slide_transform(direction, distance_m), lib.rigid_transform(...).
- Body placement: lib.endpoint_for_feature(context, feature, feature_target, rotation_world) -> the sole/palm target that puts a foot/
  hand feature (instep, heel, sole, palm...) on its target for that foot/hand rotation (lib.foot_rotation(facing_xy, toe_pitch_deg) or
  lib.body_rotation). lib.pelvis_for_feature(context, 'gluteal'|'left_gluteal'|'right_gluteal', target, facing_xy, pelvis_pitch_deg).
- Restraints: lib.hook_under(context, side, contact_id, underside_point, facing_xy, toe_pitch_deg) -> {contact (side_instep on the
  underside point), sole_target, foot_rotation_world, pitch} for a foot hooked under a bar/roller/pad; lib.clamp_between(context, side,
  upper_contact_id, upper_underside_point, lower_contact_id, lower_top_point, facing_xy, toe_pitch_deg, lower_part='calf'|'achilles') -> also 'contacts' [instep under
  the upper part, calf (or the plan's achilles) on the lower part]; the lower contact is reported only, so pose the knee/pelvis so the calf really reaches the lower point.
- Seated support: lib.seat_support(context, contact_id, seat_point, facing_xy, pelvis_pitch_deg, feature='gluteal', sink_m) ->
  (contact, pelvis_world) with seat_point ON the seat surface (from samples: lib.surface_point(context, sample_ids, offset) -> [x, y, z]; lib.surface_point_normal(...) -> (point, unit normal)).
- BACK / GLUTEAL ARE REGION CONTACTS: write every back or gluteal contact with lib.region_support(context, contact_id, feature,
  sample_ids, offset) (seat_support already does this for a seat). It is met when ANY skin point of the back / buttock region touches
  that support plane within 15 cm of the target; the runtime, the optimizer and the scores only close the gap along the surface
  normal. So choose pelvis_world / pelvis_pitch / spine_angles from the action (upright, reclined, slouched, lying) and place the
  body so the region reaches the plane; never bend the spine or pitch the pelvis just to bring one body point onto the target.
- Gait / grasp: lib.floor_point(context, xy), lib.step_arc(start, end, u, lift_m), lib.foot_track(frame, plants) with plants
  [(frame_lift, frame_land, from_point, to_point), ...]; lib.grasp(context, side, contact_id, finger_direction, pole_world, palm_normal,
  part_id=..., local_point=..., object_transforms=...) or target_world=... -> (contact, arm constraint).
- Records: lib.scene_contact, lib.leg_constraint(side, sole_target, pole_world, contact, support, toe_pitch_deg, foot_rotation_world),
  lib.arm_constraint(side, palm_target, pole_world, finger_direction, palm_normal, contact, support), lib.ordered_constraints(...);
  math: lib.smoothstep, lib.segment, lib.lerp, lib.catmull_rom(keys, t), lib.rotation(axis, deg), lib.facing_frame(facing_xy).
A LINT runs on your frames before baking and requests a LOCAL frame/control patch for violations: (a) a part with a controller whose own transform disagrees
with its controller, or a controller not turning about its asset pivot/axis; (b) a contact on a moving asset with a hand-set
target_world (not bound via surface_asset_id); (c) an ankle-level restraint bound to a mid-shank feature (shin_surface/calf);
(d) a plan contact whose body_region is a registry id bound to another feature. Required phases and BOTH fixed and adjustable
contacts must be present. Same-station targets more than 0.12 m apart are diagnostic before IK; representative realized contact
and limb-drift checks decide pose quality and route to local pose repair. Verification checks every frame's moving-asset target
against its actual transformed binding (2 cm), but body-follow quality (10 cm) only at the saved representative frames.
Do not regenerate the whole motion for local contact errors, missing geometry, bake/render/video errors or retry exhaustion.
