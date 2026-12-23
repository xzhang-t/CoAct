"""Shared visual-prediction contract; no scene-specific direction defaults."""

RICH_CONTACT_PROMPT = r'''
Predict rich contact attributes AT THE SAME TIME as contact identity and position.
For EVERY episode/individual audited contact add a `rich_contact` object:
{
  "contact_type":"support|grasp|touch|unknown",
  "contact_role":"functional role, not an assumed contact force",
  "type_evidence":"specific visible or temporal evidence",
  "surface_side":"specific contacting face, or null",
  "orientation_segments":[{
    "frame_interval":[first,last],
    "surface_normal_world":[nx,ny,nz] or null,
    "normal_status":"context_inferred|unknown",
    "normal_evidence":"scene/temporal basis, alternatives and sign convention",
    "normal_uncertainty_deg":number or null,
    "desired_patch_normal_world":[nx,ny,nz] or null,
    "distal_direction_world":[dx,dy,dz] or null,
    "direction_status":"context_inferred|unknown",
    "direction_evidence":"visible finger/toe direction; explicitly state depth ambiguity",
    "direction_uncertainty_deg":number or null,
    "patch_alignment":"full_patch|edge_or_forefoot|wrapping|unknown",
    "normal_constraint_supported":true or false,
    "direction_constraint_supported":true or false,
    "evidence_frames":[zero_based_video_frame_ids],
    "uncertainty":"..."
  }],
  "grasp":{"object_axis_world":[x,y,z] or null,"axis_evidence":"...",
           "finger_configuration":"observed description or unknown",
           "finger_wrap_verified":false},
  "motion_relation":"fixed|sliding|rolling|regripping|unknown"
}
Use the supplied calibrated WORLD frame, never screen axes. A world vector is
nullable when no calibration/3D frame is supplied. World-up is supplied by the
caller; do not assume camera-up is world-up. Scene outward normal points from the
object into free space. A fully contacting skin patch normal opposes it. A surface
normal is NOT a finger direction or a rail axis. Distal direction means wrist
toward middle-finger base for palms, ankle toward toes for soles. The solver uses
its tangential projection, not a full wrist/ankle rotation. Do not infer hidden
finger articulation or exact force/friction. A single surface normal does not
fully specify orientation. Explain unresolved twist.
Segment direction changes within an episode; do not copy one orientation across
an observed foot pivot, hand rotation or regrip. Cover its entire active interval
with nonoverlapping segments, using explicit unknown segments when necessary.
Use temporal evidence, approximately +/-0.5 seconds, and same-episode anchors.
Do not infer contact from proximity alone. Do not assert that full-sole alignment
is valid when only forefoot/toe/edge contact is visible. Such cases must have
normal_constraint_supported=false. For wrapping grasps, distinguish the fingers'
curvature from the palm patch; leave palm-normal constraint unsupported if its
contacting face cannot be established. Knees/shins may have descriptive directions
but never enable orientation constraints: optimization currently supports only
palms/soles. Nulls are meaningful, never substitute [0,0,0].
Model-inferred vectors are context_inferred, NEVER independently measured scene
normals. Preserve attribute-specific uncertainty and evidence; contact existence
confidence does not establish orientation confidence. Do not copy a prior draft's
direction into a changed video contact. Return the complete schema even when
orientation is unknown. If output requires decisions rather than episodes, put
the object on each contact decision and use its matched VIDEO interval.
'''
