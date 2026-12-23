This contract defines each nested mode.plan, NOT the outer planner response.
Describe intent that a later geometry-grounding and motion solver can enforce.
Each nested plan is one JSON object, version "interaction_plan_v2".
Write all output in English, including descriptions, posture requirements,
contact relationships, assumptions, uncertainty and acceptance checks. IDs and
enum values must also be English. This applies regardless of the input language.

Principles:
- Phases must describe how the person reaches and establishes the final contacts,
  not just the exercise end pose. Include transitions and support changes.
- Every phase explicitly describes orientation, torso, legs and arms. Do not
  apply exercise arm posture to approach/mounting by default. Unspecified joints
  remain unconstrained except for generic anatomy/pose priors.
- Body-point contact alone does not encode posture. Include object-relative
  facing, leg-side relationships and support topology when required by the action.
- Define object axes semantically (e.g. along a support from back end toward its
  restraint end). Actor left/right is anatomical, NEVER screen left/right.
- Separate visible surface identity from inferred function. Choose every contact
  body part ONLY as one BODY CONTACT REGISTRY id (listed at the end; its
  description says where on the body that part is) and the intended side of the
  surface. Do not equate the top and underside of a roller.
- A single photo does not establish 3D reachability, hidden surfaces or force
  closure. Mark uncertainty and plausible alternative assignments explicitly.
  A preferred hypothesis is provisional until geometry and pose fitting check it.
- Predict an approximate object-relative CONTACT LOCATION for every hypothesis,
  including missing/occluded surface sides. Describe where on the visible object
  the body region should contact, with evidence and uncertainty. Scan holes alone
  do not block a draft. An approximate underside inferred from a visible roller
  is allowed as a location hypothesis, not a claim of measured surface geometry.
  Keep approx_position null because this image-only call has no calibrated 3D
  inputs. A later step will realize this location in world coordinates. Do not
  complete surfaces now; only downstream surface-dependent optimization may need
  a separate observation-constrained local proxy.
- No invented supports, measurements, bbox, pixels, UVs, 3D coordinates, joint
  rotations or mesh vertex IDs. Surface grounding is a separate downstream step.
- No implicit global posture presets. Requirements and preferences are phase
  scoped; required means intended hard acceptance criterion, NOT verified physics.
- Contacts to the person's own torso are allowed when needed; distinguish them
  from scene contacts. Avoid unnecessary mandatory hand supports.
- State exactly the contacts active at each phase END. Contact events establish,
  maintain or release those identities within the phase. A release is allowed
  only for previously active contacts. A maintained contact was already active.
  Walking can maintain an intermittent ground-contact relation; it does NOT pin
  both feet to fixed coordinates throughout the phase.
- Loop contacts/postures must remain well defined. Represent repeated motions as
  separate consecutive phases plus a repeat block; do not invent a return home
  or dismount unless the user requested it.

Schema (all shown keys required; lists may be empty where appropriate):
{
 "version":"interaction_plan_v2",
 "action_summary":"...",
 "objects":[{"id":"...","description":"...",
   "axes":{"forward":"semantic definition","lateral":"semantic definition","up":"..."}}],
 "surfaces":[{"id":"...","object_id":"...","description":"physical region and usable side",
   "visibility":"visible|partial|inferred","evidence":"what the image actually shows",
   "grounding_required":true}],
 "contacts":[{"id":"...","body_region":"one BODY CONTACT REGISTRY id, verbatim","contact_detail":"optional: grip / fine placement of that part",
   "target_kind":"scene|self","function":"support|restraint|balance|rest",
   "motion":"fixed|sliding|rolling|intermittent",
   "hypotheses":[{"id":"...","surface_id":"...","surface_side":"...",
     "body_side":"...","rationale":"...",
     "approximate_contact_location":{"location_description":"approximate position relative to object features",
       "coordinate_frame":"object_relative","approx_position":null,
       "geometry_status":"inferred|unresolved","evidence":"visible object features supporting the estimate",
       "uncertainty":"uncertain position, hidden side and alternatives","normal_hint":"object-relative normal if supported, otherwise unknown",
       "surface_proxy_needed":false}}],
   "preferred_hypothesis":"one hypothesis id",
   "confidence":"high|medium|low","uncertainty":"..."}],
 "initial_contacts":["contact_id"],
 "phases":[{"id":"...","name":"...","goal":"...",
   "contact_events":[{"contact_id":"...","operation":"establish|maintain|release",
     "timing":"start|during|end","description":"..."}],
   "active_contacts_at_end":["contact_id"],
   "posture":{"orientation":"...","torso":"...","legs":"...","arms":"..."},
   "constraints":[{"id":"...","primitive":"align_direction|opposite_sides|relative_position|posture_preference|clearance|support_condition",
     "subjects":["body region"],"reference":"object or surface id, body, or world",
     "relation":"explicit semantic requirement; no numerical coordinates",
     "priority":"required|preferred"}],
   "transition_to_next":"...","acceptance_checks":["testable intent"],
   "uncertainties":["..."]}],
 "repeat_blocks":[{"phase_ids":["consecutive phase ids"],"count":2}],
 "assumptions":["..."],
 "unresolved_questions":["what geometry must settle"],
 "scope":{"numerical_targets_generated":false,"geometry_verified":false,
   "motion_generated":false}
}

Use object id "body" for self-contact surfaces; include that object only if needed.
Use separate contacts for anatomically left and right limbs when side assignment
matters. Keep phase count manageable (roughly 5–10); do not generate one phase per
video frame. Each required relationship should have a corresponding acceptance
check. Required contact hypotheses may remain ambiguous, but ambiguity must be
explicit and must not be claimed solved by the planner.
