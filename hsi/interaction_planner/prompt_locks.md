CONTACT LOCK LABELS. Later stages fit the plan to a generated video, which may show a different contact than planned (a
person sitting on the saddle in a standing-pedaling hypothesis). The labels say which contacts the video may change.

Every nested contact gets "lock":
- "fixed": the contact DEFINES this hypothesis/mode: whether it happens, which body part, which object part. The video only decides
  its timing and the exact point; it can never be dropped or moved to another body part / object part. Example: seated pedaling,
  buttocks (gluteal) on the saddle top.
- "adjustable": only the rough body part and object are planned; the exact placement may follow the video (hand position on the
  handlebar, foot placement on the floor while walking).
Optionally "lock_rationale": one short sentence.

FORBIDDEN CONTACTS. "forbidden_contacts" lists the body part <-> object part pairs this
mode must NOT have, even when a generated video shows them -- typically the contact that defines a sibling mode: standing pedaling
forbids buttocks (gluteal) / back of the thighs on the saddle top, because seated pedaling is a different hypothesis. The video chain's
contact reviewer never adds a forbidden pair and the optimization keeps it apart with a much larger collision weight. Each entry:
  {"id": "no_<part>_<surface>", "body_regions": [BODY CONTACT REGISTRY ids], "surface_ids": [this plan's surface ids],
   "object_part": "short name of the object part", "phases": [this plan's phase ids], "rationale": "one sentence"}
Phases: list ONLY the phases whose posture
defines the mode difference (standing pedaling: the rise onto the pedals and the pedaling phases -- NOT the approach, the grasp or the
leg swing over the frame, where touching the saddle is incidental). Do not use "all".
Rule: when another mode rests weight on a body part (support / rest) that this mode never uses, forbid that body part on that object
part in this mode. Never forbid a contact this mode itself plans in the same phases. Use [] when nothing distinguishes the modes this way.

A contact that defines the chosen mode remains fixed. Hands/feet whose exact
placement is a detail remain adjustable. Do not invent forbidden pairs beyond the
rule above (touching that is merely unplanned is handled by ordinary scene collision).
