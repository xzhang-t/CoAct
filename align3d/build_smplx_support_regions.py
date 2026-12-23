"""Seated support regions of the SMPL-X body.

Deterministic vertex masks on the SMPL-X topology (10475 vertices, same for male/female/neutral), built from the NEUTRAL rest
template only (no data, no hand labels):
  posterior rest-pose vertex normal facing backwards: n_z < POST_NZ (SMPL-X rest frame: +y up, +z forward, +x = body left)
  gluteal posterior, LBS weight of pelvis+hips >= .5, hip_y - GLUTE_BELOW <= y <= pelvis_y + GLUTE_ABOVE
  posterior_thigh (left/right) posterior, LBS weight of that hip+knee >= .5, knee_y + KNEE_ABOVE <= y <= hip_y - THIGH_TOP
  back posterior, LBS weight of pelvis+spine1-3+collars >= .5, pelvis_y - SACRUM_BELOW <= y <= collar_y + BACK_ABOVE,
              |x| <= shoulder |x| (lower + upper back incl. sacrum; no arms, neck, flanks)
  support union of the above. Everything else (front/sides of the legs, shins, feet, arms, hands, head, chest, belly) is not.
  limb per-vertex LBS-argmax group for the pass-through report: trunk, head, left_leg, right_leg, left_arm, right_arm.
Regenerate (numpy only, login node is fine): python align3d/build_smplx_support_regions.py [--model SMPLX_NEUTRAL.npz] [--out ...]
Consumers: align3d/support_regions.py (optimizer --support_region_allowance, keyframe_repair, motion_score/score.py)."""

POST_NZ, GLUTE_BELOW, GLUTE_ABOVE, KNEE_ABOVE, THIGH_TOP, SACRUM_BELOW, BACK_ABOVE = -.25, .12, .02, .04, .0, .02, .03
LIMBS = ['trunk', 'head', 'left_leg', 'right_leg', 'left_arm', 'right_arm']
# SMPL-X joint index -> limb (0 pelvis 1 lhip 2 rhip 3 spine1 4 lknee 5 rknee 6 spine2 7 lankle 8 rankle 9 spine3 10 lfoot 11 rfoot 12 neck
# 13 lcollar 14 rcollar 15 head 16 lshoulder 17 rshoulder 18 lelbow 19 relbow 20 lwrist 21 rwrist 22 jaw 23/24 eyes 25-39 lhand 40-54 rhand)
JOINT_LIMB = {**{j: 'trunk' for j in (0, 3, 6, 9, 13, 14)}, **{j: 'head' for j in (12, 15, 22, 23, 24)},
              **{j: 'left_leg' for j in (1, 4, 7, 10)}, **{j: 'right_leg' for j in (2, 5, 8, 11)},
              **{j: 'left_arm' for j in [16, 18, 20] + list(range(25, 40))}, **{j: 'right_arm' for j in [17, 19, 21] + list(range(40, 55))}}






