"""Analytical two-bone IK with explicit, saved scene/body-point constraints.

No previous poses, VPoser, collision optimization or hand-refinement model.
Joint rotations remain a baked SMPL-X pose. Small endpoint corrections account
for pose-corrective skinning when matching a mesh patch instead of a joint.
"""
PATCHES={'left_palm':[4598,4665,4666,4691,4794,4851,4852,4853,4879,5394],
 'right_palm':[7334,7355,7402,7427,7530,7587,7588,7589,7615,8128],
 'left_sole':[5791,5794,5806,5813,5850,5851,5906,5907,5908,5909,5912,5913],
 'right_sole':[8485,8488,8500,8510,8511,8544,8545,8600,8601,8602,8603,8606,8607,8608,8609],
 'right_index_tip':[7669]}



