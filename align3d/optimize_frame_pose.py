"""Optimize one SMPL(-X) pose with explicit collision/contact/prior settings.

Collision modes: legacy local plane residual; scene_body coverage supplement;
scene_sdf static scene-volume distance queried at moving human points. Only
scene_sdf obtains all collision push directions from a precomputed scene field.
Legacy scene-in-body distances remain independent diagnostics in that mode.
Rich contact, self collision, VPoser, pose preservation and silhouette terms
are optional; the recorded command defines which terms actually participate.

Free variables: `body_pose` AND `transl` (root translation). transl matters
because the pelvis is SMPL's root: with it pinned, no joint angle can lift
the hips out of a surface, so the optimiser rotates the spine instead and
the torso slumps. `--freeze_transl` restores the pose-only behaviour.
NOTE: with no contact term, a free root de-penetrates partly by FLOATING —
nothing holds the body onto the surface it should rest on.

This is the per-frame, single-loss core of refine_no_agent.py. Terms added
since: contact (--contact_parts / --contact_region*), joint links/targets,
self-collision, VPoser, and a 2D SILHOUETTE term (--mask: the body rendered
from the npz camera must match the image model's human mask) plus an optional
uniform body SCALE variable (--free_scale) that the mask + contact pair pins.

Run in the `gvhmr` env (torch + smplx + hmr4d).

Example:
    python align3d/optimize_frame_pose.py \\
        --input_npz results/<scene>/<run>/3d/motion_decoded.npz \\
        --frame 60 \\
        --scene_dir $HSI_SCANNETPP/<scene>

Outputs (beside the input, suffixed with the frame index):
    <stem>_frame<NN>_pen.npz   refined single-frame verts + SMPL params
    <stem>_frame<NN>_pen.ply   refined body + scene mesh (--no_ply skips)
"""
import hsi_paths

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GVHMR_ROOT = hsi_paths.GVHMR
sys.path.insert(0, GVHMR_ROOT)

from check_collision_floating import _vertex_normals, _sdf_to_body
from joint_pose_regularization import resolve_joint_weights, weighted_pose_loss, pose_budget_loss
from penetration_loss import signed_body_distance, combined_clearance, coverage_report

# SMPLX body_pose rows 0..20 == kinematic joints 1..21 (pelvis is global_orient,
# hands/jaw/eyes live in separate params). Order matters — it indexes the mask.
SMPLX_BODY_JOINTS = [
    "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]
# SMPL (not SMPLX) 24-joint order — verts are converted to SMPL topology, so
# contact-vert attribution uses SMPL's LBS weights and this indexing.
SMPL_JOINTS_24 = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hand", "right_hand",
]
# part -> (joints, direction the contact surface lies in).
#   "down" = world -Z. Gravity gives the reference for free: the underside of
#            the body rests on upward-facing seats/floors.
#   "back" = the BODY's backward axis, derived per-frame from its joints. A
#            backrest is vertical, so gravity says nothing about it; the
#            reference must come from which way the body is facing.
CONTACT_GROUPS = {
    "butt": (["pelvis", "left_hip", "right_hip"], "down"),
    "feet": (["left_foot", "right_foot", "left_ankle", "right_ankle"], "down"),
    "back": (["spine1", "spine2", "spine3"], "back"),
    # hand+wrist as ONE part so a contact region isn't split between them
    "left_hand": (["left_hand", "left_wrist"], "down"),
    "right_hand": (["right_hand", "right_wrist"], "down"),
    "hands": (["left_hand", "left_wrist", "right_hand", "right_wrist"], "down"),
    # per-side feet, mirroring the hands: needed for --contact_region_part, where
    # each foot carries its own region and @feet would merge the two.
    "left_foot": (["left_foot", "left_ankle"], "down"),
    "right_foot": (["right_foot", "right_ankle"], "down"),
}
# Groups for --pen_parts (which penetrations COUNT). No direction: penetration
# is symmetric, unlike contact.
PART_GROUPS = {
    "hands": ["left_hand", "right_hand", "left_wrist", "right_wrist"],
    "arms": ["left_elbow", "right_elbow", "left_shoulder", "right_shoulder",
             "left_collar", "right_collar", "left_wrist", "right_wrist",
             "left_hand", "right_hand"],
    "right_arm": ["right_collar", "right_shoulder", "right_elbow",
                  "right_wrist", "right_hand"],
    "left_arm": ["left_collar", "left_shoulder", "left_elbow",
                 "left_wrist", "left_hand"],
    "legs": ["left_knee", "right_knee", "left_ankle", "right_ankle",
             "left_foot", "right_foot"],
    "right_leg": ["right_hip", "right_knee", "right_ankle", "right_foot"],
    "left_leg": ["left_hip", "left_knee", "left_ankle", "left_foot"],
    "torso": ["pelvis", "spine1", "spine2", "spine3", "left_hip", "right_hip"],
    "head": ["neck", "head"],
}


def _load_region(path):
    """(N,3) float32 contact points from .npy, or the first array in an .npz."""
    rp = np.load(str(path))
    if isinstance(rp, np.lib.npyio.NpzFile):
        rp = rp[rp.files[0]]
    rp = np.asarray(rp, np.float32)
    if rp.ndim != 2 or rp.shape[1] != 3:
        raise SystemExit(f"contact region {path}: expected (N,3), got {rp.shape}")
    return rp


def resolve_parts(spec):
    """'@hands,right_elbow' -> ['left_hand', 'right_elbow', ...] (SMPL names)."""
    names = []
    for tok in spec.replace(",", " ").split():
        if tok.startswith("@"):
            g = tok[1:]
            if g in PART_GROUPS:
                names.extend(PART_GROUPS[g])
            elif g in CONTACT_GROUPS:
                names.extend(CONTACT_GROUPS[g][0])
            else:
                raise SystemExit(f"unknown group @{g}; have "
                                 f"{sorted(set(PART_GROUPS) | set(CONTACT_GROUPS))}")
        else:
            names.append(tok)
    bad = [n for n in names if n not in SMPL_JOINTS_24]
    if bad:
        raise SystemExit(f"unknown part(s) {bad}; valid: {SMPL_JOINTS_24}")
    return sorted(set(names))


JOINT_GROUPS = {
    # '@all' freezes every joint → RIGID mode: the captured pose is preserved
    # exactly and only transl (+ global_orient) may move the body.
    "all": list(SMPLX_BODY_JOINTS),
    "head": ["neck", "head"],
    "arms": ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_collar", "right_collar"],
    "left_arm": ["left_collar", "left_shoulder", "left_elbow", "left_wrist"],
    "right_arm": ["right_collar", "right_shoulder", "right_elbow", "right_wrist"],
    "legs": ["left_knee", "right_knee", "left_ankle", "right_ankle",
             "left_foot", "right_foot"],
    "right_leg": ["right_hip", "right_knee", "right_ankle", "right_foot"],
    "left_leg": ["left_hip", "left_knee", "left_ankle", "left_foot"],
    "spine": ["spine1", "spine2", "spine3"],
}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_npz", required=True, type=Path,
                   help="motion_decoded.npz (or *_opt.npz) — needs body_pose, "
                        "betas, global_orient, transl, T_cam2world, faces, "
                        "scene_mesh_path.")
    p.add_argument("--frame", required=True, type=int,
                   help="Frame index to optimize.")
    p.add_argument("--scene_dir", default=None, type=Path,
                   help="ScanNet++ scene root: use the labeled "
                        "mesh_aligned_0.05.ply instead of the npz's mesh.")
    p.add_argument("--scene_mesh", default=None, type=Path,
                   help="Explicit scene mesh override.")
    p.add_argument('--scene_bundle',default=None,type=Path,
                   help='Resolved optimization_scene_bundle_v1; inherited from input NPZ when present')
    p.add_argument("--output_npz", default=None, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--native_smplx_model", type=Path, default=None,
                   help="Opt-in official SMPL-X NPZ, preserving 10475-vertex topology and saved hands.")
    p.add_argument("--native_gender", choices=['male','female','neutral'], default='male')
    p.add_argument("--patch_contacts", type=Path, default=None,
                   help="JSON contacts: id, vertices, target_world, geometry_status. Exact skin-patch centroid targets.")
    p.add_argument("--w_patch_contact", type=float, default=100.)
    p.add_argument("--rich_contacts", type=Path, default=None,
                   help="Opt-in full_contact_v1 per-frame JSON. Native SMPL-X only; replaces --patch_contacts.")
    p.add_argument("--rich_normal_scale", type=float, default=1.)
    p.add_argument("--rich_direction_scale", type=float, default=1.)
    p.add_argument("--rich_position_scale", type=float, default=1.,
                   help="Multiplier on rich patch, knee-centre and knee skin-plane position losses. A may soften contact, B restores 1. Orientation/pose guards and targets stay unchanged.")
    p.add_argument('--preserve_uncertain_feet',action='store_true',help='Rich contacts: weakly preserve stage-input foot normals/headings when contact orientation is unsupported.')
    p.add_argument('--foot_preserve_normal_weight',type=float,default=.05)
    p.add_argument('--foot_preserve_direction_weight',type=float,default=.02)
    p.add_argument('--foot_preserve_tolerance_deg',type=float,default=10.)
    p.add_argument('--knee_guard', action='store_true', help='Native rich contacts: knee-centre targets, skin plane and knee/shin pose guards.')
    p.add_argument('--knee_guard_settings', type=Path, help='JSON overrides for knee guard settings.')

    # The single data loss + its detection band.
    p.add_argument("--w_pen", type=float, default=50.0)
    p.add_argument("--penetration_model", choices=['legacy','scene_body','scene_sdf'], default='legacy',
                   help="scene_body supplements scene planes with body distances; scene_sdf queries a static scene-volume field at human points. Explicit modes; legacy default preserved.")
    p.add_argument('--scene_sdf',type=Path,help='Precomputed scene-volume SDF NPZ. Requires --penetration_model scene_sdf; can inherit from an SDF-optimized input.')
    p.add_argument('--support_contact_allowance',type=float,default=.03,help='Seated/kneeling support contacts: overlap up to this depth (m) near the support target is not penetration. 0 disables.')
    p.add_argument('--scene_in_body',action='store_true',help='Also penalize SCENE points inside the body mesh: thin scanned parts passing through the body are invisible to the scene SDF. Ranks rigid A proposals and adds a B/C loss; seat/knee allowance applies.')
    p.add_argument('--w_scene_in_body',type=float,default=None,help='Weight of the scene-in-body loss (default: --w_pen)')
    p.add_argument('--support_root_shift',type=float,default=0.,help='B/C with --freeze_transl: if a support contact starts farther than --support_far_m from its target, free the root translation within this radius (m) instead of contorting limbs.')
    p.add_argument('--support_far_m',type=float,default=.05)
    p.add_argument('--support_contact_allowance_radius',type=float,default=.15,help='Radius (m) around each seat/knee support target where the allowance applies')
    p.add_argument('--support_region_allowance',type=float,default=0.,help='Seated body-region allowance (m; back / back of thighs / buttocks may sink into the seat, a whole leg may not): '
                   'when a seat/backrest support contact is active, gluteal, posterior-thigh and back vertices (support_regions.py) may sit this deep in the scene SDF and in --scene_in_body '
                   '(max with the seat-target allowance, not added). Rule value 0.03 (abc_config defaults A/B ; was 0.06). 0 = off (default, previous behaviour).')
    p.add_argument('--unified_metric',action='store_true',help='Add the unified pose metric (pose_metric.py, parameters abc_config.json "metric") '
                   'as metrics.json "unified" {before, after}. Reporting only: no effect on the loss or the output pose.')
    p.add_argument('--abc_config',type=Path,default=None,help='abc_config.json for --unified_metric (default hsi/abc_config.json)')
    p.add_argument('--contact_point',choices=['centroid','surface'],default='centroid',help=
                   'surface = rich-contact position loss, knee skin plane, rigid-A reach/drift and support-root-shift use the patch skin anchor(s) (contact_points.py; bilateral gluteal = '
                   'both cheek skin points; palm/sole keep the centroid); centroid = patch-vertex mean (default, previous behaviour).')
    p.add_argument('--w_forbidden',type=float,default=None,help='weight of the forbidden-pair clearance loss (contacts doc "plan_forbidden", '
                   'hsi/plan_locks.py: object points of the forbidden object part closer than 1.5 cm to / inside the forbidden body region; default --w_pen; '
                   'env PLAN_CONTACT_LOCKS=0 = off)')
    p.add_argument('--forbidden_root_shift',type=float,default=.06,help='B/C with --freeze_transl and a violated forbidden pair at the start '
                   '(bike h1: pelvis in the saddle): the root translation is free within this radius (m), like --support_root_shift; 0 = keep it frozen')
    p.add_argument('--support_regions',type=Path,default=None,help='Vertex masks for --support_region_allowance (default align3d/smplx_support_regions.npz, build_smplx_support_regions.py)')
    p.add_argument('--scene_sdf_samples',choices=['surface','volume'],default='surface',help='volume adds body-interior material samples to catch thin objects embedded between skin vertices. Native SMPL-X only.')
    p.add_argument('--stage_a_collision_first',action='store_true',help='Rigid Stage A: bounded scene-SDF proposal search plus collision-only polish; contacts are reach bounds/tie-breakers, not competing losses.')
    p.add_argument('--rigid_translation_only',action='store_true',help='Collision-first A ablation: only world translation, preserving input global orientation exactly. Omit --free_global_orient.')
    p.add_argument('--rigid_max_shift',type=float,default=.35,help='Maximum pelvis displacement in metres for collision-first A')
    p.add_argument('--rigid_max_angle',type=float,default=30.,help='Maximum world rigid rotation in degrees for collision-first A')
    p.add_argument('--rigid_contact_drift',type=float,default=.45,help='Coarse per-contact distance cap in A; B restores exact contact')
    p.add_argument('--rigid_contact_weight',type=float,default=0.,help='Collision-first A: rank by severe depth + w * contact rms and add w * contact rms^2 to the polish (0 = collision only)')
    p.add_argument('--rigid_reach_slack',type=float,default=.05,help='Slack in necessary limb-chain reach upper bounds, metres')
    p.add_argument("--pen_tol", type=float, default=0.005,
                   help="sdf < -pen_tol counts as inside (for reporting).")
    p.add_argument("--pen_margin", type=float, default=0.005,
                   help="Target clearance: push scene points to this far "
                        "OUTSIDE the body surface.")
    p.add_argument("--crop_margin", type=float, default=1.0,
                   help="Gather scene points within the body AABB + this (m). "
                        "A PERFORMANCE crop only — scene_pts is all the geometry "
                        "the optimizer ever sees, so anything outside is invisible "
                        "to both the penetration and the contact terms. The box is "
                        "built from the START pose, which is the very thing being "
                        "corrected: at the old 0.10 m default a body 30 cm off kept "
                        "only 43.7% of its contact region, and a handrail 15 cm "
                        "beyond the box made that contact print 'SKIPPED (0 "
                        "surfaces)' and vanish from an otherwise healthy-looking "
                        "run. Default 1.0 m covers a reach-length contact; lower it "
                        "only if the scene crop is genuinely too slow.")

    # Optimisation.
    p.add_argument("--pen_parts", default="",
                   help="Only count penetration whose nearest body vert belongs "
                        "to these parts, e.g. 'right_hand' or '@hands'. Default "
                        "(empty) = whole body. Use when a soft surface SHOULD be "
                        "penetrated (hips sinking into a cushion is correct) but "
                        "a rigid one must not be (a hand inside a table is not).")
    p.add_argument("--pen_norm", choices=["band", "violating"], default="band",
                   help="Normalisation of the pen term. 'band' (default, previous behaviour): mean over every "
                        "scene point in the detection band, so a few deep points are diluted by thousands of "
                        "near-surface ones. 'violating': sum / number of points still inside the margin.")
    p.add_argument("--w_pen_deep", type=float, default=0.0,
                   help="Extra weight on the mean squared violation of the --pen_deep_k deepest points "
                        "(default 0 = off). Targets a deep local cluster (e.g. a knee in a board).")
    p.add_argument("--pen_deep_k", type=int, default=32)
    p.add_argument("--w_harm", type=float, default=50.0,
                   help="Weight of the do-no-harm term (--no_new_pen). Averaged "
                        "over VIOLATING points only: averaging over every point "
                        "in the band makes it ~20x weaker than contact, and it "
                        "gets traded away.")
    p.add_argument("--no_new_pen", action="store_true",
                   help="Forbid CREATING penetration that did not exist. Points "
                        "outside --pen_parts get target min(sdf0, pen_margin): "
                        "already-inside points may stay as deep as they began but "
                        "no deeper, and points that started outside must stay out. "
                        "Without this, --pen_parts is an ALLOWLIST and every "
                        "unlisted part is free to be driven into the scene.")
    p.add_argument("--contact_parts", default="",
                   help="Body parts that must REST on a support surface, e.g. "
                        "'left_hip,right_hip' to sit, '@feet' to stand. Names are "
                        "SMPL joints; verts are assigned by argmax LBS weight. "
                        "Groups: @butt (hips+pelvis), @feet (feet+ankles). This is "
                        "the term that opposes penetration — without it, zero "
                        "penetration is achieved by floating.")
    p.add_argument("--w_contact", type=float, default=10.0)
    p.add_argument("--contact_region", default=None, type=Path,
                   help="Back-projected contact points (N,3 .npy/.npz). When given, "
                        "the contact term's support surface is NOT the nearest "
                        "orientation-matching scene face, but the scene faces within "
                        "--contact_region_radius of THESE points (assigned per part by "
                        "nearest palm/sole centroid). i.e. 'surface' means the surface "
                        "of the predicted contact region. The up/back facing filter is "
                        "dropped in region mode, so a vertical region (e.g. a shelf "
                        "upright) is honoured too.")
    p.add_argument("--contact_region_part", nargs="+", default=None,
                   metavar="TOKEN=PATH",
                   help="PER-PART contact regions: one region file per contacting "
                        "part, e.g. '@feet=feet.npy' '@right_hand=rail.npy'. TOKEN "
                        "must match a token in --contact_parts exactly. Each part is "
                        "then pulled ONLY to its own region, with no cross-part "
                        "assignment — unlike --contact_region, which shares one file "
                        "and hands each point to the nearest palm/sole centroid. That "
                        "guess breaks when two candidate surfaces sit close together "
                        "(a treadmill's handrails are 77cm apart) or when the start "
                        "pose is off by more than their separation. Pair with "
                        "segment_contact_region.py --multicolor, back-projected once "
                        "per hue, so each file already holds exactly one part's "
                        "contact. Overrides --contact_region.")
    p.add_argument("--contact_region_radius", type=float, default=0.10,
                   help="Radius (m) around contact-region points that counts as the "
                        "region surface (default 0.10).")
    p.add_argument("--region_part_max_dist", type=float, default=None,
                   help="OFF by default: every contact-region point is assigned "
                        "to its nearest declared part. Set (m) only when the "
                        "region file mixes contacts of parts you did NOT declare "
                        "(e.g. hand contacts present while optimising '@feet') — "
                        "then points farther than this from any declared part are "
                        "dropped. Beware: the distance is measured at the START "
                        "pose, so a bad initial fit truncates a legitimate region.")
    p.add_argument("--contact_region_min_faces", type=int, default=0,
                   help="Region mode: 0  = NO normal filter — "
                        "the support surface is every region face whatever it faces "
                        "(logged as region(any-face)). N>0 = legacy facing filter: use "
                        "only faces FACING the contact dir (up-facing for feet) when at "
                        "least N such faces exist, else fall back to any-face.")
    p.add_argument("--joint_link", action="append", default=[], metavar="SPEC",
                   help="Body-to-body constraint: pull one joint onto another, "
                        "optionally at a fixed offset. Format 'mover:ref' or "
                        "'mover:ref:dx,dy,dz' (metres, world frame). Repeatable. "
                        "e.g. --joint_link 'right_ankle:left_ankle' crosses the "
                        "right leg onto the left. FREE the mover's limb so it can "
                        "reach, e.g. --free_joints '@right_leg'. Joint positions "
                        "come from the SMPL J_regressor (24-joint skeleton).")
    p.add_argument("--w_link", type=float, default=20.0,
                   help="Weight of the --joint_link term.")
    p.add_argument("--joint_target", action="append", default=[], metavar="SPEC",
                   help="Pull a body part's CONTACT SURFACE onto a fixed WORLD point. "
                        "Format 'part:x,y,z' (metres, world). Repeatable. The part's "
                        "inner-surface (palm/sole) verts — same as --inner_contact — "
                        "are pulled so their centroid reaches the point. Use with "
                        "back-projected 3D contact centroids, e.g. "
                        "--joint_target 'right_hand:9.18,5.68,2.37'. FREE the reaching "
                        "limb (--free_joints) so it can get there.")
    p.add_argument("--native_joint_target", action="append", default=[], metavar="JOINT:x,y,z",
                   help="Native SMPL-X only: pull a SMPL-X body JOINT centre (e.g. right_ankle) onto a world point, "
                        "weight --w_target. Repeatable. A manual diagnostic, e.g. steering a limb out of a structure "
                        "it entered from the far side.")
    p.add_argument("--w_target", type=float, default=30.0,
                   help="Weight of the --joint_target term.")
    p.add_argument("--self_collision", action="append", default=[], metavar="A:B",
                   help="Forbid two body parts from interpenetrating, e.g. "
                        "'left_foot:right_foot' (crossed legs) or "
                        "'@left_leg:@right_leg'. Body-to-body version of the pen "
                        "term: verts of A inside B (and B inside A) get pushed "
                        "apart. Repeatable. Names/groups as --pen_parts.")
    p.add_argument("--w_self", type=float, default=50.0,
                   help="Weight of the --self_collision term.")
    p.add_argument('--self_collision_policy',choices=['legacy','cross_body_v1'],default='legacy')
    p.add_argument('--self_tolerance',type=float,default=.02,help='Allowed cross-body overlap in metres; no loss below this depth')
    p.add_argument('--self_depth_scale',type=float,default=.03,help='Cross-body loss normalization in metres')
    p.add_argument('--self_peak_scale',type=float,default=.25,help='Keep severe local overlap from being diluted by averaging')
    p.add_argument("--self_margin", type=float, default=0.005,
                   help="Target clearance (m) between self-colliding parts.")
    p.add_argument('--same_leg_self_weight_scale',type=float,default=.25)
    p.add_argument('--same_leg_self_deep_scale',type=float,default=1.)
    p.add_argument('--same_leg_self_deep_threshold',type=float,default=.01)
    p.add_argument('--same_leg_self_margin',type=float,default=0.)
    p.add_argument('--same_leg_self_peak_scale',type=float,default=5.)
    # a limb bone that crosses a thin scan surface (pose_metric.limb_crossings) gets a hinge on the crossed triangle's plane, oriented
    # toward the proximal joint; the crossing bone's distal part and the distal joints of that chain are pulled back to the proximal side (+
    # margin)
    p.add_argument('--limb_crossing',action='store_true',help='Penalise limb bones crossing thin scan surfaces (plane hinge, refreshed)')
    p.add_argument('--w_crossing',type=float,default=20.)   # bathtub h0 kf111 (hinge on the crossing bone only, margin 1.5 cm): 20 passes the gate, VPoser 7.0 deg; 50 lets the heels slide 4 cm; (old plane on the wrist too: 200 broke the pose, 50 lifted the wrist 37 cm)
    p.add_argument('--crossing_margin',type=float,default=.015,help='Distance (m) the distal bone points must keep on the proximal side of the crossed plane')
    p.add_argument('--crossing_refresh_every',type=int,default=10)
    p.add_argument("--self_refresh_every", type=int, default=5,
                   help="Native SMPL-X self-collision correspondence refresh interval.")
    p.add_argument("--contact_tol", type=float, default=0.02,
                   help="A contact vert within this distance (m) of a support "
                        "surface counts as touching — loss is 0 inside it. Must "
                        "exceed --pen_margin or contact and penetration fight "
                        "with no window where both are satisfied.")
    p.add_argument("--contact_oppose", type=float, default=0.5,
                   help="Require n_body . n_scene < -this for a vert/surface "
                        "pair to count as contact. Works for any orientation "
                        "(seat, floor, backrest), unlike a z-up rule.")
    p.add_argument("--contact_max_dist", type=float, default=0.20,
                   help="A contact vert with no opposing surface within this (m) "
                        "is dropped — it is not a contact candidate. Without this "
                        "an up-facing vert could match the CEILING and haul the "
                        "body upward.")
    p.add_argument("--inner_contact", dest="inner_contact", action="store_true", default=True,
                   help="For hand/foot contacts, restrict the contact verts to the "
                        "anatomical INNER surface (palm / sole) — the down-facing "
                        "half in the SMPL rest T-pose. Orientation-independent, so a "
                        "hand reaching UP still contacts with its PALM, not its back. "
                        "On by default; --full_contact reverts to the whole part.")
    p.add_argument("--full_contact", dest="inner_contact", action="store_false",
                   help="Use the WHOLE foot/hand for contact (old current-normal rule).")
    p.add_argument("--inner_thresh", type=float, default=0.2,
                   help="Rest-pose normal_y below -this counts as inner (palm/sole).")
    p.add_argument("--free_joints", default="",
                   help="Inverse of --freeze_joints: name the ONLY joints that "
                        "may move; ALL others are frozen. e.g. '@left_arm' lets "
                        "the left arm reach a contact while the rest of the body "
                        "stays put. Pair with --freeze_transl (and no "
                        "--free_global_orient) to also pin the root, so ONLY the "
                        "named joints move.")
    p.add_argument("--freeze_joints", default="",
                   help="Comma/space separated SMPLX body joints to hold EXACTLY "
                        "fixed, e.g. 'neck,head'. Groups: "
                        + ", ".join(f"@{g}" for g in JOINT_GROUPS) + ". "
                        "Use for joints you know have no scene contact — their "
                        "gradient is real but negligible (LBS bleed), and Adam "
                        "amplifies it into visible drift.")
    p.add_argument("--push", choices=["body", "scene"], default="body",
                   help="Push DIRECTION for the pen term. 'body' (default): "
                        "body verts retreat along their own inward normal — a "
                        "compression field, folds the body. 'scene': body verts "
                        "move out along the scene's outward normal — coherent, "
                        "lifts the body out. Detection stays body-centered "
                        "either way (SMPL is closed, so its sign is reliable).")
    p.add_argument("--n_iters", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam",
                   help="adam (default, legacy) normalises every parameter's step, so joints with "
                        "tiny gradients (head via pose blendshapes, toes) still rotate ~lr/iter; "
                        "sgd steps proportionally to the gradient (lever arm matters).")
    p.add_argument("--momentum", type=float, default=0.9, help="SGD momentum (--optimizer sgd)")
    p.add_argument("--refresh_every", type=int, default=20,
                   help="Re-detect penetrating points every N iters.")
    p.add_argument("--free_global_orient", action="store_true",
                   help="Also free the root ORIENTATION. With this + the default "
                        "free transl and --reg_weight 0, every pose DOF is "
                        "unconstrained and the run is pure pen-loss — useful to "
                        "see what the penetration term alone converges to.")
    p.add_argument("--w_orient_reg", type=float, default=0.0,
                   help="With --free_global_orient: weight on the squared geodesic "
                        "angle (rad^2) between the root orientation and the input's. "
                        "Default 0 = unregularised (previous behaviour).")
    p.add_argument("--freeze_transl", action="store_true",
                   help="Pin the root translation, optimising body_pose only. "
                        "By DEFAULT transl is free: the pelvis is SMPL's root, "
                        "so with it pinned no joint angle can lift the hips out "
                        "of a surface and the optimiser is forced to rotate the "
                        "spine instead (torso slump).")
    p.add_argument("--pose_budget", action="store_true",
                   help="Per-joint angle budget relative to the stage input: free up to a budget, quadratic beyond, steep past a cap. Contact limbs (from --rich_contacts) get larger budgets.")
    p.add_argument("--pose_budget_deg", default="contact_distal=35:70,contact_proximal=25:60,other=10:30",
                   help="free:cap degrees per class; distal = wrist/ankle/foot of a contact limb")
    p.add_argument("--w_pose_budget", type=float, default=20.0)
    p.add_argument("--pose_budget_reference_npz", type=Path, default=None,
                   help="body_pose the budget is measured from (default: this stage's input). Stage C passes the B input so C cannot add more.")
    p.add_argument("--reg_weight", type=float, default=0.0,
                   help="Optional pose regulariser to |pose - original|. "
                        "Default 0 = pen loss ONLY (the minimal set).")
    p.add_argument("--joint_reg_weight", action="append", default=[], metavar="JOINT=WEIGHT",
                   help="Per-joint pose-preservation multiplier; repeatable, accepts "
                        "@groups. Default 1 for every joint; later entries override. "
                        "Requires --reg_weight > 0. Zero allows drift, NOT freezing. "
                        "Example: --joint_reg_weight '@all=10' "
                        "--joint_reg_weight '@right_arm=1'.")
    p.add_argument("--pose_reg_metric", choices=["axis_angle", "geodesic"],
                   default="axis_angle", help="Pose difference metric. axis_angle "
                   "preserves legacy behavior; geodesic uses shortest rotation angles.")
    p.add_argument('--pose_reg_reference_npz',type=Path,
                   help='Optional single-pose NPZ body_pose for soft joint regularization only. Does not change initialization, root, contacts, or collision baselines.')
    p.add_argument("--vposer", default=None, type=Path,
                   help="VPoser v1/v2 experiment directory. Adds a soft penalty on "
                        "the encoder mean. Direct pose variables remain free; "
                        "this does not constrain them to the decoder manifold.")
    p.add_argument("--w_vposer", type=float, default=0.02,
                   help="Weight of the VPoser latent prior (||z||^2).")

    # ── 2D silhouette guidance from the image model's keyframe ─────────────
    p.add_argument("--mask", default=None, type=Path,
                   help="Human mask png (0/255) of the GENERATED keyframe image "
                        "(make_human_mask.py). Adds a silhouette term: the body is "
                        "rendered from the npz's camera (T_cam2world + "
                        "--mask_intrinsics_json) with a differentiable soft "
                        "rasterizer and its alpha must match this mask. Constrains "
                        "the two things contact alone cannot: lateral/in-plane "
                        "drift of the rigid body and (with --free_scale) body size. "
                        "Scene occlusion is honoured: pixels where the scene mesh is "
                        "closer to the camera than the body are dropped from the "
                        "loss (--no_mask_occlusion disables).")
    p.add_argument("--mask_intrinsics_json", default=None, type=Path,
                   help="Intrinsics json (fl_x, fl_y, cx, cy, w, h) of the camera "
                        "the npz's T_cam2world belongs to (the DSLR). Scaled to the "
                        "mask's resolution automatically; aspect must match.")
    p.add_argument("--mask_image", default=None, type=Path,
                   help="The keyframe image itself — only used as the background of "
                        "the <output>_mask.png before/after overlay.")
    p.add_argument("--w_mask", type=float, default=5.0,
                   help="Weight of the silhouette term. The loss is the squared "
                        "alpha-vs-mask error summed over pixels and divided by the "
                        "mask area, so ~(1-IoU) in scale and independent of image "
                        "size; 5 makes a 30%% silhouette mismatch comparable to a "
                        "25 cm contact gap at --w_contact 20.")
    p.add_argument("--mask_render_w", type=int, default=512,
                   help="Width the silhouette is rendered at (height from aspect).")
    p.add_argument("--mask_blur", type=float, default=2e-3,
                   help="Soft-rasterizer blur radius (NDC units). Wider = gradients "
                        "reach farther from the current silhouette edge.")
    p.add_argument("--no_mask_occlusion", action="store_true",
                   help="Do not exclude scene-occluded pixels from the mask loss.")
    p.add_argument("--free_scale", action="store_true",
                   help="Optimise a UNIFORM body scale (about the SMPL root) as well. "
                        "Monocular depth and body size are one ambiguity: the mask "
                        "fixes the 2D extent, the contact fixes the depth, so both "
                        "become determinable — use with --mask + --contact_*. betas "
                        "stay frozen; the scale is written to the output npz and "
                        "read back from an input npz when chaining.")
    p.add_argument("--scale", type=float, default=None,
                   help="Initial (or fixed, without --free_scale) uniform body scale. "
                        "Default: the input npz's 'scale' if present, else 1.0. Use it "
                        "to carry the scale fitted on one keyframe to the others.")

    p.add_argument("--no_ply", action="store_true")

    # Rendering (delegated to render_keyframes.py in the agent env — pyrender
    # is not installed in the gvhmr env this optimiser runs in, so we shell
    # out to the validated DSLR-camera renderer rather than reimplement it).
    return p.parse_args()


def main():
    args = parse_args()
    if args.rigid_translation_only and (not args.stage_a_collision_first or args.free_global_orient):
        raise SystemExit('--rigid_translation_only requires --stage_a_collision_first and frozen global orientation (omit --free_global_orient)')
    if args.rich_contacts and (not args.native_smplx_model or args.patch_contacts):
        raise SystemExit('--rich_contacts needs native SMPL-X and cannot be combined with --patch_contacts')
    if any(not np.isfinite(x) or x < 0 for x in [args.rich_normal_scale,args.rich_direction_scale,args.rich_position_scale]):
        raise SystemExit('Rich contact scales must be finite and nonnegative')
    if args.penetration_model in ['scene_body','scene_sdf'] and args.push!='scene':
        raise SystemExit('Scene penetration models require --push scene')
    if args.scene_sdf and args.penetration_model!='scene_sdf':
        raise SystemExit('--scene_sdf requires --penetration_model scene_sdf')
    if args.scene_sdf_samples=='volume' and (args.penetration_model!='scene_sdf' or not args.native_smplx_model):
        raise SystemExit('Volume SDF samples require scene_sdf and native SMPL-X')
    if args.support_region_allowance and (args.support_region_allowance<0 or not args.native_smplx_model):
        raise SystemExit('--support_region_allowance needs native SMPL-X and a nonnegative depth')
    if args.refresh_every<1 or args.pen_deep_k<1 or any(not np.isfinite(x) or x<0 for x in [args.w_pen,args.w_pen_deep,args.pen_margin]):
        raise SystemExit('Invalid penetration weights, margin or refresh settings')
    if not np.isfinite(args.reg_weight) or args.reg_weight < 0:
        raise SystemExit("--reg_weight must be finite and nonnegative")
    try:
        joint_weights = resolve_joint_weights(args.joint_reg_weight,
                                              SMPLX_BODY_JOINTS, JOINT_GROUPS)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if args.joint_reg_weight and args.reg_weight == 0:
        raise SystemExit("--joint_reg_weight requires --reg_weight > 0")
    if args.knee_guard and not args.rich_contacts:raise SystemExit('--knee_guard requires --rich_contacts')
    if args.preserve_uncertain_feet and not args.rich_contacts:raise SystemExit('--preserve_uncertain_feet requires --rich_contacts')
    if args.knee_guard_settings and not args.knee_guard:raise SystemExit('--knee_guard_settings requires --knee_guard')
    device = torch.device(args.device)
    f = args.frame

    in_path = args.input_npz.resolve()
    out_path = (args.output_npz
                or in_path.parent / f"{in_path.stem}_frame{f:04d}_pen.npz").resolve()

    data = np.load(in_path, allow_pickle=False)
    L = data["body_pose"].shape[0]
    if not (0 <= f < L):
        raise SystemExit(f"--frame {f} out of range [0, {L - 1}]")
    print(f"[opt-frame] {in_path.name}  frame {f}/{L - 1}")

    # ── Single-frame SMPL params (keep the batch dim = 1) ───────────────────
    body_pose = torch.from_numpy(data["body_pose"][f:f + 1]).float().to(device)
    betas = torch.from_numpy(data["betas"][f:f + 1]).float().to(device)
    global_orient = torch.from_numpy(data["global_orient"][f:f + 1]).float().to(device)
    transl = torch.from_numpy(data["transl"][f:f + 1]).float().to(device)
    T_cam2world = torch.from_numpy(np.asarray(data["T_cam2world"], np.float32)).to(device)
    R_w, t_w = T_cam2world[:3, :3], T_cam2world[:3, 3]
    faces = np.asarray(data["faces"], dtype=np.int32)
    faces_t = torch.from_numpy(faces.astype(np.int64)).to(device)

    fixed_native = {}
    if args.native_smplx_model:
        if args.joint_link or args.joint_target or args.contact_parts:
            raise SystemExit('Native SMPL-X: use --patch_contacts; legacy SMPL joint/contact helpers are not topology-compatible')
        import smplx
        smplx_model = smplx.SMPLX(str(args.native_smplx_model), gender=args.native_gender,
            ext='npz', use_pca=False, flat_hand_mean=True, num_betas=10,
            num_expression_coeffs=10, use_face_contour=False).to(device).eval()
        smplx_model.requires_grad_(False)
        if not np.array_equal(faces, smplx_model.faces):
            raise SystemExit('Native SMPL-X faces must exactly match the selected model')
        for name,size in [('left_hand_pose',45),('right_hand_pose',45),('expression',10),
                          ('jaw_pose',3),('leye_pose',3),('reye_pose',3)]:
            fixed_native[name] = torch.as_tensor(data[name][f:f+1] if name in data.files
                else np.zeros((1,size)),dtype=torch.float32,device=device)
    else:
        from hmr4d.utils.smplx_utils import make_smplx
        smplx_model = make_smplx("supermotion").to(device)
        smplx2smpl = torch.load(
            os.path.join(GVHMR_ROOT, "hmr4d/utils/body_model/smplx2smpl_sparse.pt")
        ).to(device)
        n_smplx = smplx2smpl.shape[1]

    # Uniform body scale about the SMPL root: verts = scale * LBS(pose) + transl.
    # 1.0 reproduces SMPL exactly; an input npz written with --free_scale carries
    # its fitted value, --scale overrides.
    s0 = float(data["scale"]) if "scale" in data.files else 1.0
    if args.scale is not None:
        s0 = float(args.scale)
    scale = torch.tensor([s0], dtype=torch.float32, device=device)
    if s0 != 1.0:
        print(f"[opt-frame] body scale init {s0:.4f}")

    def forward_world(bp, go, tr, sc=None, return_joints=False):
        sc = scale if sc is None else sc
        out = smplx_model(body_pose=bp, betas=betas, global_orient=go, **fixed_native)
        if args.native_smplx_model:
            vs = out.vertices
        else:
            vx = out.vertices.permute(1, 0, 2).reshape(n_smplx, 1 * 3)
            vs = torch.sparse.mm(smplx2smpl, vx).reshape(-1, 1, 3).permute(1, 0, 2)
        vs = vs * sc + tr[:, None, :]
        world = (vs @ R_w.T + t_w)[0]
        if return_joints:
            return world, ((out.joints * sc + tr[:,None,:]) @ R_w.T + t_w)[0]
        return world                          # (V, 3) — single frame

    # ── Scene points (labeled mesh if --scene_dir) + AABB crop ──────────────
    import trimesh
    if args.scene_mesh:
        scene_mesh_path = str(args.scene_mesh)
    elif args.scene_dir is not None:
        from scene_segmentation import labeled_mesh_path
        scene_mesh_path = str(labeled_mesh_path(args.scene_dir.resolve()))
    else:
        scene_mesh_path = str(data['scene_mesh_paths'][f]) if 'scene_mesh_paths' in data else str(data["scene_mesh_path"])
    bundle_path=args.scene_bundle
    if bundle_path is None:
        saved_bundle=str(data['scene_bundle_paths'][f]) if 'scene_bundle_paths' in data else str(data['scene_bundle_path'].item()) if 'scene_bundle_path' in data else ''
        bundle_path=Path(saved_bundle) if saved_bundle else None
    scene_bundle=None
    if bundle_path:
        scene_bundle=json.loads(bundle_path.read_text())
        if scene_bundle.get('version')!='optimization_scene_bundle_v1':raise ValueError('Invalid scene asset bundle')
        if args.scene_mesh or args.scene_dir:
            if Path(scene_mesh_path).resolve()!=Path(scene_bundle['collision_mesh_path']).resolve():
                raise ValueError('Explicit scene override disagrees with the inherited asset bundle; do not silently drop completed surfaces')
        scene_mesh_path=scene_bundle['collision_mesh_path']
    scene_mesh = trimesh.load(scene_mesh_path, process=False)
    if isinstance(scene_mesh, trimesh.Scene):
        scene_mesh = trimesh.util.concatenate(tuple(scene_mesh.geometry.values()))

    with torch.no_grad():
        verts0 = forward_world(body_pose, global_orient, transl).cpu().numpy()
    if args.native_smplx_model and 'verts_world' in data.files:
        discrepancy = float(np.linalg.norm(verts0 - data['verts_world'][f],axis=-1).max())
        if discrepancy > 1e-5:
            raise SystemExit(f'Input reconstruction mismatch: {discrepancy} m')
        print(f'[opt-frame] native SMPL-X reconstruction max error: {discrepancy:.8f} m')
    rich_contacts = None
    knee_guard = None
    rich_history = []
    if args.rich_contacts:
        from rich_contact_loss import RichContactLoss
        import body_contact_surface  # body_contact_surface_v1: free contact anywhere on back/gluteal skin regions
        rich_doc = json.loads(args.rich_contacts.read_text())
        if rich_doc.get('schema_version') != 'full_contact_v1':
            raise SystemExit('Expected full_contact_v1 per-frame contact file')
        for c in rich_doc['contacts']:
            if body_contact_surface.enabled(c):
                c['body_patch'].setdefault('contact_surface',body_contact_surface.definition(c['body_part']))
        if args.contact_point=='surface':  # skin anchors once per record (stored; record_point / the loss / the metric read them)
            import contact_points
            for c in rich_doc['contacts']:
                if body_contact_surface.enabled(c):
                    c['contact_point']='body_surface';continue
                c['body_patch']['surface_points']=contact_points.record_anchors(c);c['contact_point']='surface'
            print('[opt-frame] contact point = skin surface:',{c['body_part']:'anatomical_triangle_region' if body_contact_surface.enabled(c) else ([a['part'] for a in c['body_patch']['surface_points']] or 'centroid') for c in rich_doc['contacts']})
        rich_contacts = RichContactLoss(rich_doc['contacts'],faces,len(verts0),device,args.contact_point)
        with torch.no_grad():
            rv0,rj0=forward_world(body_pose,global_orient,transl,return_joints=True)
            if args.preserve_uncertain_feet:
                rich_contacts.preserve_uncertain_feet(rv0,rj0,args.foot_preserve_normal_weight,args.foot_preserve_direction_weight,args.foot_preserve_tolerance_deg)
            if args.knee_guard:
                from knee_pose_guard import KneePoseGuard
                settings=json.loads(args.knee_guard_settings.read_text()) if args.knee_guard_settings else None
                knee_guard=KneePoseGuard(rich_contacts.entries,rv0,rj0,body_pose,settings)
                rich_contacts.joint_position_features={e['contact']['record']['body_part'] for e in knee_guard.entries}
                knee_before=knee_guard.metrics(rv0,rj0,body_pose)
            rich_before=rich_contacts.metrics(rv0,rj0)
    native_joint_targets = []
    for spec in args.native_joint_target:
        if not args.native_smplx_model:
            raise SystemExit('--native_joint_target needs --native_smplx_model')
        name, _, xyz = spec.partition(':'); name = name.strip()
        if name not in ['pelvis'] + SMPLX_BODY_JOINTS:
            raise SystemExit(f'--native_joint_target: unknown joint {name}')
        target = torch.tensor([float(x) for x in xyz.split(',')], device=device, dtype=torch.float32)
        native_joint_targets.append((name, (['pelvis'] + SMPLX_BODY_JOINTS).index(name), target))
    patch_contacts = []
    if args.patch_contacts:
        for c in json.loads(args.patch_contacts.read_text())['contacts']:
            ids=np.asarray(c['vertices'],np.int64); target=np.asarray(c['target_world'],np.float32)
            if ids.ndim!=1 or not len(ids) or min(ids)<0 or max(ids)>=len(verts0) or target.shape!=(3,) or not np.isfinite(target).all():
                raise SystemExit('Invalid exact patch contact: '+str(c.get('id')))
            patch_contacts.append((torch.as_tensor(ids,device=device),
                                   torch.as_tensor(target,device=device),c))
    lo, hi = verts0.min(0) - args.crop_margin, verts0.max(0) + args.crop_margin

    # Crop the mesh to the body region BEFORE computing vertex_normals: normals
    # on the full scan (millions of verts) cost ~10s, but only points near the
    # body are ever used. Pad the mesh crop generously (crop_margin + 0.5 m) so
    # every point inside [lo, hi] keeps a COMPLETE face neighbourhood — its
    # normal is then bit-identical to the full-mesh normal. Only verts within
    # 0.5 m of the submesh boundary (never used) differ.
    vlo, vhi = lo - 0.5, hi + 0.5
    verts_all = np.asarray(scene_mesh.vertices, dtype=np.float32)
    vmask = np.all((verts_all >= vlo) & (verts_all <= vhi), axis=1)
    fmask = vmask[scene_mesh.faces].any(axis=1)
    sub = scene_mesh.submesh([np.where(fmask)[0]], append=True)
    scene_pts_all = np.asarray(sub.vertices, dtype=np.float32)
    scene_nrm_all = np.asarray(sub.vertex_normals, dtype=np.float32)
    crossing_scene = None
    if args.limb_crossing:
        import pose_metric as _pm
        crossing_scene = _pm.Scene(sub.vertices, sub.faces)

    crop = np.all((scene_pts_all >= lo) & (scene_pts_all <= hi), axis=1)
    scene_pts = torch.from_numpy(scene_pts_all[crop]).float().to(device)
    # Scene normals give the push DIRECTION under --push scene. Only the LOCAL
    # orientation is used (which way free space is), never a global inside/
    # outside winding sign — so this stays safe on non-watertight scans.
    scene_nrm = torch.from_numpy(scene_nrm_all[crop]).float().to(device)
    print(f"[opt-frame] scene={scene_mesh_path}\n"
          f"[opt-frame] {len(scene_pts)} scene points in the body AABB")
    if args.contact_point=='surface' and rich_contacts is not None:
        # a bilateral (gluteal) contact without a contact surface normal (sofa seat: 'unknown') takes the mean scan normal within 3 cm of
        # its target, oriented toward the input body's vertex mean (the body side), as the plane normal of its lower-cheek rule
        # (contact_points.residual). The scene SDF gradient is unusable there (thin-shell scan: |SDF| on both sides of the cushion).
        with torch.no_grad():
            for e in rich_contacts.entries:
                if len(e['anchors'])>1 and e['plane_normal'] is None:
                    near=(scene_pts-e['target']).norm(dim=1)<.03
                    if int(near.sum())>=3:
                        n=scene_nrm[near].sum(0);side=torch.as_tensor(verts0,device=device).mean(0)-e['target']  # body mean, not the patch (it may sink below the seat)
                        if float(n.norm())>1e-6:
                            n=n/n.norm();n=n if float((n*side).sum())>=0 else -n
                            e['plane_normal']=n;e['plane_normal_source']=f'mean scan normal within 3 cm of the target ({int(near.sum())} points), oriented to the body side'
                            print('[opt-frame] plane normal of',e['record']['id'],e['plane_normal_source'],[round(float(x),3) for x in n])
    scene_sdf=None;scene_sdf_before=None;scene_sdf_history=[];volume_samples=None
    # Seated body-region allowance: per body vertex allowed depth, None = off / not seated.
    region_allow_v=None;region_info=None
    if args.support_region_allowance>0:
        import support_regions
        regions=support_regions.load(args.support_regions,len(verts0))
        seat_ids=support_regions.seat_contacts(rich_doc['contacts'] if rich_contacts else [])
        region_info=dict(allowance_m=args.support_region_allowance,regions=str(Path(args.support_regions or support_regions.REGIONS).resolve()),
            seat_contacts=seat_ids,active=bool(seat_ids),rule='seated back / back of thighs / buttocks may sink; a whole limb may not')
        if seat_ids:
            region_allow_v=torch.as_tensor(regions['support'],device=device).float()*args.support_region_allowance
            print(f'[opt-frame] seated body-region allowance {args.support_region_allowance*100:.0f} cm on {int(regions["support"].sum())} gluteal/posterior-thigh/back vertices (seat contacts {seat_ids})')
        else:print('[opt-frame] support-region allowance: no seat/backrest support contact -> not seated, off')
    # forbidden body part <-> object part pairs active at this keyframe (contacts doc 'plan_forbidden', written by
    # plan_locks.annotate_contacts_doc): strict, no seated/target allowance, 1.5 cm clearance. Object points = the doc's localized scan
    # points, else the whole scene crop (unlocalized). The seated region allowance above already needs a FIXED seat contact
    # (support_regions.seat_contacts on annotated contacts).
    forbidden=[];forbidden_info=[]
    try:import plan_locks as _pl
    except ImportError:sys.path.insert(0,hsi_paths.HSI);import plan_locks as _pl  # run from a source snapshot
    if rich_contacts is not None and rich_doc.get('plan_forbidden') and _pl.forbidden_enabled():
        for _pf in rich_doc['plan_forbidden']:  # (no 'f': that is the frame index of this script)
            _P=torch.as_tensor(np.asarray(_pf['object_points_world'],np.float32),device=device) if _pf.get('object_points_world') else scene_pts
            _vm=torch.as_tensor(_pl.body_mask(_pf['body_parts'],len(verts0)),device=device)
            forbidden.append((_P,_vm,float(_pf.get('clearance_m',_pl.CLEARANCE_M)),_pl.NEAR_M));forbidden_info.append(dict(id=_pf['id'],body_parts=_pf['body_parts'],object_points=int(len(_P)),localized=bool(_pf.get('object_points_world'))))
        print('[opt-frame] forbidden contact pairs (plan locks):',forbidden_info)
        w_forb=args.w_forbidden if args.w_forbidden is not None else _pl.forbidden_weight_mult()*args.w_pen  # 10x the collision weight
    def forbidden_violation(verts_w,with_grad=True):
        """per pair: clearance violations (m, >=0) of object points whose nearest body vertex is in the forbidden region; min clearance (m)."""
        out=[]
        for _P,_vm,clr,near in forbidden:
            with torch.no_grad():
                nr=_vertex_normals(verts_w.detach().unsqueeze(0),faces_t)[0];_,nn=_sdf_to_body(_P,verts_w.detach(),nr)
                ok=_vm[nn]&((_P-verts_w.detach()[nn]).norm(dim=-1)<near)
            sgn=((_P-verts_w[nn])*nr[nn]).sum(-1)
            out.append((torch.relu(clr-sgn)[ok],float(sgn[ok].min()) if ok.any() else None))
        return out
    def sdf_query(points,owners):
        if region_allow_v is None:return scene_sdf.query(points)
        return scene_sdf.query(points,raw=True)+torch.maximum(scene_sdf.allowance_at(points),region_allow_v[owners])
    if args.penetration_model=='scene_sdf':
        from scene_sdf import SceneSDF
        field_path=args.scene_sdf
        if field_path is None and 'scene_sdf_path' in data:field_path=Path(str(data['scene_sdf_path'].item()))
        if field_path is None:raise ValueError('Build a scene SDF and pass --scene_sdf; no fallback to body distances')
        scene_sdf=SceneSDF(field_path,device,scene_mesh_path)
        if args.support_contact_allowance>0 and rich_contacts is not None:
            import re as _re
            seat=[c for c in rich_doc['contacts'] if c.get('contact_type')=='support' and _re.search(r'glute|pelvis|buttock|ischial|sacr|knee',str(c.get('body_part',c.get('feature',''))))]
            if seat:
                scene_sdf.set_support_allowance([c.get('target_position_world',c.get('target_world')) for c in seat],args.support_contact_allowance_radius,args.support_contact_allowance,[c['id'] for c in seat])
                print(f'[opt-frame] support-contact allowance {args.support_contact_allowance*100:.0f} cm within {args.support_contact_allowance_radius*100:.0f} cm of',[c['id'] for c in seat])
        with torch.no_grad():
            v0=torch.as_tensor(verts0,device=device)
            scene_sdf_surface_before=scene_sdf.metrics(v0,args.pen_tol)
            if args.scene_sdf_samples=='volume':
                from scene_sdf import BodyVolumeSamples
                volume_samples=BodyVolumeSamples(smplx_model.lbs_weights,faces_t)
                _,j0=forward_world(body_pose,global_orient,transl,return_joints=True)
                q0,valid0,owners0=volume_samples.points(v0,j0,refresh=True)
            else:q0=v0;valid0=torch.ones(len(v0),dtype=torch.bool,device=device);owners0=torch.arange(len(v0),device=device)
            sdf_initial_values=sdf_query(q0,owners0).detach()
            scene_sdf_before=scene_sdf.metrics(q0[valid0],args.pen_tol)
        print('[opt-frame] TRUE SCENE VOLUME SDF:',scene_sdf.info['path'],scene_sdf_before)

    # Scene points inside the body: see scene_in_body.py.
    scene_in_body_on=bool(args.scene_in_body)
    if scene_in_body_on:
        from scene_in_body import BodyDepthGrid,allowance_per_point,scene_in_body_violation
        sib_allowed=allowance_per_point(scene_pts,getattr(scene_sdf,'allowance',None) if scene_sdf is not None else None)
        w_sib=args.w_scene_in_body if args.w_scene_in_body is not None else args.w_pen

    def report(verts_w, mask=None):
        """(n_inside, max_cm, mean_cm) — restricted to `mask` verts if given."""
        normals = _vertex_normals(verts_w.unsqueeze(0), faces_t)[0]
        sdf, nn_idx = _sdf_to_body(scene_pts, verts_w, normals)
        inside = sdf < -args.pen_tol
        if mask is not None:
            inside = inside & mask[nn_idx]
        if inside.any():
            depth = (-sdf[inside]) * 100.0
            return int(inside.sum()), float(depth.max()), float(depth.mean())
        return 0, 0.0, 0.0

    @torch.no_grad()
    def region_metrics(v_before, v_after):
        """(--support_region_allowance): 'before_region'/'after_region' = the before/after scan-in-body numbers with the
        seated region allowance (excess beyond it; 0 allowance when not seated), and 'support_region' with raw/region scene-SDF depth
        (raw field, no seat-target allowance) and the per-limb non-support penetration (support_regions.report)."""
        import support_regions
        allow = (region_allow_v if region_allow_v is not None else torch.zeros(len(v_after), device=device)).cpu().numpy()
        out = {'support_region': dict(region_info)}
        for key, v in (('before', v_before), ('after', v_after)):
            nr = _vertex_normals(v.unsqueeze(0), faces_t)[0]; sdf, nn = _sdf_to_body(scene_pts, v, nr)
            sd = (-scene_sdf.query(v, raw=True)).cpu().numpy() if scene_sdf is not None else None
            r = support_regions.report(regions, allow, sd, (-sdf).cpu().numpy(), nn.cpu().numpy(), (sdf < -args.pen_tol).cpu().numpy(), args.pen_tol)
            out[key + '_region'] = dict(points=r['scan_region_points'], max_cm=r['scan_region_max_cm'], mean_cm=r['scan_region_mean_cm'])
            out['support_region'][key] = r
        return out

    @torch.no_grad()
    def unified_metrics(v_before, v_after):
        """(--unified_metric): pose_metric.evaluate on the input and the output pose (scene = the cropped collision scene, raw SDF,
        the rich contacts of this run; floor not known here -> no feet-below-floor check; VPoser deviation reported by C / keyframe_repair)."""
        import pose_metric
        m = pose_metric.metric_config(args.abc_config); regions = pose_metric.load_regions(len(v_after))
        m = dict(m, contact_point=args.contact_point) if args.contact_point == 'surface' else m  # report the point the loss used
        scn = pose_metric.Scene(sub.vertices, sub.faces, sub.vertex_normals)
        labels = None
        if args.native_smplx_model:
            names = ['pelvis'] + SMPLX_BODY_JOINTS + ['jaw', 'left_eye', 'right_eye'] + ['left_hand'] * 15 + ['right_hand'] * 15
            labels = np.array([names[j] for j in smplx_model.lbs_weights.argmax(1).cpu().numpy()])
        cs = rich_doc['contacts'] if rich_contacts else []
        out = dict(config=str(pose_metric.config_path(args.abc_config)))
        for key, v in (('before', v_before), ('after', v_after)):
            sd = scene_sdf.query(v, raw=True).cpu().numpy() if scene_sdf is not None else None
            out[key] = pose_metric.evaluate(v.cpu().numpy(), faces_t.cpu().numpy(), scn, sd, cs, m, regions, labels)
        return out

    with torch.no_grad():
        verts0_t = forward_world(body_pose, global_orient, transl)
    with torch.no_grad():
        _nrm0 = _vertex_normals(verts0_t.unsqueeze(0), faces_t)[0]
        sdf0_all, nn0 = _sdf_to_body(scene_pts, verts0_t, _nrm0)   # (S) baseline
        # Match the selected residual for do-no-harm baselines too: a newly
        # enabled scene/body constraint must not mislabel an existing violation
        # as newly created penetration in a protected part.
        plane0_all=((verts0_t[nn0]-scene_pts)*scene_nrm).sum(-1)
        body0_exact=signed_body_distance(scene_pts,verts0_t[nn0],_nrm0[nn0])
        harm0_all=(combined_clearance(plane0_all,body0_exact,args.penetration_model)
                   if args.penetration_model=='scene_body' else sdf0_all)
        coverage_before=coverage_report(sdf0_all,plane0_all,args.pen_margin,args.pen_tol)
    n0, mx0, mn0 = report(verts0_t)
    print(f"[opt-frame] BEFORE: {n0} scene pts inside, "
          f"max pen {mx0:.2f} cm, mean {mn0:.2f} cm  [whole body]")

    # ── Variables + Adam ────────────────────────────────────────────────────
    vposer_model = None
    if args.vposer is not None:
        from vposer_pose_prior import load_pose_prior, pose_prior_energy
        if args.w_vposer < 0:
            raise ValueError('--w_vposer must be nonnegative')
        vposer_model, vposer_info = load_pose_prior(args.vposer, device)
        print(f"[opt-frame] VPoser prior {vposer_info} (w_vposer={args.w_vposer})")

    body_pose_var = body_pose.clone().requires_grad_(True)
    orig_pose = body_pose.clone()
    pose_reg_reference = orig_pose.clone()
    if args.pose_reg_reference_npz is not None:
        if args.reg_weight <= 0:raise ValueError('--pose_reg_reference_npz requires positive --reg_weight')
        with np.load(args.pose_reg_reference_npz,allow_pickle=False) as reference_data:
            reference_pose=np.asarray(reference_data['body_pose'])
        if reference_pose.size != body_pose.numel() or not np.isfinite(reference_pose).all():
            raise ValueError('Pose regularization reference must contain one finite, matching body_pose')
        pose_reg_reference=torch.as_tensor(reference_pose.reshape(body_pose.shape),dtype=body_pose.dtype,device=device).detach()
    pose_reg_weights = torch.tensor(joint_weights, dtype=body_pose.dtype, device=device)
    budget = None
    if args.pose_budget:
        cls = dict(x.split('=') for x in args.pose_budget_deg.split(','))
        cls = {k: tuple(float(v) for v in val.split(':')) for k, val in cls.items()}
        limbs = set()
        for c in (json.loads(args.rich_contacts.read_text()).get('contacts', []) if args.rich_contacts else []):
            bp = c.get('body_part', c.get('feature', '')); side = 'left' if bp.startswith('left') else 'right' if bp.startswith('right') else None
            if side is None: continue
            limbs.add(f'{side}_arm' if any(k in bp for k in ['palm', 'hand', 'finger', 'index', 'thumb', 'wrist', 'forearm']) else f'{side}_leg')
        free, cap, names = [], [], []
        for j in SMPLX_BODY_JOINTS:
            limb = next((l for l in limbs if j in JOINT_GROUPS[l]), None)
            k = 'other' if limb is None else 'contact_distal' if any(t in j for t in ['wrist', 'ankle', 'foot']) else 'contact_proximal'
            free.append(cls[k][0]); cap.append(cls[k][1]); names.append(k)
        budget = (torch.tensor(np.radians(free), dtype=body_pose.dtype, device=device), torch.tensor(np.radians(cap), dtype=body_pose.dtype, device=device))
        print(f"[opt-frame] pose budget vs stage input: contact limbs {sorted(limbs)}; classes {cls}; w={args.w_pose_budget}")
        budget_ref = orig_pose.clone()
        if args.pose_budget_reference_npz is not None:
            with np.load(args.pose_budget_reference_npz, allow_pickle=True) as z:
                budget_ref = torch.as_tensor(np.asarray(z['body_pose'], np.float32).reshape(body_pose.shape), dtype=body_pose.dtype, device=device)
        best_state = None
    if args.reg_weight > 0:
        print(f"[opt-frame] pose preservation: metric={args.pose_reg_metric}, "
              f"strength={args.reg_weight}, reference={args.pose_reg_reference_npz or 'input frame'}; " +
              ", ".join(f"{n}={w:g}" for n, w in zip(SMPLX_BODY_JOINTS, joint_weights)))
    params = [body_pose_var]

    # ── Hard-freeze selected joints ─────────────────────────────────────────
    if args.free_joints and args.freeze_joints:
        raise SystemExit("pass --free_joints OR --freeze_joints, not both.")
    frozen = []
    if args.free_joints:
        free_set = []
        for tok in args.free_joints.replace(",", " ").split():
            free_set.extend(JOINT_GROUPS[tok[1:]] if tok.startswith("@") else [tok])
        bad = [j for j in free_set if j not in SMPLX_BODY_JOINTS]
        if bad:
            raise SystemExit(f"unknown joint(s) {bad}; valid: {SMPLX_BODY_JOINTS} "
                             f"or groups {['@' + g for g in JOINT_GROUPS]}")
        frozen = [j for j in SMPLX_BODY_JOINTS if j not in set(free_set)]
    for tok in args.freeze_joints.replace(",", " ").split():
        frozen.extend(JOINT_GROUPS[tok[1:]] if tok.startswith("@") else [tok])
    bad = [j for j in frozen if j not in SMPLX_BODY_JOINTS]
    if bad:
        raise SystemExit(f"unknown joint(s) {bad}; valid: {SMPLX_BODY_JOINTS} "
                         f"or groups {['@' + g for g in JOINT_GROUPS]}")
    if frozen:
        pose_mask = torch.ones(len(SMPLX_BODY_JOINTS), 3, device=device)
        for j in set(frozen):
            pose_mask[SMPLX_BODY_JOINTS.index(j)] = 0.0
        pose_mask = pose_mask.reshape(1, -1)
        # Zeroing the grad every step keeps Adam's m/v at exactly 0 for these
        # rows, so their step is exactly 0 — not merely discouraged.
        body_pose_var.register_hook(lambda g: g * pose_mask)
        print(f"[opt-frame] frozen joints ({len(set(frozen))}): "
              f"{', '.join(sorted(set(frozen)))}")
    root_shift_reason=None
    if args.freeze_transl and args.support_root_shift>0 and rich_contacts is not None:
        import contact_points  # the record's contact point (centroid unless --contact_point surface)
        far=[(c['id'],float(np.linalg.norm(np.asarray(contact_points.record_point(np.asarray(verts0),c))-np.asarray(c['target_position_world']))))
             for c in rich_doc['contacts'] if c.get('contact_type')=='support']
        far=[(i,d) for i,d in far if d>args.support_far_m]
        if far:root_shift_reason=dict(contacts=far,max_shift_m=args.support_root_shift)
    root_shift_max=args.support_root_shift
    if args.freeze_transl and forbidden and args.forbidden_root_shift>0:
        # plan contact locks: a forbidden pair violated at the start cannot be cleared by the limbs alone (pelvis in a saddle)
        _v0=[(i['id'],m) for i,(_,m) in zip(forbidden_info,forbidden_violation(verts0_t)) if m is not None and m<_pl.CLEARANCE_M]
        if _v0:
            root_shift_max=max(root_shift_max,args.forbidden_root_shift)
            root_shift_reason=dict(root_shift_reason or {},forbidden=[(i,round(m*100,2)) for i,m in _v0],max_shift_m=root_shift_max)
    if args.freeze_transl and root_shift_reason is None:
        transl_var = transl
    elif root_shift_reason is not None:
        # A support contact is far from its target: move the whole body (bounded) rather than
        # bending the limbs to reach it.
        transl_var = transl.clone().requires_grad_(True)
        params.append(transl_var)
        print('[opt-frame] support far from target / forbidden pair violated -> root translation free within',root_shift_max,'m:',root_shift_reason,flush=True)
    else:
        # transl free by default — the pelvis is the SMPL root, so pinning it
        # leaves the hips with no DOF and the spine takes all the correction.
        transl_var = transl.clone().requires_grad_(True)
        params.append(transl_var)
    if args.free_global_orient:
        global_orient_var = global_orient.clone().requires_grad_(True)
        orient_reg_w = torch.ones(1, dtype=global_orient.dtype, device=device)
        params.append(global_orient_var)
    else:
        global_orient_var = global_orient
    if args.free_scale:
        if args.mask is None:
            print("[opt-frame] WARNING: --free_scale without --mask — nothing pins "
                  "the 2D extent, so scale and depth are a free trade-off.")
        scale_var = scale.clone().requires_grad_(True)
        params.append(scale_var)
    else:
        scale_var = scale
    n_free_joints = len(SMPLX_BODY_JOINTS) - len(set(frozen))
    if args.stage_a_collision_first:
        if (scene_sdf is None or not args.native_smplx_model or n_free_joints != 0 or
            args.freeze_transl or (not args.free_global_orient and not args.rigid_translation_only) or args.free_scale or args.pen_parts or
            args.patch_contacts or native_joint_targets or args.mask):
            raise ValueError('Collision-first A requires scene SDF, native SMPL-X, all local joints frozen, free root, fixed scale and whole-body collision; no mask/legacy/native joint targets')
        if any(not np.isfinite(v) or v <= 0 for v in [args.rigid_max_shift,args.rigid_max_angle,args.rigid_contact_drift]) or args.rigid_reach_slack < 0:
            raise ValueError('Invalid rigid search bounds')
    free = ([] if n_free_joints == 0 else
            [f"body_pose[{n_free_joints}/{len(SMPLX_BODY_JOINTS)} joints]"]) + \
           ([] if args.freeze_transl else ["transl"]) + \
           (["global_orient"] if args.free_global_orient else []) + \
           (["scale"] if args.free_scale else [])
    if n_free_joints == 0:
        free = ["RIGID: " + " + ".join(free)] if free else ["NOTHING (all frozen)"]
    print(f"[opt-frame] optimising: {' + '.join(free)}   "
          f"(reg_weight={args.reg_weight}; betas/shape always frozen)")
    print('[opt-frame] collision direction: '+('static scene-volume SDF gradient at human points' if scene_sdf is not None else
          'combined scene-plane and nearest-body distance gradients' if args.penetration_model=='scene_body' else
          'local scene-normal plane gradient' if args.push=='scene' else 'body inward-normal compression field'))
    # ── Restrict which penetrations count ───────────────────────────────────
    pen_vmask = None
    if args.pen_parts:
        if args.native_smplx_model:
            _v2j0 = smplx_model.lbs_weights.detach().argmax(dim=1)
            # Native fingers -> their wrist; jaw/eyes -> head. Other first 22
            # joints agree with SMPL. Never interpret jaw/eye IDs as SMPL hands.
            _v2j0 = torch.where(_v2j0 >= 40,20+torch.ones_like(_v2j0),_v2j0)
            _v2j0 = torch.where((_v2j0>=25)&(_v2j0<40),20*torch.ones_like(_v2j0),_v2j0)
            _v2j0 = torch.where((_v2j0>=22)&(_v2j0<25),15*torch.ones_like(_v2j0),_v2j0)
        else:
            from hmr4d.utils.smplx_utils import make_smplx as _mk0
            _r0 = _mk0("smpl")
            _i0 = getattr(_r0, "bm", None) or getattr(_r0, "model", None)
            _v2j0 = _i0.lbs_weights.detach().to(device).argmax(dim=1)
        _names = resolve_parts(args.pen_parts)
        _jids = torch.tensor([SMPL_JOINTS_24.index(n) for n in _names], device=device)
        pen_vmask = torch.isin(_v2j0, _jids)
        print(f"[opt-frame] pen restricted to {', '.join(_names)}: "
              f"{int(pen_vmask.sum())}/{len(pen_vmask)} body verts count")
        _nr, _mxr, _mnr = report(verts0_t, pen_vmask)
        print(f"[opt-frame] BEFORE: {_nr} scene pts inside, max pen {_mxr:.2f} cm, "
              f"mean {_mnr:.2f} cm  [{args.pen_parts} ONLY — this is what is optimised]")

    # ── Joint-to-joint links (relative-position targets) ────────────────────
    joint_links = []
    if args.joint_link:
        from hmr4d.utils.smplx_utils import make_smplx as _mkL
        _rL = _mkL("smpl"); _iL = getattr(_rL, "bm", None) or getattr(_rL, "model", None)
        J_reg_link = _iL.J_regressor.detach().to(device)
        for spec in args.joint_link:
            parts = spec.split(":")
            if len(parts) not in (2, 3):
                raise SystemExit(f"bad --joint_link '{spec}'; want 'mover:ref' "
                                 f"or 'mover:ref:dx,dy,dz'")
            mv, rf = parts[0].strip(), parts[1].strip()
            for nm in (mv, rf):
                if nm not in SMPL_JOINTS_24:
                    raise SystemExit(f"unknown joint '{nm}' in --joint_link; "
                                     f"valid: {SMPL_JOINTS_24}")
            off = torch.zeros(3, device=device)
            if len(parts) == 3:
                vals = [float(x) for x in parts[2].split(",")]
                if len(vals) != 3:
                    raise SystemExit(f"offset must be dx,dy,dz: '{parts[2]}'")
                off = torch.tensor(vals, device=device, dtype=torch.float32)
            mi, ri = SMPL_JOINTS_24.index(mv), SMPL_JOINTS_24.index(rf)
            joint_links.append((mi, ri, off, mv, rf))
            _J0 = J_reg_link @ verts0_t
            _d0 = (_J0[mi] - (_J0[ri] + off)).norm().item() * 100
            print(f"[opt-frame] joint_link: {mv} -> {rf} + "
                  f"{[round(x,3) for x in off.tolist()]}  (start gap {_d0:.1f} cm)")

    # ── Joint targets: pull a part's palm/sole centroid onto a WORLD point ───
    joint_targets = []
    if args.joint_target:
        from hmr4d.utils.smplx_utils import make_smplx as _mkT
        _rT = _mkT("smpl"); _iT = getattr(_rT, "bm", None) or getattr(_rT, "model", None)
        _v2jT = _iT.lbs_weights.detach().to(device).argmax(dim=1)
        import trimesh as _tmT
        _vtT = _iT.v_template.detach().cpu().numpy()
        _fcT = (_iT.faces_tensor.detach().cpu().numpy()
                if hasattr(_iT, "faces_tensor") else np.asarray(_iT.faces))
        _rnT = np.asarray(_tmT.Trimesh(_vtT, _fcT, process=False).vertex_normals)
        _innerT = torch.tensor(_rnT[:, 1] < -args.inner_thresh, device=device)
        for spec in args.joint_target:
            part, _, xyz = spec.partition(":")
            part = part.strip()
            tgt = torch.tensor([float(v) for v in xyz.split(",")],
                               device=device, dtype=torch.float32)
            names = (PART_GROUPS.get(part[1:]) or CONTACT_GROUPS.get(part[1:], ([],))[0]) \
                if part.startswith("@") else [part]
            bad = [n for n in names if n not in SMPL_JOINTS_24]
            if not names or bad:
                raise SystemExit(f"bad --joint_target part '{part}' ({bad})")
            jids = torch.tensor([SMPL_JOINTS_24.index(n) for n in names], device=device)
            vids = torch.where(torch.isin(_v2jT, jids))[0]
            if args.inner_contact:                       # palm/sole only
                vids = vids[_innerT[vids]]
            if len(vids) == 0:
                raise SystemExit(f"--joint_target {part}: no verts selected")
            joint_targets.append((vids, tgt, part))
            _d0 = (verts0_t[vids].mean(0) - tgt).norm().item() * 100
            print(f"[opt-frame] joint_target {part} -> {[round(x,2) for x in tgt.tolist()]}: "
                  f"{len(vids)} inner verts (start gap {_d0:.1f} cm)")

    # ── Self-collision pairs (body part A must not penetrate body part B) ────
    self_pairs = []
    native_self = None
    if args.self_collision_policy=='cross_body_v1':
        from self_collision_policy import PAIRS
        if not args.native_smplx_model:raise ValueError('cross_body_v1 requires native SMPL-X')
        args.self_collision=list(PAIRS);args.self_margin=0.
        if args.rich_contacts:   # region pairs joined by a self contact (crossed legs) are exempt (self_collision_policy)
            from self_collision_policy import pairs_for, exempt_pairs
            _rc=json.loads(Path(args.rich_contacts).read_text());_rc=_rc.get('contacts',_rc) if isinstance(_rc,dict) else _rc
            args.self_collision=pairs_for(_rc)
            if exempt_pairs(_rc):print('[opt-frame] self-contact exempt self-collision pairs: '+', '.join(exempt_pairs(_rc)))

    if args.self_collision and args.native_smplx_model:
        from native_self_collision import NativeSelfCollision
        if args.self_refresh_every < 1 or args.self_margin < 0 or args.w_self < 0:
            raise SystemExit('Invalid native self-collision settings')
        native_self=NativeSelfCollision(faces,smplx_model.lbs_weights.detach().cpu().numpy(),
            args.self_collision,device,margin=args.self_margin,
            same_leg_weight_scale=args.same_leg_self_weight_scale,same_leg_deep_scale=args.same_leg_self_deep_scale,
            same_leg_deep_threshold=args.same_leg_self_deep_threshold,same_leg_margin=args.same_leg_self_margin,same_leg_peak_scale=args.same_leg_self_peak_scale,
            policy=args.self_collision_policy,tolerance=args.self_tolerance,depth_scale=args.self_depth_scale,peak_scale=args.self_peak_scale)
        native_self_before=native_self.metrics(verts0_t)
        print('[opt-frame] native self-collision BEFORE: '+json.dumps({k:native_self_before[k] for k in ['inside_vertex_direction_count','max_depth_cm']}))
    elif args.self_collision:
        from hmr4d.utils.smplx_utils import make_smplx as _mkS
        _rS = _mkS("smpl"); _iS = getattr(_rS, "bm", None) or getattr(_rS, "model", None)
        _v2jS = _iS.lbs_weights.detach().to(device).argmax(dim=1)
        for spec in args.self_collision:
            if spec.count(":") != 1:
                raise SystemExit(f"bad --self_collision '{spec}'; want 'A:B'")
            a_spec, b_spec = spec.split(":")
            a_j = [SMPL_JOINTS_24.index(n) for n in resolve_parts(a_spec)]
            b_j = [SMPL_JOINTS_24.index(n) for n in resolve_parts(b_spec)]
            a_v = torch.where(torch.isin(_v2jS, torch.tensor(a_j, device=device)))[0]
            b_v = torch.where(torch.isin(_v2jS, torch.tensor(b_j, device=device)))[0]
            self_pairs.append((a_v, b_v, a_spec.strip(), b_spec.strip()))
            print(f"[opt-frame] self_collision {a_spec.strip()} ({len(a_v)}v) "
                  f"vs {b_spec.strip()} ({len(b_v)}v)")

    # ── Contact: which body verts must touch which scene points ─────────────
    # Rule per part: verts whose normal points along DIR meet scene points whose
    # normal points against DIR, nearest within --contact_max_dist. DIR is the
    # gravity down-vector for butt/feet; for the back it is the body's own
    # backward axis, since a vertical backrest has no gravity reference.
    contact_specs = []
    if args.contact_parts:
        from hmr4d.utils.smplx_utils import make_smplx as _mk
        _ref = _mk("smpl")
        _inner = getattr(_ref, "bm", None) or getattr(_ref, "model", None)
        vert2joint = _inner.lbs_weights.detach().to(device).argmax(dim=1)
        J_reg = _inner.J_regressor.detach().to(device)

        # Anatomical INNER surface (palm + sole): the down-facing verts in the SMPL
        # rest T-pose, where both palms and soles face -Y. This is a fixed vertex
        # subset, so it stays the palm/sole no matter how the limb is posed — a hand
        # reaching UP still contacts with its palm, not the back of the hand.
        import trimesh as _tm
        _vt = _inner.v_template.detach().cpu().numpy()
        _fc = (_inner.faces_tensor.detach().cpu().numpy()
               if hasattr(_inner, "faces_tensor") else np.asarray(_inner.faces))
        _rn = np.asarray(_tm.Trimesh(_vt, _fc, process=False).vertex_normals)
        inner_mask = torch.tensor(_rn[:, 1] < -args.inner_thresh, device=device)
        _HANDFOOT = {"left_foot", "right_foot", "left_ankle", "right_ankle",
                     "left_hand", "right_hand", "left_wrist", "right_wrist"}

        def body_axes(verts):
            """(up, backward) of the BODY in world coords, from its joints."""
            J = J_reg @ verts
            up = J[SMPL_JOINTS_24.index("spine3")] - J[SMPL_JOINTS_24.index("pelvis")]
            lat = J[SMPL_JOINTS_24.index("left_hip")] - J[SMPL_JOINTS_24.index("right_hip")]
            up = up / up.norm()
            fwd = torch.cross(up, lat / lat.norm(), dim=0)
            fwd = fwd / fwd.norm()
            # Disambiguate the cross-product sign: the knees are in FRONT of the
            # pelvis (emphatically so when seated).
            knee = 0.5 * (J[SMPL_JOINTS_24.index("left_knee")]
                          + J[SMPL_JOINTS_24.index("right_knee")])
            if torch.dot(fwd, knee - J[SMPL_JOINTS_24.index("pelvis")]) < 0:
                fwd = -fwd
            return up, -fwd

        want, want_tokens = [], []
        for tok in args.contact_parts.replace(",", " ").split():
            if tok.startswith("@"):
                if tok[1:] not in CONTACT_GROUPS:
                    raise SystemExit(f"unknown group {tok}; have "
                                     f"{['@' + g for g in CONTACT_GROUPS]}")
                js, dr = CONTACT_GROUPS[tok[1:]]
                want.append((list(js), dr))
            else:
                if tok not in SMPL_JOINTS_24:
                    raise SystemExit(f"unknown contact part '{tok}'; valid: "
                                     f"{SMPL_JOINTS_24} or "
                                     f"{['@' + g for g in CONTACT_GROUPS]}")
                want.append(([tok], "down"))
            want_tokens.append(tok)          # key for --contact_region_part

        # Per-part region files, keyed by the SAME token used in --contact_parts.
        per_part_region = {}
        for spec in (args.contact_region_part or []):
            if "=" not in spec:
                raise SystemExit(f"--contact_region_part wants TOKEN=PATH, got '{spec}'")
            tok, path = spec.split("=", 1)
            if tok not in want_tokens:
                raise SystemExit(
                    f"--contact_region_part '{tok}' is not in --contact_parts "
                    f"({want_tokens}). The token must match exactly, '@feet' included.")
            if not Path(path).is_file():
                raise SystemExit(f"--contact_region_part {tok}: no such file {path}")
            per_part_region[tok] = path

        with torch.no_grad():
            _v0 = forward_world(body_pose_var, global_orient_var, transl_var, scale_var)
            _n0 = _vertex_normals(_v0.unsqueeze(0), faces_t)[0]
            _up, _back = body_axes(_v0)
            print(f"[opt-frame] body axes: up={[round(x,2) for x in _up.tolist()]}  "
                  f"backward={[round(x,2) for x in _back.tolist()]}")
            # Per-part contact verts (palm/sole), needed both to build sup and — in
            # region mode — to assign each contact-region point to its nearest part.
            spec_vids = []
            for js, dr in want:
                d = (torch.tensor([0., 0., -1.], device=device) if dr == "down"
                     else _back)
                jids = torch.tensor([SMPL_JOINTS_24.index(n) for n in js], device=device)
                v = torch.where(torch.isin(vert2joint, jids))[0]
                if args.inner_contact and all(n in _HANDFOOT for n in js):
                    # restrict to the anatomical palm/sole (orientation-independent)
                    v = v[inner_mask[v]]
                else:
                    # body verts facing DIR (current-normal rule)
                    v = v[(_n0[v] @ d) > args.contact_oppose]
                spec_vids.append(v)

            # Region mode: the support "surface" is the scene faces near the PREDICTED
            # contact region (per part), not the nearest orientation-matching face.
            spec_region_mask = [None] * len(want)
            if per_part_region:
                # PER-PART mode: each part's support surface comes ONLY from its own
                # region file, so nothing is inferred. The shared-file path below has
                # to guess ownership by nearest palm/sole centroid, which fails
                # exactly where it matters: on a treadmill the two handrails are
                # 77cm apart and either hand is nearer to one of them than to its own
                # true contact once the start pose is off, so a foot region can claim
                # a hand's rail. Colour-per-part masks (segment_contact_region.py
                # --multicolor, back-projected once per hue) remove the guess.
                print(f"[opt-frame] contact_region: PER-PART "
                      f"({len(per_part_region)} file(s)), radius "
                      f"{args.contact_region_radius*100:.0f}cm — no cross-part assignment")
                for si, tok in enumerate(want_tokens):
                    path = per_part_region.get(tok)
                    if path is None:
                        print(f"[opt-frame]   {tok}: no --contact_region_part entry "
                              f"— this part gets NO contact term")
                        continue
                    rpts = torch.from_numpy(_load_region(path)).to(device)
                    dmin = torch.cdist(scene_pts, rpts).min(dim=1).values
                    spec_region_mask[si] = dmin <= args.contact_region_radius
                    print(f"[opt-frame]   {tok}: {len(rpts)} region pts "
                          f"<- {Path(path).name}")
            elif args.contact_region is not None:
                region_pts = torch.from_numpy(_load_region(args.contact_region)).to(device)
                cen = torch.stack([(_v0[v].mean(0) if len(v) else
                                    torch.full((3,), 1e9, device=device))
                                   for v in spec_vids])                  # (S,3)
                dcen = torch.cdist(region_pts, cen)                      # (N,S)
                assign = dcen.argmin(dim=1)
                # A region point belongs to a declared part only if it is within
                # --contact_max_dist of that part's palm/sole; otherwise it belongs
                # to some OTHER (undeclared) contact and must not pollute this one
                # (e.g. foot contacts when only the hands are declared).
                if args.region_part_max_dist is not None:
                    keep = dcen.min(dim=1).values <= args.region_part_max_dist
                    print(f"[opt-frame] contact_region: {len(region_pts)} pts, "
                          f"{int(keep.sum())} within "
                          f"{args.region_part_max_dist*100:.0f}cm of a declared part, "
                          f"radius {args.contact_region_radius*100:.0f}cm")
                else:
                    keep = torch.ones(len(region_pts), dtype=torch.bool, device=device)
                    print(f"[opt-frame] contact_region: {len(region_pts)} pts, all "
                          f"assigned to nearest declared part (no part gate), "
                          f"radius {args.contact_region_radius*100:.0f}cm")
                for si in range(len(want)):
                    rpts = region_pts[(assign == si) & keep]
                    if len(rpts) == 0:
                        continue
                    dmin = torch.cdist(scene_pts, rpts).min(dim=1).values
                    spec_region_mask[si] = dmin <= args.contact_region_radius

            for si, (js, dr) in enumerate(want):
                d = (torch.tensor([0., 0., -1.], device=device) if dr == "down"
                     else _back)
                vids = spec_vids[si]
                if spec_region_mask[si] is not None:
                    # SURFACE = surface of this part's contact REGION, every face
                    # whatever it faces (default, no normal filter: a rail side, a
                    # rung top and its edge all count). --contact_region_min_faces N>0
                    # restores the legacy facing filter (up-facing for feet) when at
                    # least N facing faces exist.
                    facing = (scene_nrm @ d) < -args.contact_oppose
                    sup_f = torch.where(spec_region_mask[si] & facing)[0]
                    if args.contact_region_min_faces > 0 and len(sup_f) >= args.contact_region_min_faces:
                        sup = sup_f; src = "region+facing"
                    else:
                        sup = torch.where(spec_region_mask[si])[0]; src = "region(any-face)"
                elif args.contact_region is not None:
                    # Region mode but no region points near this part: SKIP it.
                    # Falling back to the whole-scene surface would be location-
                    # blind (palm snaps to the nearest random plank).
                    print(f"[opt-frame] contact {js}: no contact-region pts near "
                          f"this part — SKIPPED (not falling back to whole scene)")
                    continue
                else:
                    # SURFACE = nearest scene face facing AGAINST dir (original rule).
                    sup = torch.where((scene_nrm @ d) < -args.contact_oppose)[0]
                    src = "orient"
                if len(vids) == 0 or len(sup) == 0:
                    print(f"[opt-frame] contact {js} dir={dr}: SKIPPED "
                          f"({len(vids)} verts, {len(sup)} surfaces)")
                    continue
                contact_specs.append((vids, scene_pts[sup], dr, js))
                dist = torch.cdist(_v0[vids], scene_pts[sup]).min(dim=1).values
                _sz = scene_pts[sup][:, 2]
                print(f"[opt-frame] contact {'+'.join(js)} dir={dr} [{src}]: {len(vids)} "
                      f"verts -> {len(sup)} surfaces, median dist {dist.median()*100:.1f}cm"
                      f"  (part z {_v0[vids][:, 2].min():.3f}..{_v0[vids][:, 2].max():.3f}, "
                      f"surface z {_sz.min():.3f}..{_sz.max():.3f})")
                # Check against the UP-FACING part of the surface only, so the check is
                # the same whether or not the loss filters faces by normal: a sole that
                # starts under a rung is a problem either way (any-face mode would let it
                # "contact" the underside; facing mode cannot get it through the rung).
                _upz = scene_pts[sup][(scene_nrm[sup] @ d) < -args.contact_oppose][:, 2]
                if dr == "down" and len(_upz) and _v0[vids][:, 2].min() < _upz.min() - 0.05:
                    print(f"[opt-frame]   WARNING: {'+'.join(js)} starts BELOW the up-facing "
                          f"part of its support surface (z {_upz.min():.3f}) — the penetration "
                          f"term will not let it pass through. Slide the body first "
                          f"(target z {_upz.median()+0.01:.3f}) or "
                          f"expect a foot-under-the-rung minimum.")
        if not contact_specs:
            raise SystemExit("no usable contact pairs — check --contact_parts")
        if args.contact_tol <= args.pen_margin:
            print(f"[opt-frame] WARNING: contact_tol <= pen_margin — no window "
                  f"satisfies both terms.")

    # ── 2D silhouette: rendered body alpha must match the keyframe's human mask ─
    # Camera = the npz's T_cam2world (the DSLR / GVHMR camera) with the DSLR
    # intrinsics rescaled to the mask. Soft rasterizer (pytorch3d) so the alpha is
    # differentiable w.r.t. transl / global_orient / scale / pose.
    mask_ctx = None
    if args.mask is not None:
        import json as _json
        from PIL import Image as _Im
        from pytorch3d.structures import Meshes
        from pytorch3d.utils import cameras_from_opencv_projection
        from pytorch3d.renderer import (RasterizationSettings, MeshRasterizer,
                                        SoftSilhouetteShader, BlendParams)
        if args.mask_intrinsics_json is None:
            raise SystemExit("--mask needs --mask_intrinsics_json (camera of the "
                             "npz's T_cam2world, i.e. the DSLR intrinsics json)")
        jm = _json.loads(Path(args.mask_intrinsics_json).read_text())
        m_img = _Im.open(args.mask).convert("L")
        if abs(m_img.width / m_img.height - jm["w"] / jm["h"]) > 0.02:
            raise SystemExit(f"--mask {m_img.width}x{m_img.height} has a different "
                             f"aspect than the intrinsics {jm['w']}x{jm['h']}")
        MW = int(args.mask_render_w)
        MH = int(round(MW * jm["h"] / jm["w"]))
        sxm = MW / jm["w"]
        K_m = torch.tensor([[jm["fl_x"] * sxm, 0, jm["cx"] * sxm],
                            [0, jm["fl_y"] * sxm, jm["cy"] * sxm], [0, 0, 1]],
                           dtype=torch.float32, device=device)
        T_w2c = torch.linalg.inv(T_cam2world)
        cam_m = cameras_from_opencv_projection(
            T_w2c[:3, :3][None].contiguous(), T_w2c[:3, 3][None].contiguous(), K_m[None],
            torch.tensor([[MH, MW]], dtype=torch.float32, device=device)).to(device)
        tgt_m = torch.tensor(np.asarray(m_img.resize((MW, MH), _Im.BILINEAR)) / 255.0,
                             dtype=torch.float32, device=device)
        rast_soft = MeshRasterizer(cameras=cam_m, raster_settings=RasterizationSettings(
            image_size=(MH, MW), blur_radius=args.mask_blur, faces_per_pixel=50))
        shader_sil = SoftSilhouetteShader(blend_params=BlendParams(sigma=1e-4, gamma=1e-4))

        def render_sil(vw):
            """(alpha (H,W) differentiable, nearest body depth (H,W), -1 = none)."""
            mesh = Meshes(verts=vw[None], faces=faces_t[None])
            frags = rast_soft(mesh)
            return shader_sil(frags, mesh)[0, ..., 3], frags.zbuf[0, ..., 0]

        # Scene depth from the same camera: a mask pixel where the SCENE is nearer
        # than the body is one the image model's human could not have been seen at
        # (a ladder rail in front of the shin), so the body's alpha there carries no
        # information — drop it. Full scene mesh, so occluders outside the body
        # crop count too. Hard rasterizer, once.
        occ_z = None
        if not args.no_mask_occlusion:
            rast_hard = MeshRasterizer(cameras=cam_m, raster_settings=RasterizationSettings(
                image_size=(MH, MW), blur_radius=0.0, faces_per_pixel=1,
                max_faces_per_bin=max(20000, len(scene_mesh.faces) // 4)))
            sv_ = torch.from_numpy(np.asarray(scene_mesh.vertices, np.float32)).to(device)
            sf_ = torch.from_numpy(np.asarray(scene_mesh.faces, np.int64)).to(device)
            with torch.no_grad():
                occ_z = rast_hard(Meshes(verts=sv_[None], faces=sf_[None])).zbuf[0, ..., 0]
            del sv_, sf_

        def mask_weights(body_z):
            """Per-pixel loss weight: 0 where the scene occludes the body."""
            if occ_z is None:
                return torch.ones_like(tgt_m)
            has = body_z > 0
            zfill = body_z[has].median() if has.any() else torch.tensor(1e9, device=device)
            zb = torch.where(has, body_z, zfill)
            occluded = (occ_z > 0) & (occ_z < zb - 0.02)
            return (~occluded).float()

        def mask_iou(sil, wpix=None):
            s = sil > 0.5
            t = tgt_m > 0.5
            if wpix is not None:
                s = s & (wpix > 0); t = t & (wpix > 0)
            return float((s & t).sum()) / max(float((s | t).sum()), 1.0)

        with torch.no_grad():
            sil0_m, z0_m = render_sil(verts0_t)
            w0_m = mask_weights(z0_m)
        print(f"[opt-frame] mask: {args.mask.name} ({m_img.width}x{m_img.height}) -> "
              f"render {MW}x{MH}, target {float((tgt_m > 0.5).float().mean()) * 100:.1f}% of "
              f"image, IoU(before)={mask_iou(sil0_m, w0_m):.3f}, "
              f"{int((w0_m == 0).sum())} scene-occluded px excluded, w_mask={args.w_mask}")
        mask_ctx = dict(render=render_sil, weights=mask_weights, iou=mask_iou,
                        tgt=tgt_m, sil0=sil0_m, w0=w0_m, W=MW, H=MH)

    optimizer = (torch.optim.SGD(params, lr=args.lr, momentum=args.momentum)
                 if args.optimizer == "sgd" else torch.optim.Adam(params, lr=args.lr))



    def pen_terms(pv):
        """Pen loss on per-point violations pv >= 0 (see --pen_norm, --w_pen_deep)."""
        sq = pv ** 2
        if args.pen_norm == "violating":
            nv = (pv > 0).sum()
            out = {"pen": args.w_pen * (sq.sum() / nv if nv > 0 else sq.sum())}
        else:
            out = {"pen": args.w_pen * sq.mean()}
        if args.w_pen_deep > 0 and sq.numel():
            out["pen_deep"] = args.w_pen_deep * torch.topk(sq, min(args.pen_deep_k, sq.numel())).values.mean()
        return out

    rigid_report = None
    if args.stage_a_collision_first:
        from rigid_scene_escape import RigidSceneSearch, compose_root, transform
        with torch.no_grad():
            rigid_v,rigid_j=forward_world(body_pose,global_orient,transl,return_joints=True)
            if volume_samples is not None:
                rp,rv,ro=volume_samples.points(rigid_v,rigid_j,refresh=True);rigid_points=rp[rv];rigid_owners=ro[rv]
            else:rigid_points=rigid_v;rigid_owners=torch.arange(len(rigid_v),device=device)
        sib_kw={}
        if scene_in_body_on:
            sib_kw=dict(body_grid=BodyDepthGrid(rigid_v,faces_t,vertex_allowance=region_allow_v),scene_points=scene_pts,scene_allowed=sib_allowed)
        if region_allow_v is not None:sib_kw['point_allowance']=region_allow_v[rigid_owners]
        search=RigidSceneSearch(scene_sdf,rigid_points,rigid_v,rigid_j,
            rich_doc['contacts'] if rich_contacts else [],max_shift=args.rigid_max_shift,
            max_angle_deg=args.rigid_max_angle,max_contact_drift=args.rigid_contact_drift,
            reach_slack=args.rigid_reach_slack,topk=args.pen_deep_k,translation_only=args.rigid_translation_only,contact_weight=args.rigid_contact_weight,**sib_kw)
        chosen,rigid_report=search.run(args.n_iters,args.lr,args.w_pen,args.w_pen_deep)
        with torch.no_grad():
            go,tr=compose_root(global_orient,transl,R_w,chosen)
            global_orient_var.copy_(go);transl_var.copy_(tr)
            actual=forward_world(body_pose,go,tr)
            expected=transform(rigid_v,rigid_j[0],chosen[None])[0]
            reconstruction_error=float((actual-expected).abs().max())
            if reconstruction_error>2e-5:raise ValueError('Rigid SMPL-X root conversion mismatch')
        rigid_report['native_root_conversion_error_m']=reconstruction_error
        rigid_report['effective_contact_loss_weight']=0
        out_path.with_suffix('.rigid_search.json').write_text(json.dumps(rigid_report,indent=2,allow_nan=False)+'\n')
        print('[opt-frame] collision-first A selected',rigid_report['selected'],flush=True)

    pen_band = args.pen_margin + 0.005
    corr = None
    ccorr = None
    coverage_history=[]
    crossing_planes,crossing_history=[],[]
    crossing_targets={}
    if crossing_scene is not None:
        from self_collision_policy import region as _region
        for c in (rich_doc['contacts'] if rich_contacts else []):
            if c.get('target_position_world') is not None:crossing_targets.setdefault(_region(c.get('body_part')),[]).append(np.asarray(c['target_position_world'],float))
    def limb_crossing_planes(J,scene,targets):
        """Planes of the crossed scan triangles per crossing bone (pose_metric.CHAINS), normal toward the proximal joint; crossings within
        pose_metric.CROSSING_CONTACT_M of a contact target of the same limb are allowed (hand on a bar, calf on an edge)."""
        import pose_metric as _pm
        out=[]
        for limb,chain in _pm.CHAINS.items():
            for k,(a,b) in enumerate(zip(chain,chain[1:])):
                A,B=J[a],J[b];L=float(np.linalg.norm(B-A))
                for t,fi in _pm.limb_segment_hits(scene,A,B,chain,k,faces=True):
                    P=A+(B-A)/L*t
                    if any(np.linalg.norm(P-q)<=_pm.CROSSING_CONTACT_M for q in targets.get(limb,[])):continue
                    T=scene.P[scene.F[fi]];n=np.cross(T[1]-T[0],T[2]-T[0]);n/=max(np.linalg.norm(n),1e-12)
                    if (A-P)@n<0:n=-n
                    # only the crossing bone itself, from the crossing to its distal joint; the distal joints further down the chain (wrist
                    # / ankle) are NOT held to this infinite plane (w50 + wrist lifted it 37 cm above the rim)
                    f0=t/L;out.append(dict(limb=limb,bone=_pm.BONE_NAMES[(a,b)],a=a,b=b,t=round(t,4),s=[f0+(1-f0)*q for q in (.25,.5,.75,1.)],distal=[],
                                           p0=torch.as_tensor(P,dtype=torch.float32,device=device),n=torch.as_tensor(n,dtype=torch.float32,device=device)))
                    break
        return out
    for it in range(0 if rigid_report is not None else args.n_iters):
        optimizer.zero_grad()
        if rich_contacts or native_joint_targets or volume_samples is not None or crossing_scene is not None:
            verts_w,joints_w=forward_world(body_pose_var,global_orient_var,transl_var,scale_var,return_joints=True)
        else:
            verts_w = forward_world(body_pose_var, global_orient_var, transl_var, scale_var)

        # Refresh penetration correspondences from the CURRENT pose.
        if scene_sdf is not None:
            # Human points query one static scene field. No scene-to-body
            # distances, body normals, or old pair correspondences drive loss.
            if volume_samples is not None:
                sdf_points,sdf_valid,sdf_owners=volume_samples.points(verts_w,joints_w,refresh=(it%args.refresh_every==0))
            else:
                sdf_points=verts_w;sdf_valid=torch.ones(len(verts_w),dtype=torch.bool,device=device);sdf_owners=torch.arange(len(verts_w),device=device)
            scene_values=sdf_query(sdf_points,sdf_owners)
            corr={'vi':torch.where((scene_values.detach()<pen_band)&sdf_valid)[0]}
        elif corr is None or it % args.refresh_every == 0:
            with torch.no_grad():
                normals = _vertex_normals(verts_w.unsqueeze(0), faces_t)[0]
                sdf, nn_idx = _sdf_to_body(scene_pts, verts_w, normals)
                act = sdf < pen_band
                if pen_vmask is not None and not args.no_new_pen:
                    # ALLOWLIST mode: a scene point only counts if the body vert
                    # it is nearest to belongs to a part we care about. Anything
                    # else is invisible — and free to be driven into the scene.
                    act = act & pen_vmask[nn_idx]
                fix = (pen_vmask[nn_idx[act]] if pen_vmask is not None
                       else torch.ones(int(act.sum()), dtype=torch.bool, device=device))
                corr = {
                    "pts": scene_pts[act],
                    "vi": nn_idx[act],
                    "n": normals[nn_idx[act]],
                    "ns": scene_nrm[act],
                    "sdf0": harm0_all[act],
                    "fix": fix,
                }
                if args.penetration_model=='scene_body':
                    plane_now=((verts_w[nn_idx]-scene_pts)*scene_nrm).sum(-1)
                    coverage_history.append(dict(iteration=it,**coverage_report(sdf,plane_now,args.pen_margin,args.pen_tol)))

        losses = {}
        if rich_contacts:
            losses.update(rich_contacts.losses(verts_w,joints_w,args.rich_normal_scale,args.rich_direction_scale))
            if 'rich_position' in losses:losses['rich_position']*=args.rich_position_scale
        if knee_guard:
            losses.update(knee_guard.losses(verts_w,joints_w,body_pose_var))
            for key in ['knee_joint_position','knee_skin_plane']:
                if key in losses:losses[key]*=args.rich_position_scale
        if native_joint_targets:
            losses['native_joint_target'] = args.w_target * torch.stack(
                [(joints_w[j] - t).square().sum() for _, j, t in native_joint_targets]).mean()
        if patch_contacts:
            losses['patch_contact'] = args.w_patch_contact * torch.stack([
                (verts_w[ids].mean(0)-target).square().sum()
                for ids,target,_ in patch_contacts]).mean()
        # ── THE loss: penetration push-out ──────────────────────────────────
        if scene_sdf is not None:
            active=(scene_values.detach()<pen_band)&sdf_valid
            fix=(pen_vmask[sdf_owners] if pen_vmask is not None else torch.ones_like(active))
            selected=active & fix
            if selected.any():losses.update(pen_terms(torch.relu(args.pen_margin-scene_values[selected])))
            else:losses['pen']=verts_w.sum()*0
            protected=(~fix)&sdf_valid
            if args.no_new_pen and protected.any():
                hv=torch.relu(torch.minimum(sdf_initial_values,torch.full_like(sdf_initial_values,args.pen_margin))[protected]-scene_values[protected])
                nv=(hv>0).sum()
                if nv>0:losses['pen_harm']=args.w_harm*hv.square().sum()/nv
            if it%25==0 or it==args.n_iters-1:
                scene_sdf_history.append(dict(iteration=it,**scene_sdf.metrics(sdf_points[sdf_valid],args.pen_tol)))
        elif len(corr["vi"]):
            v = verts_w[corr["vi"]]                          # (N, 3)
            if args.push == "scene":
                # Body vert must sit on the OUTWARD side of the scene surface.
                # Push is +n_scene, which is coherent across a locally flat
                # surface (a seat lifts the whole body up as a unit).
                sdf_plane = ((v - corr["pts"]) * corr["ns"]).sum(dim=-1)
            else:
                # Body vert retreats along its own inward normal. Note this is
                # a compression field: -n points inward everywhere, so opposing
                # contacts cancel (net ~11% of total) and the only way to
                # satisfy it is to fold the body smaller.
                sdf_plane = ((corr["pts"] - v) * corr["n"]).sum(dim=-1)
            if args.penetration_model=='scene_body':
                # Keep normals current even between nearest-neighbour refreshes.
                # Detach sign/normals; the distance itself has a real gradient.
                with torch.no_grad():current_normals=_vertex_normals(verts_w.unsqueeze(0),faces_t)[0]
                body_distance=signed_body_distance(corr['pts'],v,current_normals[corr['vi']])
                sdf_plane=combined_clearance(sdf_plane,body_distance,args.penetration_model)
            if args.no_new_pen:
                m = torch.full_like(corr["sdf0"], args.pen_margin)
                fixm = corr["fix"]
                # Points to FIX: push fully outside.
                if fixm.any():
                    pv = torch.relu(m[fixm] - sdf_plane[fixm])
                    losses.update(pen_terms(pv))
                # Everything else: no deeper than it began. Normalised by the
                # VIOLATING count, not the active count — otherwise thousands of
                # already-satisfied points average this down into irrelevance.
                if (~fixm).any():
                    hv = torch.relu(torch.minimum(corr["sdf0"], m)[~fixm]
                                    - sdf_plane[~fixm])
                    nv = (hv > 0).sum()
                    if nv > 0:
                        losses["pen_harm"] = args.w_harm * (hv ** 2).sum() / nv
            else:
                tgt = torch.full_like(sdf_plane, args.pen_margin)
                pen = torch.relu(tgt - sdf_plane)
                losses.update(pen_terms(pen))

        if scene_in_body_on:
            with torch.no_grad():_sib_n=_vertex_normals(verts_w.unsqueeze(0),faces_t)[0]
            _sib,_=scene_in_body_violation(scene_pts,verts_w,_sib_n,sib_allowed,args.pen_tol,vertex_allowed=region_allow_v)
            if _sib.numel():
                _t=pen_terms(_sib);losses['scene_in_body']=w_sib/args.w_pen*_t['pen']
                if 'pen_deep' in _t:losses['scene_in_body_deep']=w_sib/args.w_pen*_t['pen_deep']
        if forbidden:  # plan contact locks: forbidden pairs, 1.5 cm clearance, no allowance
            _fv=torch.cat([v for v,_ in forbidden_violation(verts_w)])
            if _fv.numel():
                _t=pen_terms(_fv);losses['forbidden']=w_forb/args.w_pen*_t['pen']
                if 'pen_deep' in _t:losses['forbidden_deep']=w_forb/args.w_pen*_t['pen_deep']
        if root_shift_reason is not None:
            losses['root_shift']=1e3*torch.relu((transl_var-transl).norm()-root_shift_max).square()

        # ── Contact: pull designated verts DOWN onto a support surface ──────
        # Opposes pen. pen says "not inside"; contact says "touching". Together
        # they say "resting on" — which neither says alone.
        if contact_specs:
            gaps = []
            for vids, sup_pts, _dr, _js in contact_specs:
                d_sup = torch.cdist(verts_w[vids], sup_pts).min(dim=1).values
                gaps.append(torch.relu(d_sup - args.contact_tol) ** 2)
            losses["contact"] = args.w_contact * torch.cat(gaps).mean()

        # ── Joint-to-joint link: pull mover joint onto ref (+ offset) ───────
        if joint_links:
            J = J_reg_link @ verts_w                          # (24, 3)
            terms = [((J[mi] - (J[ri] + off)) ** 2).sum()
                     for mi, ri, off, _, _ in joint_links]
            losses["link"] = args.w_link * torch.stack(terms).mean()

        # ── Joint target: pull each part's palm/sole centroid onto a world pt ─
        if joint_targets:
            tt = [((verts_w[vids].mean(0) - tgt) ** 2).sum()
                  for vids, tgt, _ in joint_targets]
            losses["target"] = args.w_target * torch.stack(tt).mean()

        # ── Self-collision: push interpenetrating body parts apart ──────────
        if native_self:
            losses['self']=args.w_self*native_self.loss(verts_w,refresh=(it%args.self_refresh_every==0))
        if crossing_scene is not None:
            if it%args.crossing_refresh_every==0:
                crossing_planes=limb_crossing_planes(joints_w.detach().cpu().numpy(),crossing_scene,crossing_targets)
                if crossing_planes:crossing_history.append(dict(iteration=it,crossings=[dict(limb=c['limb'],bone=c['bone'],at=c['t']) for c in crossing_planes]))
            if crossing_planes:
                terms=[]
                for c in crossing_planes:
                    a,b=joints_w[c['a']],joints_w[c['b']]
                    pts=torch.stack([a+(b-a)*s_ for s_ in c['s']]+[joints_w[j] for j in c['distal']])
                    side=((pts-c['p0'])*c['n']).sum(-1)
                    terms.append(torch.relu(args.crossing_margin-side).square().sum())
                losses['crossing']=args.w_crossing*torch.stack(terms).sum()
        if self_pairs:
            sc = []
            for a_v, b_v, _, _ in self_pairs:
                # Refresh correspondences + normals from the current pose (no
                # grad through the neighbour search / normals), same as scene pen.
                with torch.no_grad():
                    nrm = _vertex_normals(verts_w.unsqueeze(0), faces_t)[0]
                    # A-verts inside B: nearest B vert, signed by B's outward normal
                    D = torch.cdist(verts_w[a_v], verts_w[b_v])
                    dmin, bi = D.min(dim=1)
                    a_in = ((verts_w[a_v] - verts_w[b_v][bi]) * nrm[b_v][bi]).sum(-1) < 0
                    # B-verts inside A (symmetric)
                    D2 = torch.cdist(verts_w[b_v], verts_w[a_v])
                    d2, ai = D2.min(dim=1)
                    b_in = ((verts_w[b_v] - verts_w[a_v][ai]) * nrm[a_v][ai]).sum(-1) < 0
                for mask, src, dst, di, nn in ((a_in, a_v, b_v, bi, nrm),):
                    if mask.any():
                        va = verts_w[src][mask]
                        vb = verts_w[dst][di[mask]]
                        n_b = nn[dst][di[mask]].detach()
                        # signed distance of A-vert outside B along B's normal
                        sd = ((va - vb) * n_b).sum(-1)
                        sc.append(torch.relu(args.self_margin - sd) ** 2)
                if b_in.any():
                    vb = verts_w[b_v][b_in]
                    va = verts_w[a_v][ai[b_in]]
                    n_a = nrm[a_v][ai[b_in]].detach()
                    sd = ((vb - va) * n_a).sum(-1)
                    sc.append(torch.relu(args.self_margin - sd) ** 2)
            if sc:
                losses["self"] = args.w_self * torch.cat(sc).mean()

        # ── Silhouette: rendered alpha vs the keyframe's human mask ─────────
        # Normalised by the mask AREA (not the image), so it reads like 1-IoU
        # and does not shrink with image size or a small person.
        if mask_ctx is not None:
            sil_m, zb_m = mask_ctx["render"](verts_w)
            with torch.no_grad():
                wpix_m = mask_ctx["weights"](zb_m)
            losses["mask"] = args.w_mask * (wpix_m * (sil_m - mask_ctx["tgt"]) ** 2).sum() \
                / mask_ctx["tgt"].sum().clamp(min=1.0)

        if args.free_global_orient and args.w_orient_reg > 0:
            losses["orient_reg"] = args.w_orient_reg * 3 * weighted_pose_loss(
                global_orient_var, global_orient, orient_reg_w, "geodesic")

        # Optional guard (off by default → pen-only).
        if args.reg_weight > 0:
            losses["pose_reg"] = args.reg_weight * weighted_pose_loss(
                body_pose_var, pose_reg_reference, pose_reg_weights, args.pose_reg_metric)
        if budget is not None:
            lb, _ = pose_budget_loss(body_pose_var, budget_ref, *budget)
            losses["pose_budget"] = args.w_pose_budget * lb

        # VPoser natural-pose prior: encode body_pose -> latent, penalise ||z||^2.
        if vposer_model is not None:
            losses["vposer"] = args.w_vposer * pose_prior_energy(vposer_model, body_pose_var)

        if not losses:
            print("[opt-frame] no penetration to fix — nothing to optimise")
            break
        total = sum(losses.values())
        if rich_contacts:
            rich_history.append(dict(iteration=it,total=float(total.detach()),
                                     **{k:float(v.detach()) for k,v in losses.items()}))
        if budget is not None and (best_state is None or float(total.detach()) < best_state[0]):
            # keep the best iterate (SGD with momentum oscillated: the last step landed on a 60+ deg swing)
            best_state = (float(total.detach()), it, body_pose_var.detach().clone(), global_orient_var.detach().clone(),
                          transl_var.detach().clone(), scale_var.detach().clone())
        total.backward()
        optimizer.step()
        if budget is not None:
            # hard cap: no joint may rotate more than its cap away from the budget reference
            with torch.no_grad():
                from scipy.spatial.transform import Rotation as _R
                ref = _R.from_rotvec(budget_ref.reshape(-1, 3).double().cpu().numpy()); cur = _R.from_rotvec(body_pose_var.reshape(-1, 3).double().cpu().numpy())
                rel = (ref.inv() * cur).as_rotvec(); ang = np.linalg.norm(rel, axis=1); capv = budget[1].double().cpu().numpy()
                over = ang > capv
                if over.any():
                    rel[over] *= (capv[over] / ang[over])[:, None]
                    body_pose_var.copy_(torch.as_tensor((ref * _R.from_rotvec(rel)).as_rotvec().reshape(body_pose_var.shape), dtype=body_pose_var.dtype, device=device))
        if root_shift_reason is not None:
            # Hard limit (a soft penalty let a strong collision push fling the root away).
            with torch.no_grad():
                d=transl_var-transl;n=d.norm()
                if n>root_shift_max:transl_var.copy_(transl+d*(root_shift_max/n))

        if it % 25 == 0 or it == args.n_iters - 1:
            line = "  ".join(f"{k}={v.item():.5f}" for k, v in losses.items())
            print(f"  it {it:3d}: pen_pts={len(corr['vi'])}  {line}")

    if budget is not None and best_state is not None:
        print(f"[opt-frame] pose budget: using the best iterate {best_state[1]} (total {best_state[0]:.5f})")
        with torch.no_grad():
            body_pose_var.copy_(best_state[2]); global_orient_var.copy_(best_state[3]); transl_var.copy_(best_state[4]); scale_var.copy_(best_state[5])
    with torch.no_grad():
        verts_final = forward_world(body_pose_var.detach(),
                                    global_orient_var.detach()
                                    if args.free_global_orient else global_orient,
                                    transl_var.detach(), scale_var.detach())
    n1, mx1, mn1 = report(verts_final)
    if args.native_smplx_model:
        with torch.no_grad():
            nr = _vertex_normals(verts_final.unsqueeze(0), faces_t)[0]
            sdf, nearest = _sdf_to_body(scene_pts, verts_final, nr)
            assignment = smplx_model.lbs_weights.argmax(1)
            parts = {}
            for name,names in JOINT_GROUPS.items():
                if name not in ['left_arm','right_arm','left_leg','right_leg','spine']: continue
                ji=[SMPLX_BODY_JOINTS.index(n)+1 for n in names]
                if name=='left_arm':ji+=list(range(25,40))
                if name=='right_arm':ji+=list(range(40,55))
                inside=(sdf < -args.pen_tol)&torch.isin(assignment[nearest],torch.tensor(ji,device=device))
                parts[name]=float((-sdf[inside]).max()*100) if inside.any() else 0.
            details=dict(before=dict(points=n0,max_cm=mx0,mean_cm=mn0),
                         after=dict(points=n1,max_cm=mx1,mean_cm=mn1),parts_max_cm=parts,
                         **(region_metrics(verts0_t,verts_final) if region_info is not None else {}),
                         contacts=[dict(**c,error_before_m=float((verts0_t[ids].mean(0)-target).norm()),
                                        error_after_m=float((verts_final[ids].mean(0)-target).norm()))
                                   for ids,target,c in patch_contacts])
            if args.unified_metric: details['unified']=unified_metrics(verts0_t,verts_final)  # pose_metric.py (reporting only)
            if forbidden:  # plan contact locks: min clearance (cm, < 0 = inside) per forbidden pair before / after
                _b=forbidden_violation(verts0_t);_a=forbidden_violation(verts_final)
                details['forbidden_contacts']=[dict(i,clearance_m=c[2],min_clearance_cm_before=None if b[1] is None else round(b[1]*100,2),min_clearance_cm_after=None if a[1] is None else round(a[1]*100,2),
                    violated_after=a[1] is not None and a[1]<0) for i,c,b,a in zip(forbidden_info,forbidden,_b,_a)]
            final_plane=((verts_final[nearest]-scene_pts)*scene_nrm).sum(-1)
            details['penetration_loss']=dict(model=args.penetration_model,weight=args.w_pen,
                normalization=args.pen_norm,deep_weight=args.w_pen_deep,deep_k=args.pen_deep_k,
                refresh_every=args.refresh_every,coverage_before=coverage_before,
                coverage_after=coverage_report(sdf,final_plane,args.pen_margin,args.pen_tol),
                coverage_scope='Fresh full scene-crop correspondences at measurement; optimization nearest indices refresh periodically.',
                limitations='Nearest-vertex signed distances, not exact triangle intersection. Positive per-point residual does not guarantee a useful net rigid gradient or a collision-free optimum.')
            if rigid_report is not None:
                details['rigid_search']={k:v for k,v in rigid_report.items() if k!='records'}
                details['rigid_search']['complete_report']=str(out_path.with_suffix('.rigid_search.json'))
            if scene_sdf is not None:
                if volume_samples is not None:
                    _,final_joints=forward_world(body_pose_var,global_orient_var,transl_var,scale_var,return_joints=True)
                    fp,fvalid,_=volume_samples.points(verts_final,final_joints,refresh=True)
                    final_sample_points=fp[fvalid]
                else:final_sample_points=verts_final
                details['scene_sdf']=dict(**scene_sdf.info,sampling=args.scene_sdf_samples,before=scene_sdf_before,after=scene_sdf.metrics(final_sample_points,args.pen_tol),
                    surface_before=scene_sdf_surface_before,surface_after=scene_sdf.metrics(verts_final,args.pen_tol))
                details['penetration_loss'].update(coverage_scope='Legacy scene-in-body coverage fields are diagnostic only; not optimized in scene_sdf mode.',
                    limitations='Voxel reconstructed scene solid, grid-interpolated distance. Human surface vertices sample the field; incomplete scan geometry and undersampling remain limitations.')
                out_path.with_suffix('.scene_sdf_history.json').write_text(json.dumps(scene_sdf_history,indent=2)+'\n')
            if coverage_history:out_path.with_suffix('.coverage_history.json').write_text(json.dumps(coverage_history,indent=2)+'\n')
        if scene_bundle:
            details['scene_assets']=dict(bundle_path=str(bundle_path.resolve()),
                collision_mesh_path=scene_mesh_path,base_scan_path=scene_bundle['base_scan_path'],
                asset_manifest_sha256=scene_bundle['asset_manifest_sha256'],
                asset_ids=[c['id'] for c in scene_bundle['components'] if c['kind']=='inferred_proxy'],
                frame=scene_bundle['frame'],frame_domain=scene_bundle['frame_domain'])
        if vposer_model is not None:
            with torch.no_grad():
                details['vposer'] = dict(**vposer_info, weight=args.w_vposer,
                    before=float(pose_prior_energy(vposer_model, orig_pose)),
                    after=float(pose_prior_energy(vposer_model, body_pose_var)))
        if crossing_scene is not None:details['limb_crossing']=dict(weight=args.w_crossing,margin_m=args.crossing_margin,refresh_every=args.crossing_refresh_every,history=crossing_history)
        if native_self:
            details['self_collision']=dict(before=native_self_before,after=native_self.metrics(verts_final),
                weight=args.w_self,refresh_every=args.self_refresh_every,pair_specs=args.self_collision)
            if args.unified_metric and native_self.policy=='cross_body_v1':
                import pose_metric
                for key in ('before','after'):pose_metric.attach_self_collision(details['unified'][key],details['self_collision'][key],pose_metric.metric_config(args.abc_config))
        if rich_contacts:
            with torch.no_grad():
                rv1,rj1=forward_world(body_pose_var,global_orient_var,transl_var,scale_var,return_joints=True)
                details['rich_contacts']=dict(before=rich_before,after=rich_contacts.metrics(rv1,rj1),
                    normal_scale=args.rich_normal_scale,direction_scale=args.rich_direction_scale,
                    position_scale=args.rich_position_scale,
                    source=str(args.rich_contacts.resolve()))
                if rigid_report is not None:
                    details['rich_contacts'].update(normal_scale=0.,direction_scale=0.,position_scale=0.,
                        role='Necessary reach bounds and ranking tie-break only; all contact losses bypassed in collision-first A')
                    for row in details['rich_contacts']['after']:
                        for key in ['normal_constraint_enabled','direction_constraint_enabled']:
                            row[key.replace('_constraint_enabled','_evidence_available')]=row[key]
                            row[key]=False
                if knee_guard:
                    details['knee_guard']=dict(before=knee_before,after=knee_guard.metrics(rv1,rj1,body_pose_var))
            out_path.with_suffix('.loss_history.json').write_text(json.dumps(rich_history,indent=2)+'\n')
        out_path.with_suffix('.metrics.json').write_text(json.dumps(details,indent=2)+'\n')
    print(f"[opt-frame] AFTER : {n1} scene pts inside, "
          f"max pen {mx1:.2f} cm, mean {mn1:.2f} cm   "
          f"(was {n0}, {mx0:.2f}, {mn0:.2f})  [whole body]")
    if pen_vmask is not None:
        n1r, mx1r, mn1r = report(verts_final, pen_vmask)
        print(f"[opt-frame] AFTER : {n1r} scene pts inside, max pen {mx1r:.2f} cm, "
              f"mean {mn1r:.2f} cm   [{args.pen_parts} ONLY — the optimised target]")
    if not np.isfinite(verts_final.cpu().numpy()).all():
        raise SystemExit("[opt-frame] DIVERGED: non-finite verts — the 0.00cm "
                         "above is a NaN artifact, not a solution.")
    if args.free_scale:
        print(f"[opt-frame] body scale: {s0:.4f} -> {float(scale_var):.4f}")
    if mask_ctx is not None:
        with torch.no_grad():
            sil1_m, z1_m = mask_ctx["render"](verts_final)
            w1_m = mask_ctx["weights"](z1_m)
        print(f"[opt-frame] mask IoU: {mask_ctx['iou'](mask_ctx['sil0'], mask_ctx['w0']):.3f} "
              f"-> {mask_ctx['iou'](sil1_m, w1_m):.3f}   (scene-occluded px excluded)")
        # before/after overlay: grey = mask only, red = body outside mask,
        # green = overlap, blue tint = scene-occluded (ignored) pixels.
        from PIL import Image as _Im2, ImageDraw as _Dr2
        MW, MH = mask_ctx["W"], mask_ctx["H"]
        bg = None
        if args.mask_image is not None and Path(args.mask_image).is_file():
            bg = np.asarray(_Im2.open(args.mask_image).convert("RGB")
                            .resize((MW, MH), _Im2.BILINEAR)).astype(np.float32) * 0.45

        def _ov(sil, wpix):
            s = (sil > 0.5).cpu().numpy(); t = (mask_ctx["tgt"] > 0.5).cpu().numpy()
            ig = (wpix == 0).cpu().numpy()
            img = (bg.copy() if bg is not None else np.full((MH, MW, 3), 30, np.float32))
            img[t] = img[t] * 0.4 + np.array([110, 110, 110]) * 0.6
            img[s & ~t] = [230, 60, 60]
            img[s & t] = [60, 200, 60]
            img[ig] = img[ig] * 0.5 + np.array([40, 60, 200]) * 0.5
            return _Im2.fromarray(img.clip(0, 255).astype(np.uint8))

        pad = 6
        sheet = _Im2.new("RGB", (2 * MW + 3 * pad, MH + 2 * pad + 18), (20, 20, 20))
        dr = _Dr2.Draw(sheet)
        dr.text((pad, 2), f"{out_path.stem}: grey=mask  red=body outside mask  "
                          f"green=overlap  blue=scene-occluded(ignored)   "
                          f"left=before  right=after", fill=(0, 230, 0))
        sheet.paste(_ov(mask_ctx["sil0"], mask_ctx["w0"]), (pad, 18 + pad))
        sheet.paste(_ov(sil1_m, w1_m), (2 * pad + MW, 18 + pad))
        mpng = out_path.with_name(out_path.stem + "_mask.png")
        sheet.save(mpng)
        print(f"[opt-frame] mask overlay {mpng}")

    # ── Save single-frame result ────────────────────────────────────────────
    verts_np = verts_final.cpu().numpy().astype(np.float32)[None]   # (1, V, 3)
    # The exact support surface the contact term used, per part, so a render can
    # show WHICH scene faces the palms/soles were pulled onto.
    csurf_pts, csurf_code, csurf_names = [], [], []
    for _v, sup_pts, _dr, js in contact_specs:
        name = "+".join(js)
        p = sup_pts.detach().cpu().numpy().astype(np.float32)
        csurf_pts.append(p)
        csurf_code.append(np.full(len(p), len(csurf_names), np.int32))
        csurf_names.append(name)
    csurf_pts = (np.concatenate(csurf_pts) if csurf_pts
                 else np.zeros((0, 3), np.float32))
    csurf_code = (np.concatenate(csurf_code) if csurf_code
                  else np.zeros((0,), np.int32))
    np.savez_compressed(
        out_path,
        verts_world=verts_np,
        faces=faces,
        contact_surf_pts=csurf_pts,
        contact_surf_code=csurf_code,
        contact_surf_names=np.array(csurf_names, dtype=object),
        scene_mesh_path=np.array(scene_mesh_path),
        **({'scene_sdf_path':np.array(str(scene_sdf.path)),'scene_sdf_sha256':np.array(scene_sdf.info['sha256'])} if scene_sdf is not None else {}),
        **({'scene_bundle_path':np.asarray(str(bundle_path.resolve())),
            'scene_base_mesh_path':np.asarray(scene_bundle['base_scan_path'])} if scene_bundle else {}),
        body_pose=body_pose_var.detach().cpu().numpy().astype(np.float32),
        betas=data["betas"][f:f + 1],
        global_orient=(global_orient_var.detach() if args.free_global_orient
                       else global_orient).cpu().numpy().astype(np.float32),
        transl=transl_var.detach().cpu().numpy().astype(np.float32),
        scale=np.array(float(scale_var.detach()), np.float32),
        T_cam2world=np.asarray(data["T_cam2world"], np.float32),
        frame_index=np.array(f),
        pose_reg_reference=pose_reg_reference.detach().cpu().numpy(),
        pose_reg_reference_source=np.array(str(args.pose_reg_reference_npz) if args.pose_reg_reference_npz else 'input frame'),
        pose_reg_joint_names=np.asarray(SMPLX_BODY_JOINTS),
        pose_reg_joint_weights=np.asarray(joint_weights, np.float32),
        pose_reg_strength=np.array(args.reg_weight),
        pose_reg_metric=np.array(args.pose_reg_metric),
        **{k:v.detach().cpu().numpy() for k,v in fixed_native.items()},
    )
    print(f"[opt-frame] wrote {out_path}")
    if rigid_report is not None:
        # Preserve the discrete-search placement separately from the selected
        # best placement after local polish. Both are native SMPL-X parameters.
        with np.load(out_path,allow_pickle=True) as saved:seed_data=dict(saved)
        with torch.no_grad():
            seed=transl.new_tensor((rigid_report['search_best'] or rigid_report['selected'])['parameters'])   # no feasible proposal -> input kept
            sg,st=compose_root(global_orient,transl,R_w,seed)
            seed_data.update(global_orient=sg.cpu().numpy(),transl=st.cpu().numpy(),
                             verts_world=forward_world(body_pose,sg,st).cpu().numpy()[None])
        np.savez_compressed(out_path.with_suffix('.rigid_seed.npz'),**seed_data)

    if not args.no_ply:
        import trimesh as tm
        body = tm.Trimesh(vertices=verts_np[0], faces=faces, process=False)
        combined = tm.util.concatenate([scene_mesh, body])
        ply = out_path.with_suffix(".ply")
        combined.export(ply)
        print(f"[opt-frame] ply  {ply}")



if __name__ == "__main__":
    main()
