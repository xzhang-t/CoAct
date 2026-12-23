"""Shared cross-body scope; standard-library only, no case-specific exclusions."""
from itertools import combinations

VERSION = 'cross_body_v1'
REGIONS = ('torso', 'left_arm', 'right_arm', 'left_leg', 'right_leg')
PAIRS = ['@'+a+':@'+b for a,b in combinations(REGIONS,2)]


def options(config):
    """NativeSelfCollision keyword arguments from the single ABC configuration."""
    c=config['self_collision']
    return dict(policy=c['policy'],tolerance=c['tolerance_m'],depth_scale=c['depth_scale_m'],peak_scale=c['peak_scale'])


# a SELF contact (a body part resting on the person's own body, contact record 'target_body_feature', e.g. left_calf on right_knee_surface)
# makes the two regions it joins touch by design, so that region pair is exempt from the cross-body overlap penalty (A/B/C) and gate
# (pose_metric). Generic: any self contact, any regions.
LEG_WORDS = ('sole', 'heel', 'instep', 'toe', 'foot', 'ankle', 'achilles', 'calf', 'shin', 'knee', 'thigh', 'leg')
ARM_WORDS = ('palm', 'hand', 'finger', 'index', 'thumb', 'wrist', 'forearm', 'elbow', 'arm')


def region(feature):
    """Cross-body region of a registry body part (left_/right_ legs and arms; everything else is torso)."""
    f = str(feature or '')
    for side in ('left', 'right'):
        if f.startswith(side + '_'):
            if any(w in f for w in LEG_WORDS): return side + '_leg'
            if any(w in f for w in ARM_WORDS): return side + '_arm'
    return 'torso'


def exempt_pairs(contacts):
    """Region pairs joined by a self contact, in PAIRS spelling ('@a:@b')."""
    out = set()
    for c in contacts or []:
        partner = c.get('target_body_feature')
        if not partner: continue
        a, b = region(c.get('body_part') or c.get('feature')), region(partner)
        if a != b: out |= {f'@{x}:@{y}' for x, y in ((a, b), (b, a)) if f'@{x}:@{y}' in PAIRS}
    return sorted(out)


def exempt_report_pair(name, exempt):
    """True when a metrics pair name ('left_leg->right_leg') is one of the exempt region pairs."""
    a, _, b = str(name).partition('->')
    return f'@{a}:@{b}' in exempt or f'@{b}:@{a}' in exempt


def pairs_for(contacts):
    """PAIRS without the region pairs a self contact joins."""
    ex = set(exempt_pairs(contacts)); return [p for p in PAIRS if p not in ex]
