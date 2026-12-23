"""Differentiable, input-relative protections shared by all motion refines."""

VERSION = 'part_relative_refine_v1'
GROUPS = ('right_leg', 'left_leg', 'right_arm', 'left_arm', 'trunk')










def crossing_inventory(segments):
    return {(int(f), c['limb'], c['bone']) for c in segments for f in c['hit_frames']}


def crossing_weights(segment, baseline, multiplier):
    """Classify exact hits; halo/gap frames inherit the nearest actual hit(s)."""
    hits = segment['hit_frames']; out = []
    for f, w in segment['frames']:
        distance = min(abs(f-h) for h in hits)
        new = any((h, segment['limb'], segment['bone']) not in baseline
                  for h in hits if abs(f-h) == distance)
        out.append(w * (multiplier if new else 1.))
    return out
