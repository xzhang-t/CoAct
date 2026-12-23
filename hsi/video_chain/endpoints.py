"""Required video endpoints, independent of flexible draft-to-video matching."""


def endpoint_frames(count):
    if count < 1:
        raise ValueError('Video must contain at least one frame')
    return sorted({0, count - 1})


def require_endpoints(frames, count, shifted=None):
    """shifted = {endpoint video frame: keyframe video frame} recorded by the keyframe selector when an airborne
    endpoint was moved to the nearest contact frame. That keyframe stands in for the endpoint only if it is still
    the first / last selected keyframe; the motion fit holds the first / last correction to the clip ends anyway."""
    frames = set(frames); missing = set(endpoint_frames(count)) - frames
    for e in sorted(missing):
        g = (shifted or {}).get(e)
        if g is not None and g in frames and (g == min(frames) if e == 0 else g == max(frames)): missing.discard(e)
    if missing:
        raise ValueError(f'Missing required video endpoints: {sorted(missing)}; resume local endpoint work')




