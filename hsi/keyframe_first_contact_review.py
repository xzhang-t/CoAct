"""Keyframe-first video contact review. One batch check; only unmatched frames escalate.

The review is evidence, separate from operational target selection. No optimization.
Legacy audits without review_mode retain their original path.
"""
import copy

MODE = 'keyframe_first_v1'
DECISIONS = {'keep', 'retime', 'relocate', 'replace', 'remove', 'unresolved'}
























def complete_reference_bank(matching, available_frames):
    """Expose rendered draft keyframes omitted by the video-input cap.

    A missing numerical match gets a temporal proposal between existing matches,
    explicitly LOW confidence. Only the visual check can establish compatibility.
    The existing calibrated transforms and match records are never modified.
    """
    import bisect
    result=copy.deepcopy(matching);old=sorted(result['keyframes'],key=lambda x:x['keyframe'])
    keys=[x['keyframe'] for x in old];known=set(keys)
    if not old:return result
    for kf in sorted(set(available_frames)-known):
        right=bisect.bisect_left(keys,kf);a=old[max(0,right-1)];b=old[min(right,len(old)-1)]
        t=0 if a['keyframe']==b['keyframe'] else (kf-a['keyframe'])/(b['keyframe']-a['keyframe'])
        vf=round(a['video_frame']+(b['video_frame']-a['video_frame'])*t)
        result['keyframes'].append(dict(keyframe=kf,video_frame=max(0,min(result['n_video_frames']-1,vf)),low_confidence=True,
            candidate_source='Temporal proposal from neighbouring saved matches; not a similarity measurement',
            reference_only=True))
    result['keyframes'].sort(key=lambda x:x['keyframe'])
    return result


