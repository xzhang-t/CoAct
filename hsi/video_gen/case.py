"""One hypothesis folder = one video case. Resolves the optimized (Stage C) keyframe renders
that are the Ref2VA references, plus the per-frame motion context the prompt author needs.
Everything video-related is written to <hypothesis>/video_gen/, next to the npz and renders."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def load_case(h):
    h = Path(h).resolve();cfg = read(h/'run_config.json')
    review = read(h/'draft_review_selection.json')
    # keyframe_selection_v2.json = current deduplicated subset when the fit kept extra frames.
    frames = (read(h/'keyframe_selection_v2.json') or review)['selected_frames']
    events = {e['frame']: e for e in review['events']}
    plan = read(h/'planner'/'interaction_plan.json');phases = {p['id']: p for p in plan['phases']}
    renders = h/'keyframe_renders'/'optimized'
    refs = [renders/f'frame_{f:04d}__reference.png' for f in frames]
    missing = [str(p) for p in refs if not p.exists()]
    if missing:
        raise FileNotFoundError(f'optimized renders missing (run render_optimized first): {missing}')
    pictures = []
    for i, f in enumerate(frames):
        e = events[f];ph = phases.get(e['phase_id'], {})
        pictures.append(dict(picture=i+1, frame=f, time_s=round((f-1)/cfg['fps'], 2), phase_id=e['phase_id'],
                             phase_name=ph.get('name', ''), phase_goal=ph.get('goal', ''), posture=ph.get('posture', ''),
                             draft_action=e.get('action', ''), active_contacts=e.get('active_contact_ids', []),
                             reference=str(refs[i])))
    # Decor painted out of the references (render_optimized.py): the photo would reintroduce it in the prompt, so the author sees the first
    # cleaned reference render instead.
    photo = refs[0] if (renders/'decor_masked.json').exists() else ROOT/cfg['original_image']
    return dict(folder=str(h), example=cfg['example'], fps=cfg['fps'], draft_frames=cfg['draft_frames'],
                original_image=str(photo), action=plan.get('action_summary', ''),
                camera=str(renders/'camera.json'), pictures=pictures)
