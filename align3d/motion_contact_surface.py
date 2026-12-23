"""Shared back/gluteal surface constraints for motion refinement and scoring.

Only supplied world targets are used. Within an episode the nearest recorded
target is held (ties use the earlier frame); no target is inferred from a fitted
body patch or from the scan. Moving contacts need a supplied target each frame.
Source records remain intact, including target disks and evidence.
"""
import copy
import json
from pathlib import Path
import numpy as np
import body_contact_surface as surface

VERSION = 'motion_contact_surface_v1'


def chain_records(chain):
    return [(int(p.parent.name[3:]), c, str(p.resolve()))
            for p in sorted((Path(chain) / 'abc').glob('vf_*/contacts.json'))
            for c in json.loads(p.read_text()).get('contacts', [])]


def case_records(case):
    if getattr(case, 'chain', None) is not None:
        return chain_records(case.chain)
    return [(f - 1, c, str(case.contacts_json(f).resolve()))
            for f in case.kf_draft
            for c in json.loads(case.contacts_json(f).read_text()).get('contacts', [])]


def feature(c):
    return c.get('body_part') or c.get('feature')


def target(c):
    p = c.get('target_position_world')
    return c.get('target_world') if p is None else p


def matches(c, episode):
    if feature(c) != episode.get('feature'): return False
    sid = c.get('surface_id')
    if sid != episode.get('surface_id'): return False
    eid = c.get('episode_id') or (c.get('motion_relation') or {}).get('episode_id')
    return not eid or eid == episode.get('id')


class MotionContactSurfaces:
    """Compile once; batch identical source constraints across their frames."""
    def __init__(self, decisions, records, nframes, moving_surfaces=()):
        self.groups = []; self.unresolved = []; self.episodes = []
        self.nframes = nframes
        # Full ABC contacts take precedence over lightweight audit copies at the
        # same frame. Audit records cover explicit per-frame moving targets too.
        sources = list(records)
        for fr in decisions.get('frames', []):
            vf = int(fr['video_frame'])
            for c in fr.get('contacts', []):
                if not any(f == vf and feature(r) == feature(c) and
                           r.get('surface_id') == c.get('surface_id') and
                           r.get('episode_id') == c.get('episode_id') for f, r, _ in sources):
                    sources.append((vf, c, 'contact_decisions.frames'))
        for ei, e in enumerate(decisions.get('contact_episodes', [])):
            if not surface.enabled(e): continue
            a, b = max(0, int(e['active_interval'][0])), min(nframes-1, int(e['active_interval'][1]))
            if a > b: continue
            self.episodes.append((ei, e, a, b))
            candidates = [(f, c, path) for f, c, path in sources
                          if a <= f <= b and matches(c, e) and target(c) is not None]
            moving = (e.get('continuity') == 'moving' or e.get('surface_id') in moving_surfaces or
                      any((c.get('motion_relation') or {}).get('video',
                          (c.get('motion_relation') or {}).get('authored')) == 'moving' for _, c, _ in candidates))
            assigned = {}
            for f in range(a, b+1):
                eligible = [i for i, (k, _, _) in enumerate(candidates) if not moving or k == f]
                if not eligible:
                    self.unresolved.append(dict(episode_index=ei, episode_id=e.get('id'), feature=e['feature'], frame=f,
                        reason='Moving surface requires an explicit frame-world target' if moving else 'No matching supplied target in episode'))
                    continue
                idx = min(eligible, key=lambda i: (abs(candidates[i][0]-f), candidates[i][0]))
                assigned.setdefault(idx, []).append(f)
            for idx, frames in assigned.items():
                k, original, path = candidates[idx]; c = copy.deepcopy(original)
                c['body_part'] = feature(c); c['target_position_world'] = copy.deepcopy(target(c))
                t = np.asarray(c['target_position_world'], dtype=float)
                if t.shape != (3,) or not np.isfinite(t).all(): raise ValueError('Invalid surface contact target')
                note = None
                normal = (c.get('surface_normal') or {}).get('world')
                if c.get('allowed_surface_region') and normal is None:
                    c['allowed_surface_region'] = None
                    note = 'Missing supplied surface normal: retain original point constraint'
                # Fail malformed explicit disks locally rather than silently widen targets.
                if c.get('allowed_surface_region'):
                    from contact_target_region import ContactTargetRegion
                    ContactTargetRegion(c, 'cpu')
                self.groups.append(dict(episode_index=ei, episode_id=e.get('id'), feature=e['feature'],
                    frames=frames, source_frame=k, source_path=path, record=c,
                    source_record=copy.deepcopy(original), fallback_reason=note))

    def distances(self, vertices):
        import torch
        values = [surface.query(vertices[g['frames']], g['record'])['distance'] for g in self.groups]
        return torch.cat(values) if values else vertices.new_empty(0)

    def labels(self):
        return [(g['feature'], f) for g in self.groups for f in g['frames']]

    def report(self, vertices):
        import torch
        rows = []
        def array(x): return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        with torch.no_grad():
            for g in self.groups:
                q = surface.query(vertices[g['frames']], g['record'])
                rows.append(dict(g, region_error_cm=(array(q['distance'])*100).tolist(),
                    original_point_error_cm=(array(q['original_point_error'])*100).tolist(),
                    selected_skin_points_world=array(q['point']).tolist(), selected_faces=array(q['face']).tolist(),
                    target_region_method=q['target_region_method']))
        return dict(version=VERSION, surface_version=surface.VERSION, mapping=str(surface.MAPPING),
            target_policy='Nearest supplied target within the same episode/surface; ties use earlier frame; no body-derived retargeting',
            groups=rows, unresolved=self.unresolved)

    def contact_score(self, vertices, tolerance_cm):
        report = self.report(vertices); per = []; distances = []; ok = total = 0
        for ei, e, a, b in self.episodes:
            by_frame = {f: d for g in report['groups'] if g['episode_index'] == ei
                        for f, d in zip(g['frames'], g['region_error_cm'])}
            valid = [by_frame.get(f) for f in range(a, b+1)]
            inc = [v is not None and v <= tolerance_cm for v in valid]
            ok += sum(inc); total += len(inc); distances += [v for v in valid if v is not None]
            det = []; start = None
            for i, yes in enumerate(inc + [True]):
                if not yes and start is None: start = i
                if yes and start is not None: det.append([a+start+1, a+i]); start = None
            per.append(dict(feature=e['feature'], surface=e.get('surface_id'), episode_id=e.get('id'),
                interval=[a+1, b+1], in_contact_pct=round(100*sum(inc)/len(inc), 1),
                detached_frames=det, unresolved_frames=[a+i+1 for i,v in enumerate(valid) if v is None],
                max_gap_cm=max(by_frame.values(), default=None), measure='body_surface_to_supplied_target_region'))
        return ok, total, distances, per, report
