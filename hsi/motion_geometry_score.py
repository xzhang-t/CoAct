"""Shared motion GEO aggregation; geometry measurement stays in Scorer.

Depth inputs are effective centimetres BEFORE the artificial crossing floor.
Each anatomical group and frame receives equal weight by default.
"""
import json
from pathlib import Path
import numpy as np

VERSION = 'weighted_depth_crossing_v1'


def settings():
    geo = json.loads(Path(__file__).with_name('abc_config.json').read_text())['metric']['geo']
    return dict(geo['weighted_penetration'], tolerance_cm=float(geo['deep_cm']))


def weighted_penetration(depth_cm, crossings, groups, config=None):
    cfg = dict(settings() if config is None else config)
    groups = list(groups); depth = np.asarray(depth_cm, dtype=float)
    if depth.ndim != 2 or depth.shape[1] != len(groups) or not len(depth):
        raise ValueError('Expected nonempty [frames, groups] depth array')
    if len(set(groups)) != len(groups) or len(crossings) != len(depth):
        raise ValueError('Crossing frames and unique depth groups must match')
    if not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError('Depth must be finite and nonnegative')
    tol, full = float(cfg['tolerance_cm']), float(cfg['full_depth_cm'])
    weights = np.array([cfg['depth_weight'], cfg['crossing_weight']], dtype=float)
    if not np.isfinite([tol, full, *weights]).all() or tol < 0 or full <= tol or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Invalid weighted penetration settings')
    weights /= weights.sum()
    severity = np.clip((depth - tol) / (full - tol), 0., 1.)
    crossing = np.zeros_like(depth)
    for frame, rows in enumerate(crossings):
        for row in rows:
            # Multiple bone intersections in one group are one group event.
            if row['limb'] not in groups:
                raise ValueError(f"Unknown crossing group: {row['limb']}")
            crossing[frame, groups.index(row['limb'])] = 1.
    combined = weights[0] * severity + weights[1] * crossing
    rate = float(combined.mean())
    return dict(version=VERSION, settings=cfg, frame_index_base=0, groups=groups,
        normalized_weights=dict(depth=float(weights[0]), crossing=float(weights[1])),
        depth_severity_rate=float(severity.mean()), crossing_group_frame_rate=float(crossing.mean()),
        weighted_penetration_rate=rate, weighted_penetration_pct=100 * rate,
        collision_points=50 * (1 - rate),
        per_group={g: dict(depth_severity_rate=float(severity[:, i].mean()),
            crossing_rate=float(crossing[:, i].mean()), weighted_penetration_rate=float(combined[:, i].mean()))
            for i, g in enumerate(groups)},
        per_frame=combined.mean(axis=1).tolist(),
        definition='Mean over frames and anatomical groups of weighted clipped excess depth and binary crossing; not a penetrating-vertex or volume fraction.')


def base_geo(report, contact_pct):
    if not np.isfinite(contact_pct) or not 0 <= contact_pct <= 100:
        raise ValueError('Contact percentage must be finite and within [0, 100]')
    return round(report['collision_points'] + contact_pct / 2, 1)
