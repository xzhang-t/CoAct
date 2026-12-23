"""Bind keyframe images to the selected pose, including workspace repairs."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def overrides_for(run, key, hypothesis, project=None):
    paths = [Path(project)] if project else [
        Path(run) / 'director_ws' / k / 'project.json'
        for k in dict.fromkeys((key, re.sub(r'_(view(_r\d+)?|refcam)$', '', key)))
    ]
    for path in paths:
        if not path.exists():
            if project:
                raise FileNotFoundError(f'Explicit render project missing: {path}')
            continue
        state = json.loads(path.read_text())
        base = re.sub(r'_(view(_r\d+)?|refcam)$', '', key)
        if state.get('key') not in (key, base):
            raise ValueError(f'Render project key mismatch: {path}')
        result = {int(f): Path(p) for f, p in
                  ((state.get('auto_repairs') or {}).get(hypothesis) or {}).items()}
        for frame, source in result.items():
            if not source.is_file():
                raise FileNotFoundError(f'Selected render pose kf{frame} missing: {source}')
        return result
    return {}


def pose_vertices(optimization, frame, overrides):
    opt = Path(optimization)
    source = overrides.get(int(frame), opt / f'kf_{int(frame):04d}' / 'optimized.npz')
    if int(frame) in overrides or source.exists():
        with np.load(source, allow_pickle=True) as data:
            return data['verts_world'].reshape(-1, 3).astype(np.float32)
    with np.load(opt / 'optimized_keyframes.npz', allow_pickle=True) as data:
        index = list(map(int, data['draft_frames'])).index(int(frame))
        return data['verts_world'][index].reshape(-1, 3).astype(np.float32)


def vertices_hash(vertices):
    return hashlib.sha256(np.asarray(vertices, dtype='<f4').reshape(-1, 3).tobytes()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_status(hyp_dir, optimization, frame, overrides):
    """Missing provenance is unresolved; never certify a partial/stale render."""
    folder = Path(hyp_dir) / 'keyframe_renders' / 'optimized'
    try:
        expected = vertices_hash(pose_vertices(optimization, frame, overrides))
        manifest = folder / 'pose_sources.json'
        if not manifest.exists():
            return 'unverified'
        row = json.loads(manifest.read_text()).get(str(int(frame)))
        if not row:
            return 'unverified'
        image = folder / f'frame_{int(frame):04d}__reference.png'
        if row['vertices_sha256'] != expected or row['image_sha256'] != file_hash(image):
            return 'stale'
        return 'current'
    except (OSError, ValueError, KeyError, IndexError):
        return 'unverified'
