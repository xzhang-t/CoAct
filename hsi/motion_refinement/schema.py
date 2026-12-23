"""Validated numerical interface between Astra proposals and the pose solver."""
import copy
import json
import math
from pathlib import Path

POINTS = ('pelvis', 'left_palm', 'right_palm', 'left_sole', 'right_sole')
KINDS = {'point', 'direction', 'normal', 'separation', 'contact'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def vector(x, length=3):
    require(isinstance(x, list) and len(x) == length and all(type(v) in (int, float) and math.isfinite(v) for v in x), f'Expected finite vector of length {length}')


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')




def constraint(c, case):
    require(c.get('kind') in KINDS, 'Unknown constraint kind')
    require(c.get('id') and c.get('reason'), 'Constraints need id and reason')
    require(type(c.get('level', 0)) is int and 0 <= c.get('level', 0) <= 3, 'Invalid level')
    require(math.isfinite(c.get('weight', 1)) and 0 < c.get('weight', 1) <= 100, 'weight must be in (0,100]')
    require(math.isfinite(c.get('tolerance', .02)) and c.get('tolerance', .02) > 0, 'Positive tolerance required')
    kind = c['kind']
    for key in ({'direction': ['start', 'end'], 'separation': ['a', 'b']}.get(kind, ['feature'])):
        require(isinstance(c.get(key), str) and c[key], f'Missing feature {key}')
    if kind in {'point', 'direction', 'normal'}:
        vector(c['target'])
        if kind != 'point':
            require(sum(v*v for v in c['target']) > 1e-10, 'Zero orientation vector')
    if kind == 'separation':
        vector(c['axis']); require(sum(v*v for v in c['axis']) > 1e-10, 'Zero separation axis')
        require(math.isfinite(c['minimum']), 'Invalid separation distance')
    if kind == 'contact':
        require(c['surface'] in case.get('surfaces', {}), 'Contact surface is not grounded in this case')


def validate_case(case):
    require(case.get('version') == 'motion_refinement_v1', 'Wrong case version')
    require(case.get('frames'), 'At least one keyframe required')
    require(case.get('fps', 30) > 0, 'Invalid fps')
    ids = [f['frame'] for f in case['frames']]
    require(ids == sorted(set(ids)), 'Frame IDs must be unique and increasing')
    for surface in case.get('surfaces', {}).values():
        require(surface.get('kind') in {'plane', 'triangles'}, 'Surface must be a measured plane or triangles')
        require(surface.get('source'), 'Surface provenance required')
        if surface['kind'] == 'plane':
            vector(surface['origin']); vector(surface['normal'])
            require(sum(x*x for x in surface['normal']) > 1e-10, 'Zero plane normal')
            require(surface.get('extent') == 'infinite', 'Use triangles for a bounded surface')
        else:
            require(surface['triangles'], 'Empty triangles')
            for tri in surface['triangles']:
                require(len(tri) == 3, 'Invalid triangle')
                for p in tri: vector(p)
    for frame in case['frames']:
        require(frame.get('phase'), 'Frame phase required')
        require(set(frame['targets']) == set(POINTS), 'Exactly five initial targets required')
        for value in frame['targets'].values(): vector(value)
        for c in frame.get('checks', []): constraint(c, case)
        options = frame.get('contact_hypotheses', [])
        require(len({o['id'] for o in options}) == len(options), 'Duplicate hypothesis')
        for option in options:
            require(option.get('constraints'), 'Contact hypothesis has no constraints')
            for c in option['constraints']: constraint(c, case)
    return case


def baseline(case):
    return {'id': 'draft', 'level': 0, 'rationale': 'Unmodified current-run draft targets',
            'frames': [{'frame': f['frame'], 'targets': copy.deepcopy(f['targets']),
                        'constraints': [], 'contact_hypothesis': f.get('initial_contact_hypothesis',
                            f.get('contact_hypotheses', [{}])[0].get('id') if f.get('contact_hypotheses') else None)}
                       for f in case['frames']]}




def active_constraints(original, proposed, level, include_extras=True):
    constraints = list(original.get('checks', []))
    for option in original.get('contact_hypotheses', []):
        if option['id'] == proposed.get('contact_hypothesis'):
            constraints += option['constraints']
    if include_extras:
        constraints += proposed['constraints']
    return [c for c in constraints if c.get('level', 0) <= level]
