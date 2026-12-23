"""Pose tools: one registry (name, description, JSON input schema) + a dispatcher that runs each tool in its own environment as a
subprocess. Used by director.tools; from a shell:
  python -m motion_tools.call --session WS/session.json TOOL '{"source": {"keyframe": 46}}'
session.json = {"stage_dir", "workspace", "kf_override": {frame: npz}, "kf_contacts": {frame: json}}. Every call gets its own folder
WS/calls/NNN_TOOL/ (request.json, logs, outputs, result.json); outputs are referenced by path in later calls.
"""
import hsi_paths
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SOURCE = {'type': 'object', 'description': 'A pose. One of {"keyframe": f} (current draft keyframe f, incl. overrides), {"draft": f} (procedural draft at '
          'frame f), {"motion": npz, "frame": f} (frame f of a motion), {"pose": npz} (a pose written by an earlier call; add "frame" if it has none). Frames are draft frames, 1-based.'}
CONTACT_EDITS = {
    'contacts': {'type': 'string', 'description': 'contacts.json to use instead of the draft contacts at this frame'},
    'drop_contacts': {'type': 'array', 'items': {'type': 'string'}, 'description': 'body parts whose contact is removed for this call'},
    'contact_revisions': {'type': 'array', 'items': {'type': 'object', 'properties': {'body_part': {'type': 'string'}, 'new_target_world': {'type': 'array', 'items': {'type': 'number'}},
                          'reason': {'type': 'string'}}, 'required': ['body_part', 'new_target_world', 'reason']}, 'description': 'move contact targets (scene coordinates, Z-up, m)'}}

SPECS = {
    'score_poses': dict(env='gvhmr', description=(
        'Score candidate poses of ONE frame with the shared four-dimensional standard: penetration, contact, VPoser deviation, VLM. '
        'Returns raw measurements, four 0-100 scores, the configured weighted mean and separate existing physical failures. '
        'One batch visual-model call for uncached poses; repeated identical inputs reuse scores. No pose edits, optimization or redraft. '
        'vlm=false returns numerical dimensions only with overall=null, never a fabricated passing score.'),
        schema={'type':'object','properties':{'candidates':{'type':'array','minItems':1,'items':{'type':'object','properties':{
            'id':{'type':'string'},'source':SOURCE,'contacts':{'type':'string'}},'required':['id','source']}},
            'vlm':{'type':'boolean','default':True}},'required':['candidates']}),
    'diagnose_pose': dict(env='gvhmr', description=(
        'Diagnose one pose against the scene and its contacts: scan points inside the body per body part (catches thin-shell penetration the SDF misses), '
        'scene-SDF depth per part, feet below the floor, contact error per contact (cm), head/trunk pitch, VPoser projection deviation, and the keyframe gate '
        'failures. Contacts default to the draft contacts active at the frame. render=true also returns an evidence sheet (case camera, 3 orbit views, top, '
        'close-up of the deepest penetration; red = scan points inside the body).'),
        schema={'type': 'object', 'properties': {'source': SOURCE, 'render': {'type': 'boolean', 'default': False}, **CONTACT_EDITS}, 'required': ['source']}),
    'vposer_fit': dict(env='gvhmr', description=(
        'VPoser naturalization of a pose with optional fixed joints: the five-point latent fit (pelvis, palms, soles measured on the input pose; weights 5/1/1/1/1) '
        'with direct solver output by default, including its fixed hand/face/shape values. Never copy draft fingers back. '
        'Explicit keep_root=true or keep_joints restore only the requested root/body rotations AFTER fitting; '
        'these composites need the same scoring as the pure fit. Start with no keeps. Returns numerical source-to-fit contact/penetration regressions '
        'without VLM. Only substantial regressions prompt Director to consider a minimal justified keep list; small changes are accepted. '
        'reuse_fit is a saved original fit NPZ: compose fixed joints without repeating latent optimization. Use its original source pose. '
        'Modified position guides are not evidence that input rotations are correct. Both wrists retain the fitted rotations. '
        'keep_joints does not imply freezing A/B/C. keep_joints: SMPL-X body joint names or groups '
        '@left_leg @right_leg @left_arm @right_arm @spine @head.'),
        schema={'type': 'object', 'properties': {'source': SOURCE, 'keep_joints': {'type': 'array', 'items': {'type': 'string'}, 'default': []}, 'keep_root': {'type': 'boolean', 'default': False}, 'reuse_fit': {'type':'string', 'description':'Same-run saved original five-target fit NPZ; avoids another latent optimization'},
                                                 **CONTACT_EDITS}, 'required': ['source']}),
    'abc_optimize': dict(env='gvhmr', description=(
        'Pose optimization for contact + collision, the draft keyframe A/B/C replayed from the nearest draft keyframe\'s own commands: A = collision-first rigid '
        'move (scene SDF + scan-in-body, <= 10 cm / 10 deg); B = contact position/orientation with collision, freeze_joints kept fixed, optional w_pen '
        f'(25-400, default 50), support_root_shift_m (0-0.15: lets the root slide toward support contacts), w_scene_in_body (0-1000: thin-shell penalty); '
        'Back and gluteal use the global native skin-surface mapping: any point within the assigned anatomical region may contact the unchanged target. '
        'A/B/C, verification and score_poses share this definition. '
        'B and C also use weak cross-body self collision, including both thighs (leg regions) versus torso, and different limbs; excluding within-limb pairs. '
        'Up to 2 cm overlap is unpenalized; optional w_self (0-0.05, default 0.01) searches only this soft loss weight. '
        'For a fixed-fit candidate, pass its actual vposer_fit report.keep_joints as preserve_joints (soft, preserve_weight 0-1000, default 600) or freeze_joints (hard). '
        'Soft preservation uses original B-input local rotations through both B and C; C cannot replace them with projected rotations. '
        'Other joints retain their existing weights. These options are explicit, never inferred from modified_joints. '
        'Use the standard fixed-root B/C policy; the free_root experiment is retired. Do not search root freedom. '
        'C = VPoser naturalization of B. Contacts default to the draft contacts at the frame and can be edited. Works for any frame (e.g. to build a '
        'collision-free pose for a new motion constraint). Returns every stage\'s pose and diagnosis; "pose" is the last stage.'),
        schema={'type': 'object', 'properties': {'source': SOURCE, 'stages': {'type': 'string', 'enum': ['A', 'AB', 'ABC', 'BC', 'B'], 'default': 'ABC'},
                                                 'freeze_joints': {'type': 'array', 'items': {'type': 'string'}}, 'w_pen': {'type': 'number'},
                                                 'preserve_joints': {'type':'array','items':{'type':'string'},'description':'Explicit named body joints to preserve softly through B/C; original B-input rotations are the reference'},
                                                 'preserve_weight': {'type':'number','minimum':0,'maximum':1000,'default':600,'description':'Per-joint pose-preservation multiplier, not a learning rate or hard freeze'},
                                                 'support_root_shift_m': {'type': 'number'}, 'w_scene_in_body': {'type': 'number'}, 'w_self': {'type':'number','minimum':0,'maximum':0.05}, **CONTACT_EDITS}, 'required': ['source']}),
}


def make_session(stage_dir, workspace, prompt=None, kf_override=None, kf_contacts=None):
    """session.json for a case (light: motion_score.common only)."""
    sys.path.insert(0, str(ROOT / 'hsi')); from motion_score.common import KCase
    kc = KCase(stage_dir, {int(k): v for k, v in (kf_override or {}).items()}, {int(k): v for k, v in (kf_contacts or {}).items()})
    s = dict(stage_dir=str(kc.stage), workspace=str(Path(workspace).resolve()), prompt=prompt, prompt_source="explicit" if prompt else "hypothesis_phase_descriptions", fps=kc.fps, scene_mesh=kc.scene_mesh,
             kf_override={str(k): str(v) for k, v in kc.kf_override.items()}, kf_contacts={str(k): str(v) for k, v in kc.kf_contacts.items()}, case=kc.summary())
    Path(workspace).mkdir(parents=True, exist_ok=True); (Path(workspace) / 'session.json').write_text(json.dumps(s, indent=1)); return s


class Caller:
    def __init__(self, session):
        self.s = json.loads(Path(session).read_text()) if not isinstance(session, dict) else session
        self.ws = Path(self.s['workspace']); (self.ws / 'calls').mkdir(parents=True, exist_ok=True)

    def env(self, name):
        e = dict(os.environ, HF_HOME=hsi_paths.HF_HOME, PYTHONDONTWRITEBYTECODE='1', PYOPENGL_PLATFORM='egl')
        st = Path(self.s['stage_dir'])
        e['PYTHONPATH'] = os.pathsep.join(map(str, [ROOT / 'align3d', st / 'optimization/source_snapshot', hsi_paths.HUMAN_BODY_PRIOR, ROOT / 'hsi', ROOT]))
        return e

    def run(self, env, args, log, cwd=None):
        import time
        started=time.time()
        with open(log, 'a') as f:
            r = subprocess.run([hsi_paths.python(env), *args], env=self.env(env), cwd=cwd or ROOT / 'hsi', stdout=f, stderr=subprocess.STDOUT)
        with Path(str(log)+'.execution.jsonl').open('a') as f:
            f.write(json.dumps(dict(command=[hsi_paths.python(env), *args], environment=env,started_at=started,
                finished_at=time.time(),seconds=round(time.time()-started,3),returncode=r.returncode))+'\n')
        if r.returncode: raise RuntimeError(f'{args[:3]} failed (exit {r.returncode}); tail of {log}:\n' + ''.join(Path(log).read_text().splitlines(True)[-25:]))

    def ops(self, tool, args, d):
        d.mkdir(parents=True, exist_ok=True)
        req = dict(stage_dir=self.s['stage_dir'], out=str(d), kf_override=self.s.get('kf_override') or {}, kf_contacts=self.s.get('kf_contacts') or {}, args=args)
        (d / 'ops_request.json').write_text(json.dumps(req, indent=1)); self.run('gvhmr', ['-m', 'motion_tools.ops', tool, str(d / 'ops_request.json')], d / f'{tool}.log')
        return json.loads((d / 'result.json').read_text())

    def __call__(self, tool, args):
        if tool not in SPECS: raise ValueError(f'unknown tool {tool}; tools: {list(SPECS)}')
        n = len(list((self.ws / 'calls').iterdir())) + 1
        while True:
            d = self.ws / 'calls' / f'{n:03d}_{tool}'
            try:d.mkdir(parents=True);break
            except FileExistsError:n+=1
        (d / 'request.json').write_text(json.dumps(dict(tool=tool, args=args), indent=1))
        try: res = getattr(self, 'do_' + tool, None)(args, d) if hasattr(self, 'do_' + tool) else self.ops(tool, args, d)
        except Exception as e: res = dict(error=str(e))
        res['call_dir'] = str(d); (d / 'result.json').write_text(json.dumps(res, indent=1, default=float)); return res

    def render(self, poses, d):
        cmd = [str(ROOT / 'hsi/keyframe_repair/render.py'), '--scene', self.s['scene_mesh'], '--camera', str(Path(self.s['stage_dir']) / 'optimization/camera.json'), '--out', str(d)]
        for k, v in poses.items(): cmd += ['--pose', f'{k}={v}']
        self.run('agent', cmd, d / 'render.log'); return [str(d / f'{k}_sheet.png') for k in poses]

    def do_diagnose_pose(self, a, d):
        res = self.ops('diagnose_pose', {k: v for k, v in a.items() if k != 'render'}, d)
        if a.get('render'): res['images'] = self.render({'pose': res['pose']}, d)
        return res

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--session', required=True, help='WS/session.json (created with --new-session STAGE_DIR)')
    p.add_argument('--new-session', metavar='STAGE_DIR'); p.add_argument('--prompt'); p.add_argument('--kf-override'); p.add_argument('--kf-contacts')
    p.add_argument('tool', nargs='?'); p.add_argument('args', nargs='?', default='{}'); a = p.parse_args()
    pm = lambda x: dict(y.split('=', 1) for y in (x or '').split(',') if y)
    if a.new_session: make_session(a.new_session, Path(a.session).parent, a.prompt, pm(a.kf_override), pm(a.kf_contacts))
    if a.tool: print(json.dumps(Caller(a.session)(a.tool, json.loads(a.args)), indent=1, default=float))
