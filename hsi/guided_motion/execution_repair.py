"""Bounded retries of the SAME draft's execution stages, never author retries."""
import hashlib
import json
from hsi.canonical_motion.model_stages import dump

VERSION = 'draft_local_first_v1'


def blocked(stage, attempt, error, report=None):
    return dict(local_first_policy=VERSION, passed=False, continuation_allowed=False,
                next_action='repair_draft_stage', whole_draft_retry_allowed=False,
                attempt=attempt, failed_stage=stage, error=str(error), stage_repairs=report or {},
                reason='Retain authored motion and successful stages; resume only the failed stage and its dependants.')


def pending(v):
    return v.get('local_first_policy') == VERSION and v.get('next_action') in ('repair_draft_stage', 'repair_draft_content')


def fingerprint(scene):
    h = hashlib.sha256()
    for name in ('planned_motion.npz', 'frame_specs.json', 'motion_spec.json', 'contact_surface_assets.json'):
        p = scene / name
        h.update(name.encode())
        if p.exists():
            with p.open('rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def repair_images(scene):
    """Retain broken images as evidence so the renderer can recreate only those frames."""
    from PIL import Image
    changed=[]
    for p in (scene / 'frames').glob('frame_*.png'):
        try:
            with Image.open(p) as im:
                if im.size != (1024, 768): raise ValueError('wrong image dimensions')
                im.verify()
        except Exception:
            dest = scene / 'invalid_render_frames'; dest.mkdir(exist_ok=True)
            i = 1
            while (dest / f'{p.stem}_{i}.png').exists(): i += 1
            p.rename(dest / f'{p.stem}_{i}.png')
            changed.append(p.name)
    return changed


def execute(b, cfg, attempt, stage, resume=False):
    scene = b / 'draft' / cfg['example']; path = b / 'draft_stage_repairs.json'
    sha = fingerprint(scene)
    old = json.loads(path.read_text()) if path.exists() else {}
    same = old.get('draft_fingerprint') == sha and old.get('attempt') == attempt
    report = old if same else dict(draft_fingerprint=sha, attempt=attempt, stages={}, author_attempts_added=0)
    if old and not same and (scene / 'frames').exists():
        # An explicitly repaired pose must not reuse images of the preceding pose.
        dest = scene / f'frames_before_local_repair_{len(list(scene.glob("frames_before_local_repair_*")))+1}'
        (scene / 'frames').rename(dest)
    steps = [
        ('bake', 'blender', 'hsi/guided_motion/bake_video.py', ['--example-dir', scene, '--stage', 'build']),
        ('video', 'blender', 'hsi/guided_motion/bake_video.py', ['--example-dir', scene, '--stage', 'render']),
        ('verify', 'agent', 'hsi/guided_motion/verify.py', ['--folder', b, '--attempt', attempt]),
    ]
    for name, env, script, args in steps:
        row = report['stages'].setdefault(name, dict(status='pending', executions=0, errors=[]))
        if resume and same and row['status'] == 'completed': continue
        for retry in range(2):
            row['executions'] += 1; row['status'] = 'running'; dump(path, report)
            try:
                if name == 'video': repair_images(scene)
                stage(b, f'{name}_{attempt}' + (f'_local_retry{row["executions"]}' if row['executions'] > 1 else ''), env, script, *args)
                row['status'] = 'completed'; dump(path, report); break
            except Exception as e:
                row['errors'].append(str(e)[-3000:]); row['status'] = 'unresolved'; dump(path, report)
                if name=='verify' and retry==0:
                    try:
                        changed=repair_images(scene)
                        spec=scene/'motion_spec.json'
                        count=json.loads(spec.read_text())['frames'] if spec.exists() else 0
                        missing=any(not (scene/'frames'/f'frame_{f:04d}.png').exists() for f in range(1,count+1))
                        if changed or missing:
                            stage(b,f'video_{attempt}_repair_frames','blender','hsi/guided_motion/bake_video.py','--example-dir',scene,'--stage','render')
                    except Exception as repair_error:
                        row['errors'].append('Frame repair: '+str(repair_error))
        if row['status'] != 'completed':
            dump(b / 'validation.json', blocked(name, attempt, row['errors'][-1], report))
            return False
    return True
