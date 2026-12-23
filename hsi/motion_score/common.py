"""A draft keyframe A/B/C run seen as one case: shared by the pose tools and the motion scorer."""
import hsi_paths
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def read(p): return json.loads(Path(p).read_text())
def dump(p, x): Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(json.dumps(x, indent=1, default=float) + '\n')


class KCase:
    """A draft stage-A/B/C run (<stage_dir>/optimization/kf_XXXX, draft frames 1-based) as one case.
    Everything is read from the case's own files: keyframes, body model, collision scene + SDF, the draft (planned_motion.npz,
    action, scene_measurements floor_z), contact episodes (active intervals of the keyframes' contacts.json)."""
    def __init__(self, stage_dir, kf_override=None, kf_contacts=None):
        self.stage = Path(stage_dir).resolve(); opt = self.stage / 'optimization'
        # every planned keyframe is used. A keyframe without optimized.npz (A/B/C stopped before publishing, old runs) uses its last good
        # stage (C -> B -> A -> input pose, stageab_settings.stage_candidates); never dropped.
        self.kf_draft = sorted(int(p.name[3:]) for p in opt.glob('kf_*') if (p / 'optimized.npz').exists() or (p / 'vposer_input.npz').exists())
        self.kf_fallback = {f: self._fallback(opt / f'kf_{f:04d}') for f in self.kf_draft if not (opt / f'kf_{f:04d}/optimized.npz').exists()}
        if not self.kf_draft: raise ValueError(f'{opt}: no kf_*/optimized.npz')
        self.kf = [f - 1 for f in self.kf_draft]
        self.kf_override = dict(kf_override or {}); self.kf_contacts = dict(kf_contacts or {})   # {draft frame (int): path}
        cmd_a = read(next(p for p in (opt / f'kf_{f:04d}/stage_A_command.json' for f in self.kf_draft) if p.exists()))   # first keyframe that has it
        self.model_path = cmd_a[cmd_a.index('--native_smplx_model') + 1]; self.gender = cmd_a[cmd_a.index('--native_gender') + 1]
        self.scene_sdf = cmd_a[cmd_a.index('--scene_sdf') + 1] if '--scene_sdf' in cmd_a else None
        rep = Path(self.scene_sdf).parent / 'build_report.json' if self.scene_sdf else None
        z0 = np.load(self.kf_fallback.get(self.kf_draft[0], opt / f'kf_{self.kf_draft[0]:04d}/optimized.npz'), allow_pickle=True)
        self.scene_mesh = read(rep)['source_scene'] if rep and rep.exists() else str(z0['scene_mesh_path'])
        inputs = read(self.stage / 'inputs.json')
        self.hypothesis = Path(inputs['sources'][0]['source']).parents[2]   # <hypothesis>/vposer_fit/fit_XXXX/output_pose.npz
        cfg = read(self.hypothesis / 'run_config.json'); self.fps = float(cfg.get('fps', 30))
        self.draft_dir = self.hypothesis / 'draft' / cfg['example']
        self.draft = self.draft_dir / 'planned_motion.npz'
        self.num_frames = int(cfg.get('draft_frames') or len(np.load(self.draft)['world_joints']))
        self.floor_z = float(read(self.draft_dir / 'scene_measurements.json')['floor_z'])
        act = self.draft_dir / 'action.txt'; self.action = act.read_text().strip() if act.exists() else ''
        self.patches = self.hypothesis / 'anatomical_patch_definitions.json'

    @staticmethod
    def _fallback(kf):
        import sys; sys.path.insert(0, str(ROOT / 'hsi')); import stageab_settings as policy
        label, p = policy.stage_candidates(kf, kf / 'vposer_input.npz')[0]; print('KEYFRAME_FALLBACK', kf.name, label, flush=True); return p
    def keyframe_npz(self, f): return Path(self.kf_override.get(f, self.kf_fallback.get(f, self.stage / f'optimization/kf_{f:04d}/optimized.npz')))
    def contacts_json(self, f): return Path(self.kf_contacts.get(f, self.stage / f'optimization/kf_{f:04d}/contacts.json'))

    def episodes(self):
        """Contact episodes of the keyframes' contacts (0-based frames) + per-frame contact records with targets, in the layout of a
        video audit's contact_decisions.json (what refine_motion_collision.py reads)."""
        eps, frames = {}, []
        for f in self.kf_draft:
            d = read(self.contacts_json(f))
            # Preserve normals, target disks, identity and provenance for the
            # common motion surface-contact compiler; do not reduce to a point.
            frames.append(dict(video_frame=f - 1, contacts=[dict(c, feature=c['body_part'],
                target_world=c.get('target_world') or c.get('target_position_world')) for c in d['contacts']]))
            for c in d['contacts']:
                ai = c.get('active_interval') or {}; base = ai.get('frame_index_base', 1)
                if 'frame_start' not in ai: continue
                eid = c.get('episode_id') or f"{c['body_part']}@{ai['frame_start']}"
                eps[eid] = dict(id=eid, feature=c['body_part'], surface_id=c.get('surface_id'), continuity=(c.get('motion_relation') or {}).get('authored', 'fixed'),
                                active_interval=[ai['frame_start'] - base, ai['frame_end'] - base],
                                # self contact (calf on the other knee) -> partner part for the scorer
                                **({k: c[k] for k in ('target_body_feature', 'target_body_patch', 'moving_object_id', 'contact_type', 'rich_contact') if c.get(k)}), contact_id=c.get('id'))
        return dict(source='draft contact episodes (keyframes contacts.json active intervals)', frames=frames, contact_episodes=list(eps.values()))

    def summary(self):
        return dict(stage=str(self.stage), keyframes_draft=self.kf_draft, kf_override={str(k): str(v) for k, v in self.kf_override.items()},
                    kf_contacts={str(k): str(v) for k, v in self.kf_contacts.items()}, model=self.model_path, gender=self.gender, scene=self.scene_mesh,
                    scene_sdf=self.scene_sdf, hypothesis=str(self.hypothesis), draft=str(self.draft), num_frames=self.num_frames, fps=self.fps,
                    floor_z=self.floor_z, action=self.action)


def env_for():
    """Subprocess environment of the geometry stages (align3d, hsi and the repository root on the path)."""
    e = dict(os.environ, HF_HOME=hsi_paths.HF_HOME, PYTHONDONTWRITEBYTECODE='1')
    paths = [ROOT / 'hsi', ROOT / 'align3d', ROOT]
    e['PYTHONPATH'] = os.pathsep.join(map(str, paths)) + os.pathsep + e.get('PYTHONPATH', '')
    return e
