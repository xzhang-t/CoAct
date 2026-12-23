"""Every machine-specific path of the project, in one place.

All values come from environment variables (see config.example.sh; scripts/env.sh loads config.sh), with defaults relative
to the repository. No other module may contain an absolute path.
"""
import os
import sys
from pathlib import Path

ROOT = os.environ.get('HSI_ROOT') or str(Path(__file__).resolve().parent)
HSI = f'{ROOT}/hsi'
ALIGN3D = f'{ROOT}/align3d'


def _get(name, default):
    return os.environ.get(name) or default


def root(rel):
    return f'{ROOT}/{rel}'


def hsi(rel):
    return f'{HSI}/{rel}'


def python(env):
    """Interpreter of one of the project environments: agent, gvhmr or blender."""
    return _get('HSI_PY_' + env.upper(), sys.executable)


RUN_DIR = _get('HSI_RUN_DIR', root('runs'))                          # all generated files
EXAMPLES = _get('HSI_EXAMPLES', root('examples'))                    # input examples
EXEC = _get('HSI_EXEC', root('scripts/exec.sh'))                     # runs a command on the GPU machine
BODY_MODELS = _get('HSI_BODY_MODELS', root('assets/body_models'))    # holds smplx/SMPLX_{MALE,NEUTRAL}.npz
VPOSER = _get('HSI_VPOSER', root('assets/V02_05'))
HUMAN_BODY_PRIOR = _get('HSI_HUMAN_BODY_PRIOR', root('third_party/human_body_prior'))
GVHMR = _get('HSI_GVHMR', root('third_party/GVHMR'))
GVHMR_CKPT = _get('HSI_GVHMR_CKPT', f'{GVHMR}/inputs/checkpoints')
HF_HOME = _get('HF_HOME', str(Path.home() / '.cache/huggingface'))
SAM = _get('HSI_SAM', root('assets/sam2.1_b.pt'))                      # ultralytics SAM 2.1 checkpoint
SCANNETPP = _get('HSI_SCANNETPP', root('data/scannetpp/data'))
FFMPEG = _get('HSI_FFMPEG', 'ffmpeg')
FFMPEG_DIR = str(Path(FFMPEG).parent) if '/' in FFMPEG else ''


def gvhmr_ckpt(rel):
    return f'{GVHMR_CKPT}/{rel}'


def smplx(gender):
    return f'{BODY_MODELS}/smplx/SMPLX_{gender.upper()}.npz'


def on_compute():
    """False only in slurm mode outside a job step: heavy stages refuse to run on a login node."""
    return os.environ.get('HSI_EXEC_MODE', 'local') != 'slurm' or bool(os.environ.get('SLURM_STEP_ID'))


def require_compute():
    if not on_compute():
        raise RuntimeError('HSI_EXEC_MODE=slurm: run this stage through scripts/exec.sh (inside a Slurm job)')
