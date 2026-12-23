"""Check the three environments, the model files and the command-line tools: scripts/exec.sh bash -c 'source scripts/env.sh; $HSI_PY_AGENT scripts/check_install.py'"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hsi_paths as P

MODULES = dict(
    agent='torch numpy scipy smplx trimesh rtree embreex pyrender cv2 PIL matplotlib imageio jsonschema ultralytics warp claude_agent_sdk human_body_prior loguru',
    gvhmr='torch numpy scipy smplx trimesh rtree pyrender cv2 PIL matplotlib imageio jsonschema skimage pytorch3d hydra ultralytics human_body_prior loguru',
    blender='bpy numpy torch smplx')
FILES = [P.smplx('male'), P.smplx('neutral'), P.VPOSER, P.SAM, P.HUMAN_BODY_PRIOR, P.SCANNETPP, f'{P.GVHMR}/tools/demo/demo.py',
         P.gvhmr_ckpt('gvhmr/gvhmr_siga24_release.ckpt'), P.gvhmr_ckpt('hmr2/epoch=10-step=25000.ckpt'),
         P.gvhmr_ckpt('vitpose/vitpose-h-multi-coco.pth'), P.gvhmr_ckpt('yolo/yolov8x.pt'), P.gvhmr_ckpt('body_models/smplx/SMPLX_NEUTRAL.npz')]
CODE = '''import importlib, sys
for m in sys.argv[1:]:
    try: importlib.import_module(m)
    except Exception as e: print(m, type(e).__name__, str(e)[:120])
if "torch" in sys.argv and "bpy" not in sys.argv:
    import torch
    if not torch.cuda.is_available(): print("torch: no CUDA device")
'''
bad = 0
runs = {env: subprocess.Popen([P.python(env), '-c', CODE, *m.split()], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for env, m in MODULES.items()}
for env, r in runs.items():
    stdout, stderr = r.communicate()
    lines = [x for x in stdout.splitlines() if x.strip()] if r.returncode == 0 else [stderr[-300:]]
    print(f'{env}:', 'ok' if not lines else ''); [print('  MISSING', x) for x in lines]; bad += len(lines)
for f in FILES:
    if not Path(f).exists(): print('MISSING file', f); bad += 1
cli = os.environ.get('CODEX_BIN', 'codex') if os.environ.get('WORKFLOW_AGENT') == 'astra' else os.environ.get('CLAUDE_CLI_PATH', 'claude')
for tool in (P.FFMPEG, cli):
    if not shutil.which(tool): print('MISSING tool', tool); bad += 1
print('install ok' if not bad else f'{bad} problem(s)')
sys.exit(bool(bad))
