# CoAct: Contact-Grounded Human-Scene Interaction Synthesis with Agent Guidance

[Xinyi Zhang](https://xzhang-t.github.io/)<sup>1</sup>, [Lei Li](https://craigleili.github.io/)<sup>2</sup>, [Angela Dai](https://www.3dunderstanding.org/)<sup>1</sup>

<sup>1</sup>Technical University of Munich, <sup>2</sup>University of Virginia

### [Project Page](https://xzhang-t.github.io/CoAct/) | [Paper](https://arxiv.org/abs/2612.17010)

Generates a SMPL-X motion in a scanned scene from one photo and one sentence.

## 1. Environment

Linux, CUDA 12. The video model needs 80 GB GPUs; everything else was run on 48 GB.

```bash
git clone https://github.com/xzhang-t/CoAct && cd CoAct
git clone https://github.com/zju3dv/GVHMR third_party/GVHMR && git -C third_party/GVHMR checkout 088caff
git clone https://github.com/nghorbani/human_body_prior third_party/human_body_prior   # do not pip install it

conda create -n hsi-agent python=3.11 && conda run -n hsi-agent pip install -r requirements/agent.txt
conda create -n hsi-blender python=3.11 && conda run -n hsi-blender pip install -r requirements/blender.txt
# hsi-gvhmr (python 3.10): follow GVHMR's install guide, then
conda run -n hsi-gvhmr pip install -r requirements/gvhmr_extra.txt
# h3 (python 3.12), video server only: vLLM 0.30.0 and vLLM-Omni 0.30.0
```

Also needed: `ffmpeg` with libx264, EGL, and [Claude Code](https://claude.com/claude-code) installed and logged in.

## 2. Models

| Model | Location |
|---|---|
| [SMPL-X](https://smpl-x.is.tue.mpg.de/) `SMPLX_MALE.npz`, `SMPLX_NEUTRAL.npz` | `assets/body_models/smplx/` |
| VPoser `V02_05` (same site) | `assets/V02_05/` |
| `sam2.1_b.pt` (Ultralytics) | `assets/` |
| GVHMR checkpoints (its install guide) | `third_party/GVHMR/inputs/checkpoints/` |
| MiniMax-H3 | `$HF_HOME/MiniMax-H3` |

## 3. Configuration

```bash
cp config.example.sh config.sh                           # edit the paths
source scripts/env.sh                                    # once per shell
scripts/exec.sh $HSI_PY_AGENT scripts/check_install.py   # must print "install ok"
```

On Slurm, set `HSI_EXEC_MODE=slurm` and `HSI_SLURM_JOBID` (a GPU job you hold) in `config.sh`.

## 4. Data

Download [ScanNet++ v2](https://kaldir.vc.in.tum.de/scannetpp/) and set `HSI_SCANNETPP` to its `data` folder. Create an input from a DSLR photo:

```bash
$HSI_PY_AGENT scripts/make_example.py --name climb_bunk --scene <scene id> --image <photo>.JPG \
    --action "A man climbs up to the bunk bed"
```

## 5. Run

```bash
# video server, in its own terminal; put its URL into H3_SERVER_URLS in config.sh
GPUS=2 scripts/serve_h3.sh

# pipeline
scripts/exec.sh bash hsi/director/run_director.sh runs/workspaces/climb_bunk --new demo climb_bunk
```

To resume, run the last command without `--new demo climb_bunk`. To stop before the video, add `--stop-after optimized_keyframes`.

## 6. Output

In `$HSI_RUN_DIR` (default `runs/`):

- `video_chains/demo/<hypothesis>/motion_fit/motion_refined.npz`: SMPL-X motion, 30 fps, in the scene's coordinates
- `demo/climb_bunk/hypotheses/<hypothesis>/video_gen/ref2va_silent.mp4`: generated video

The selected motion and its scores are in `runs/workspaces/climb_bunk/final.json`.
