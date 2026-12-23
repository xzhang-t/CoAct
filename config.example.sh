# Copy to config.sh (git-ignored) and edit. scripts/env.sh loads it before every stage.

# Python interpreters (README.md)
export HSI_PY_AGENT=$HOME/miniconda3/envs/hsi-agent/bin/python
export HSI_PY_GVHMR=$HOME/miniconda3/envs/hsi-gvhmr/bin/python
export HSI_PY_BLENDER=$HOME/miniconda3/envs/hsi-blender/bin/python
export HSI_H3_ENV=$HOME/miniconda3/envs/h3                    # only for scripts/serve_h3.sh

# Data and outputs
export HSI_SCANNETPP=/path/to/scannetpp/data
#export HSI_RUN_DIR=/path/to/large/disk/runs          # default: ./runs
#export HSI_EXAMPLES=/path/to/examples                # default: ./examples

# Models (defaults: ./assets and ./third_party)
#export HSI_BODY_MODELS=/path/to/body_models          # holds smplx/SMPLX_{MALE,NEUTRAL}.npz
#export HSI_VPOSER=/path/to/V02_05
#export HSI_SAM=/path/to/sam2.1_b.pt
#export HSI_GVHMR=/path/to/GVHMR
#export HSI_GVHMR_CKPT=/path/to/checkpoints           # default: $HSI_GVHMR/inputs/checkpoints
#export HSI_HUMAN_BODY_PRIOR=/path/to/human_body_prior
#export HF_HOME=/path/to/huggingface                  # MiniMax-H3 is read from $HF_HOME/MiniMax-H3
#export HSI_FFMPEG=/path/to/ffmpeg                    # needs libx264; default: ffmpeg on PATH

# LLM: opus (Claude Code login) or astra (Codex CLI login)
export WORKFLOW_AGENT=opus
#export CLAUDE_CLI_PATH=/path/to/claude
#export OPUS_LIMIT_FALLBACK=0                         # do not switch to Codex at the Claude usage limit

# Video server(s) started with scripts/serve_h3.sh, separated by spaces
export H3_SERVER_URLS="http://localhost:8092"

# local = run on this machine; slurm = run inside GPU jobs you already hold
export HSI_EXEC_MODE=local
#export HSI_SLURM_JOBID=123456
#export HSI_SLURM_JOBIDS="123456 123457"              # optional: more jobs for parallel work
#export HSI_CUDA_MODULE=cuda/12.8                     # "module load" name, if the cluster needs one
