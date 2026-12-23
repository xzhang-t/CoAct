#!/bin/bash
# MiniMax-H3 Ref2VA server (vLLM-Omni), in the foreground. Needs its own environment, see README.md.
#   HSI_H3_ENV=/path/to/envs/h3 GPUS=1 PORT=8092 scripts/serve_h3.sh
# GPUS=1 streams the weights from host memory (about 140 GB RAM, one 80 GB GPU); GPUS=2 shards the DiT over two GPUs and is faster.
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
: "${HSI_H3_ENV:?set HSI_H3_ENV to the environment that has vllm-omni}"
PATH="$HSI_H3_ENV/bin:$PATH"; MODEL=${H3_MODEL:-$HF_HOME/MiniMax-H3}; PORT=${PORT:-8092}; GPUS=${GPUS:-1}
if [ "$GPUS" = 2 ]; then
  EXTRA=(--num-gpus 2 --tensor-parallel-size 2 --usp 1 --ring 1 --text-encoder-tp-size 2 --vae-patch-parallel-size 2 --vae-parallel-mode tile
         --vae-use-tiling --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}')
else
  EXTRA=(--num-gpus 1 --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}')
fi
unset PYTHONPATH
exec env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400 \
  VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=14400 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=14400 \
  "$HSI_H3_ENV/bin/vllm" serve "$MODEL" --omni --host 0.0.0.0 --port "$PORT" --trust-remote-code --task-type ref2va \
  "${EXTRA[@]}" --enforce-eager --diffusion-attention-backend FLASH_ATTN
