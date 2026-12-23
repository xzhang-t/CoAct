# Sourced by every shell script: configuration, defaults and PYTHONPATH.
HSI_ROOT=${HSI_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; export HSI_ROOT
[ -n "${HSI_ENV_LOADED:-}" ] || { [ -f "$HSI_ROOT/config.sh" ] && source "$HSI_ROOT/config.sh"; }
export HSI_ENV_LOADED=1
export HSI_PY_AGENT=${HSI_PY_AGENT:-python} HSI_PY_GVHMR=${HSI_PY_GVHMR:-python} HSI_PY_BLENDER=${HSI_PY_BLENDER:-python}
export HSI_RUN_DIR=${HSI_RUN_DIR:-$HSI_ROOT/runs} HSI_EXAMPLES=${HSI_EXAMPLES:-$HSI_ROOT/examples}
export HSI_BODY_MODELS=${HSI_BODY_MODELS:-$HSI_ROOT/assets/body_models} HSI_VPOSER=${HSI_VPOSER:-$HSI_ROOT/assets/V02_05}
export HSI_GVHMR=${HSI_GVHMR:-$HSI_ROOT/third_party/GVHMR}
export HSI_GVHMR_CKPT=${HSI_GVHMR_CKPT:-$HSI_GVHMR/inputs/checkpoints}
export HSI_HUMAN_BODY_PRIOR=${HSI_HUMAN_BODY_PRIOR:-$HSI_ROOT/third_party/human_body_prior}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HSI_EXEC_MODE=${HSI_EXEC_MODE:-local} HSI_EXEC=$HSI_ROOT/scripts/exec.sh
export WORKFLOW_AGENT=${WORKFLOW_AGENT:-opus}
export PYTHONPATH=$HSI_ROOT:$HSI_ROOT/hsi:$HSI_ROOT/align3d:$HSI_HUMAN_BODY_PRIOR${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$HSI_RUN_DIR"
