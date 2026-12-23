# Loads the CUDA module on clusters that need it (HSI_CUDA_MODULE); otherwise does nothing.
if [ -n "${HSI_CUDA_MODULE:-}" ]; then
  type module >/dev/null 2>&1 || source /usr/share/modules/init/bash 2>/dev/null || source /usr/local/Modules/init/bash
  module load "$HSI_CUDA_MODULE"
fi
