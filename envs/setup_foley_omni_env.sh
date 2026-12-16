#!/usr/bin/env bash
# conda env `foley-omni`: training, feature extraction, generation.
#   bash envs/setup_foley_omni_env.sh WORKSPACE_DIR
set -euo pipefail
WS="$(cd "${1:?usage: $0 WORKSPACE_DIR}" && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -n foley-omni python=3.10 -y
conda activate foley-omni
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r "$WS/Foley-Omni/requirements.txt"
pip install -r "$WS/Foley-Omni/train/requirements-train.txt"
pip install "huggingface_hub[cli]>=0.30.0,<1.0" safetensors
# flash-attn: prebuilt wheel for py310 / torch2.6 / cu12 (a source build takes >1 h)
FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
pip install "$FA_URL" || pip install flash_attn==2.7.4.post1 --no-build-isolation
python -c "import torch, flash_attn; print('torch', torch.__version__, 'flash_attn', flash_attn.__version__)"
