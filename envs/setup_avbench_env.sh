#!/usr/bin/env bash
# conda env `foley-avbench`: SelVA TextSynch features + av-benchmark metrics.
# Separate from `foley-omni` because the dependency pins conflict.
#   bash envs/setup_avbench_env.sh WORKSPACE_DIR
set -euo pipefail
WS="$(cd "${1:?usage: $0 WORKSPACE_DIR}" && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -n foley-avbench python=3.10 -y
conda activate foley-avbench
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e "$WS/av-benchmark"
pip install -e "$WS/selva"
# transformers 5.x removed find_pruneable_heads_and_indices, which SelVA's vendored AST imports
pip install "transformers==4.51.3" "tokenizers==0.21.4" librosa
python - <<'PY'
from selva.model.networks_video_enc import get_my_textsynch  # noqa: F401
import av_bench.evaluate  # noqa: F401
print("foley-avbench OK")
PY
