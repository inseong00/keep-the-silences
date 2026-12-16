#!/usr/bin/env bash
# Build a Keep the Silences workspace: pinned upstreams + this overlay.
#
#   bash setup.sh [WORKSPACE_DIR]          # default: ./workspace
#   bash setup.sh WORKSPACE_DIR --download # also fetch base assets + released checkpoint
#
# Layout produced (the three repos must stay siblings):
#   WORKSPACE_DIR/Foley-Omni     NJU-Speech/Foley-Omni @ 8a1e05b  + overlay/ copied on top
#   WORKSPACE_DIR/selva          jnwnlee/selva          @ d7d40a9  (TextSynch sync features)
#   WORKSPACE_DIR/av-benchmark   hkchengrex/av-benchmark @ f351b9a (evaluation only)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="${1:-$PWD/workspace}"
DOWNLOAD="${2:-}"
mkdir -p "$WS"
WS="$(cd "$WS" && pwd)"

clone_at() {  # url dir commit
  if [ ! -d "$WS/$2/.git" ]; then
    git clone --quiet "$1" "$WS/$2"
  fi
  git -C "$WS/$2" checkout --quiet "$3"
  echo "  $2 @ $(git -C "$WS/$2" rev-parse --short HEAD)"
}

echo "== upstreams"
clone_at https://github.com/NJU-Speech/Foley-Omni.git     Foley-Omni   8a1e05b
clone_at https://github.com/jnwnlee/selva.git             selva        d7d40a9
clone_at https://github.com/hkchengrex/av-benchmark.git   av-benchmark f351b9a

echo "== overlay -> Foley-Omni"
cp -r "$HERE/overlay/." "$WS/Foley-Omni/"

if [ "$DOWNLOAD" = "--download" ]; then
  echo "== base assets (CocoBro/Foley-Omni)"
  cd "$WS/Foley-Omni"
  hf download CocoBro/Foley-Omni \
    ckpts/Foley-Omni/v2st.pth \
    ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth \
    ckpts/Wan2.2-TI2V-5B/google/umt5-xxl/special_tokens_map.json \
    ckpts/Wan2.2-TI2V-5B/google/umt5-xxl/spiece.model \
    ckpts/Wan2.2-TI2V-5B/google/umt5-xxl/tokenizer.json \
    ckpts/Wan2.2-TI2V-5B/google/umt5-xxl/tokenizer_config.json \
    ckpts/mmaudio/ext_weights/v1-16.pth \
    ckpts/mmaudio/ext_weights/best_netG.pt \
    ckpts/mmaudio/ext_weights/synchformer_state_dict.pth \
    --local-dir "$WS/Foley-Omni"
  echo "== SelVA TextSynch weights (jnwnlee/SelVA)"
  hf download jnwnlee/SelVA weights/video_enc_sup_5.pth --local-dir "$WS/selva/weights_hf"
  echo "== Keep the Silences checkpoint"
  hf download inseong00/keep-the-silences keep-the-silences-stage2-text.safetensors \
    --local-dir "$WS/Foley-Omni/ckpts/keep-the-silences"
fi

cat <<MSG

Workspace ready: $WS
Next:
  1. conda envs:   bash $HERE/envs/setup_foley_omni_env.sh $WS
                   bash $HERE/envs/setup_avbench_env.sh   $WS
  2. checkpoints:  bash setup.sh $WS --download   (if not done)
  3. inference:    cd $WS/Foley-Omni && bash infer/run_example.sh <video.mp4> "<target source>"
MSG
