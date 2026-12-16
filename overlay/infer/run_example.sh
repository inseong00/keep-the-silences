#!/usr/bin/env bash
# Generate the stem of one target source for one video (two conda envs).
# Run from the Foley-Omni root of a workspace built by setup.sh:
#
#   bash infer/run_example.sh <video.mp4> "<target source description>" [out_dir]
#
# Override the interpreters with FOLEY_PYTHON / AVBENCH_PYTHON if the envs are
# not named foley-omni / foley-avbench.
set -euo pipefail
VIDEO="${1:?usage: $0 <video.mp4> \"<prompt>\" [out_dir]}"
PROMPT="${2:?usage: $0 <video.mp4> \"<prompt>\" [out_dir]}"
OUT="${3:-outputs/infer}"
CKPT="${CKPT:-ckpts/keep-the-silences/keep-the-silences-stage2-text.safetensors}"
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
FOLEY_PYTHON="${FOLEY_PYTHON:-$CONDA_BASE/envs/foley-omni/bin/python}"
AVBENCH_PYTHON="${AVBENCH_PYTHON:-$CONDA_BASE/envs/foley-avbench/bin/python}"

NAME="$(basename "${VIDEO%.*}")"
mkdir -p "$OUT"
echo "== [1/2] text-conditioned sync features (foley-avbench)"
"$AVBENCH_PYTHON" infer/extract_textsynch.py --video "$VIDEO" --prompt "$PROMPT" \
  --output "$OUT/$NAME.textsynch.npy"
echo "== [2/2] generation (foley-omni)"
"$FOLEY_PYTHON" infer/infer.py --video "$VIDEO" --prompt "$PROMPT" \
  --sync_features "$OUT/$NAME.textsynch.npy" --checkpoint "$CKPT" \
  --output "$OUT/$NAME.wav" --mux "$OUT/$NAME.mp4"
