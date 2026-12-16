#!/usr/bin/env python3
"""Step 1 of inference: text-conditioned sync features (SelVA TextSynch).

RUN IN THE `foley-avbench` ENV (it has SelVA's dependencies). Produces the
[240, 768] fp16 array that infer/infer.py consumes as --sync_features. This is
the same extraction as train/extract_selva_sync.py, for a single video.

    $AVBENCH_PYTHON infer/extract_textsynch.py \
        --video examples/clip.mp4 --prompt "Golf swing and impact" \
        --output outputs/infer/clip.textsynch.npy

The prompt is the plain description of the target source. Tagged prompts
("[AUDIO_CAPTION]...[END_AUDIO_CAPTION]") are accepted and stripped to the caption.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from train.extract_selva_sync import (DURATION_SEC, SELVA_ROOT, SYNC_DIM,  # noqa: E402
                                      TARGET_SYNC_LEN, pad_rows, resolve_video_enc_ckpt)
from train.build_gt_cache import _caption_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(SELVA_ROOT))
    from transformers import T5EncoderModel, T5TokenizerFast

    from selva.model.networks_video_enc import get_my_textsynch
    from selva.utils.eval_utils import load_video

    device, dtype = torch.device("cuda"), torch.bfloat16
    net = get_my_textsynch("depth1").to(device, dtype).eval()
    net.load_weights(torch.load(resolve_video_enc_ckpt(), map_location="cpu", weights_only=True))
    net.update_seq_lengths(video_seq_len=TARGET_SYNC_LEN)
    t5 = T5EncoderModel.from_pretrained("google/flan-t5-base").to(device, dtype).eval()
    tok = T5TokenizerFast.from_pretrained("google/flan-t5-base")

    caption = _caption_of(args.prompt)
    video_info = load_video(args.video, DURATION_SEC)
    x = video_info.sync_frames.to(device, dtype).unsqueeze(0)  # [1, T, 3, 224, 224]
    with torch.inference_mode():
        batch = tok([caption], padding=True, truncation=True,
                    max_length=tok.model_max_length, return_tensors="pt")
        ids, mask = batch.input_ids.to(device), batch.attention_mask.to(device)
        text_f = t5(input_ids=ids, attention_mask=mask).last_hidden_state
        text_f, text_mask = net.prepend_sup_text_tokens(text_f, mask == 1)
        feat = net.encode_video_with_sync(x, text_f=text_f, text_mask=text_mask)[0]

    feat = pad_rows(feat.float())
    assert feat.shape == (TARGET_SYNC_LEN, SYNC_DIM), feat.shape
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, feat.cpu().half().numpy())
    print(f"saved {args.output}  caption={caption!r}")


if __name__ == "__main__":
    main()
