#!/usr/bin/env python3
"""Extract PER-TRACK text-conditioned sync features with SelVa's TextSynch.

RUN IN THE `foley-avbench` ENV (selva deps verified there). One process per
GPU, sharded by video group:

    for i in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$i $AVBENCH_PYTHON \
          train/extract_selva_sync.py \
          --raw_manifest raw.jsonl \
          --out_dir data/stems/features \
          --gpu_id $i --num_gpus 8 &
    done; wait

Why per-track: SelVa's TextSynch (video_enc_sup_5.pth) conditions the
Synchformer features on TEXT via cross-attention, so tracks of the same video
get DIFFERENT sync features — unlike the group-shared plain-Synchformer
features in shared/<ghash>.sync.npy. Output per track:

    <out_dir>/<id>.selva_sync.npy   [240, 768] fp16

Specs: sync video = 25 fps, 224x224 (same as our
pipeline); 10 s -> 250 frames -> 30 x 16-frame segments (step 8) -> exactly
240 rows. Shorter clips yield fewer rows and are right-padded by repeating the
last row (same convention as train/prepare_data.py). Text = flan-t5-base
embeddings of the tag-stripped caption + 5 learnable sup tokens (in-model).
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
import os  # noqa: E402
SELVA_ROOT = Path(os.environ.get("SELVA_ROOT",
                                 Path(__file__).resolve().parents[2] / "selva")).expanduser()
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SELVA_ROOT))

from train.build_gt_cache import _caption_of  # noqa: E402  (tag stripping)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
log = logging.getLogger(__name__)

TARGET_SYNC_LEN = 240
SYNC_DIM = 768
DURATION_SEC = 10.0
VIDEO_ENC_REL = "weights/video_enc_sup_5.pth"


def resolve_video_enc_ckpt() -> Path:
    """SelVA TextSynch weights, resolved in order:
    $SELVA_VIDEO_ENC_CKPT, the local SelVA download, then the Hub."""
    env = os.environ.get("SELVA_VIDEO_ENC_CKPT")
    if env:
        return Path(env).expanduser()
    for cand in (SELVA_ROOT / "weights_hf" / VIDEO_ENC_REL,
                 SELVA_ROOT / VIDEO_ENC_REL):
        if cand.exists():
            return cand
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download("jnwnlee/SelVA", VIDEO_ENC_REL))


def pad_rows(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    if n == TARGET_SYNC_LEN:
        return x
    if n > TARGET_SYNC_LEN:
        return x[:TARGET_SYNC_LEN]
    return torch.cat([x, x[-1:].expand(TARGET_SYNC_LEN - n, -1)], dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_manifest", type=Path, required=True,
                        help="raw manifest JSONL (id, video, prompt per track)")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--no_skip_existing", action="store_false", dest="skip_existing")
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # group tracks by video so each video is decoded once
    groups = defaultdict(list)
    with open(args.raw_manifest) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                groups[rec["video"]].append(rec)
    videos = sorted(groups.keys())
    my_videos = videos[args.gpu_id::args.num_gpus]
    log.info("[GPU %d/%d] %d/%d videos (%d tracks total)", args.gpu_id, args.num_gpus,
             len(my_videos), len(videos), sum(len(v) for v in groups.values()))

    # --- models ---
    from transformers import T5EncoderModel, T5TokenizerFast

    from selva.model.networks_video_enc import get_my_textsynch
    from selva.utils.eval_utils import load_video

    net = get_my_textsynch("depth1").to(device, dtype).eval()
    video_enc_ckpt = resolve_video_enc_ckpt()
    log.info("TextSynch weights: %s", video_enc_ckpt)
    net.load_weights(torch.load(video_enc_ckpt, map_location="cpu", weights_only=True))
    net.update_seq_lengths(video_seq_len=TARGET_SYNC_LEN)
    t5 = T5EncoderModel.from_pretrained("google/flan-t5-base").to(device, dtype).eval()
    tok = T5TokenizerFast.from_pretrained("google/flan-t5-base")

    @torch.inference_mode()
    def encode_text(captions):
        batch = tok(captions, padding=True, truncation=True,
                    max_length=tok.model_max_length, return_tensors="pt")
        ids = batch.input_ids.to(device)
        mask = batch.attention_mask.to(device)
        feat = t5(input_ids=ids, attention_mask=mask).last_hidden_state  # (B, L, 768)
        return feat, (mask == 1)

    n_done = n_skip = n_err = 0
    for video_path in tqdm(my_videos, desc=f"GPU{args.gpu_id}"):
        recs = groups[video_path]
        out_paths = [args.out_dir / f"{r['id']}.selva_sync.npy" for r in recs]
        if args.skip_existing and all(p.exists() for p in out_paths):
            n_skip += len(recs)
            continue
        try:
            video_info = load_video(Path(video_path), DURATION_SEC)
            sync = video_info.sync_frames.to(device, dtype)  # [T, 3, 224, 224]
            bsz = len(recs)
            x = sync.unsqueeze(0).expand(bsz, -1, -1, -1, -1)

            captions = [_caption_of(r["prompt"]) for r in recs]
            with torch.inference_mode():
                text_f, text_mask = encode_text(captions)
                text_f, text_mask = net.prepend_sup_text_tokens(text_f, text_mask)
                feats = net.encode_video_with_sync(x, text_f=text_f,
                                                   text_mask=text_mask)  # (B, S*T, 768)
            for rec, out_path, feat in zip(recs, out_paths, feats):
                feat = pad_rows(feat.float())
                assert feat.shape == (TARGET_SYNC_LEN, SYNC_DIM), feat.shape
                np.save(out_path, feat.cpu().half().numpy())
                n_done += 1
        except Exception as exc:
            log.error("Error on %s (%d tracks): %s", video_path, len(recs), exc)
            n_err += len(recs)

    log.info("[GPU %d] done=%d skipped=%d errors=%d", args.gpu_id, n_done, n_skip, n_err)
    if n_err:
        sys.exit(1)


if __name__ == "__main__":
    main()
