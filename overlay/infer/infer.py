#!/usr/bin/env python3
"""Step 2 of inference: generate the requested source's stem for a video.

RUN IN THE `foley-omni` ENV. Needs the text-conditioned sync features from
infer/extract_textsynch.py (step 1, foley-avbench env); infer/run_example.sh
runs both steps.

    python infer/infer.py \
        --video examples/clip.mp4 --prompt "Golf swing and impact" \
        --sync_features outputs/infer/clip.textsynch.npy \
        --checkpoint ckpts/keep-the-silences/keep-the-silences-stage2-text.safetensors \
        --output outputs/infer/clip.wav [--mux outputs/infer/clip.mp4]

The conditioning is computed exactly as for training (train/prepare_data.py):
umT5-XXL embedding of "[AUDIO_CAPTION]<prompt>[END_AUDIO_CAPTION]", CLIP features
of the first 10 s of video, and the TextSynch features. Sampling matches the
evaluation in the paper (train/batch_eval.py): 50-step UniPC, shift 5, CFG 5
against the negative prompt with zeroed video features, seeded Gaussian init.
"""

import argparse
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "mmaudio"))

from foley_omni.utils.model_loading_utils import init_mmaudio_vae, init_text_model  # noqa: E402
from train.batch_eval import build_model  # noqa: E402
from train.prepare_data import (DEFAULT_NEGATIVE_PROMPT, DURATION_SEC,  # noqa: E402
                                TARGET_CLIP_LEN, pad_or_truncate_rows)
from train.train import LATENT_DIM, LATENT_LEN, SAMPLE_RATE, sample_batch  # noqa: E402
from train.video_utils import mux_audio_video  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
log = logging.getLogger(__name__)

DEFAULT_CKPT = "ckpts/keep-the-silences/keep-the-silences-stage2-text.safetensors"


def tagged(prompt: str) -> str:
    """Training prompts are '[AUDIO_CAPTION]...[END_AUDIO_CAPTION]'; wrap a plain caption."""
    return prompt if re.search(r"\[[A-Z_]+\]", prompt) else f"[AUDIO_CAPTION]{prompt}[END_AUDIO_CAPTION]"


def as_bf16(x: torch.Tensor, device) -> torch.Tensor:
    # same fp16 storage round trip as the precomputed training/eval features
    return x.half().float().to(device, torch.bfloat16)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True, help="description of the target source")
    parser.add_argument("--sync_features", type=Path, required=True,
                        help="[240, 768] .npy from infer/extract_textsynch.py (same video + prompt)")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / DEFAULT_CKPT)
    parser.add_argument("--output", type=Path, required=True, help=".wav or .flac")
    parser.add_argument("--mux", type=Path, default=None, help="optional .mp4 with the generated audio")
    parser.add_argument("--ckpt_dir", type=Path, default=REPO_ROOT / "ckpts",
                        help="Foley-Omni base assets (VAE, umT5, CLIP, Synchformer)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE_PROMPT)
    args = parser.parse_args()

    device = torch.device("cuda", 0)   # select the GPU with CUDA_VISIBLE_DEVICES
    torch.cuda.set_device(device)
    ckpt_dir = str(args.ckpt_dir)

    # --- conditioning -------------------------------------------------------
    from mmaudio.eval_utils import load_video
    from mmaudio.model.utils.features_utils import FeaturesUtils

    prompt = tagged(args.prompt)
    t5 = init_text_model(ckpt_dir, 0)
    text_emb, neg_emb = t5([prompt, args.negative_prompt], device)
    text, neg_text = as_bf16(text_emb, device), as_bf16(neg_emb, device)
    del t5
    torch.cuda.empty_cache()

    visual = FeaturesUtils(tod_vae_ckpt=None, enable_conditions=True, bigvgan_vocoder_ckpt=None,
                           synchformer_ckpt=os.path.join(ckpt_dir, "mmaudio/ext_weights/synchformer_state_dict.pth"),
                           mode="16k", need_vae_encoder=False).eval().to(device)
    video_info = load_video(args.video, DURATION_SEC)
    clip = visual.encode_video_with_clip(video_info.clip_frames.unsqueeze(0).to(device))[0]
    clip = as_bf16(pad_or_truncate_rows(clip, TARGET_CLIP_LEN, "clip", args.video.stem), device)
    duration = min(float(video_info.duration_sec), DURATION_SEC)
    del visual
    torch.cuda.empty_cache()

    sync = torch.from_numpy(np.load(args.sync_features)).float()
    assert sync.shape == (240, 768), f"{args.sync_features}: {tuple(sync.shape)} != (240, 768)"
    sync = sync.to(device, torch.bfloat16)

    # --- generation ---------------------------------------------------------
    model = build_model(args.checkpoint, device)
    vae = init_mmaudio_vae(ckpt_dir, 0, sample_rate=SAMPLE_RATE).bfloat16().eval()
    cfg = OmegaConf.create({"shift": 5.0, "eval": {"sample_steps": args.sample_steps,
                                                   "solver_name": "unipc",
                                                   "guidance_scale": args.guidance_scale}})
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    init = torch.randn(1, LATENT_LEN, LATENT_DIM, generator=generator).to(device, torch.bfloat16)
    latents = sample_batch(model, cfg, device, init, [text], [clip], [sync], neg_text, subset="gen")
    wav = vae.wrapped_decode(latents.transpose(1, 2)).squeeze(1).float().cpu()
    wav = wav[:, :int(duration * SAMPLE_RATE)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(args.output), wav, sample_rate=SAMPLE_RATE, channels_first=True)
    log.info("saved %s (%.2f s)", args.output, wav.shape[1] / SAMPLE_RATE)
    if args.mux is not None:
        ok = mux_audio_video(args.video, args.output, args.mux, duration)
        log.info("mux %s: %s", args.mux, "ok" if ok else "FAILED (ffmpeg)")


if __name__ == "__main__":
    main()
