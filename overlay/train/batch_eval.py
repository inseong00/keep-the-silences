#!/usr/bin/env python3
"""Test-set audio generation for held-out evaluation .

Single-GPU per process; run one process per GPU with different --gpu_id
(no torchrun/FSDP — the 5.5B model fits on one A100 in bf16):

    for i in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$i python train/batch_eval.py \
          --checkpoint outputs/stage2_gen/model_ema_final.pth \
          --data_dir data/stems --subset both \
          --output_dir outputs/eval_test/stage2_gen \
          --gpu_id $i --num_gpus 8 &
    done; wait

Reads records with "split": "test" from <data_dir>/manifest.jsonl (precomputed
features from train/prepare_data.py) and writes flat <id>.flac files:

    <output_dir>/sep/audio/<id>.flac   feed-forward: -model(mixed, t=0)  (separation)
    <output_dir>/gen/audio/<id>.flac   x(sigma=1) = seeded noise, CFG    (generation)

Metrics are then computed in the foley-avbench env with the SAME script the trainer
uses (cache extraction + av_bench.evaluate):

    # once: build the test GT cache
    $AVBENCH_PYTHON train/build_gt_cache.py \
        --gt_audio_dir data/stems/test_gt_audio \
        --gt_video_dir data/stems/test_gt_video \
        --output data/stems/eval_cache/test --audio_length 10

    # per subset
    $AVBENCH_PYTHON train/evaluate_avbench.py \
        --pred_dir outputs/eval_test/stage2_gen/gen/audio \
        --gt_cache data/stems/eval_cache/test \
        --audio_length 10 --output_json outputs/eval_test/stage2_gen/gen/metrics.json
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
from omegaconf import OmegaConf
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from foley_omni.utils.model_loading_utils import (_extract_model_state_dict,  # noqa: E402
                                                  init_fusion_score_model, init_mmaudio_vae)
from train.dataset import V2STFeatureDataset  # noqa: E402
from train.train import LATENT_DIM, LATENT_LEN, SAMPLE_RATE, sample_batch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
log = logging.getLogger(__name__)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def build_model(checkpoint, device):
    model, _, _ = init_fusion_score_model(rank=0, meta_init=True, sample_rate=SAMPLE_RATE)
    if str(checkpoint).endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(str(checkpoint), device="cpu")
    else:
        try:
            sd = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        except Exception:
            sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd, layout = _extract_model_state_dict(sd)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    log.info("checkpoint layout=%s missing=%d unexpected=%d", layout, len(missing),
             len(unexpected))
    meta = [n for n, p in model.named_parameters() if p.is_meta]
    assert not meta, f"params not covered by {checkpoint}: {meta[:10]}"
    model.set_rope_params()
    return model.to(torch.bfloat16).to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="EMA-synthesized weights: .safetensors (released) or v2st-format .pth")
    parser.add_argument("--data_dir", type=Path, required=True,
                        help="prepare_data.py output dir")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--subset", choices=["sep", "gen", "both"], default="both",
                        help="sep: mixed latent init / gen: noise init")
    parser.add_argument("--split", default="test")
    parser.add_argument("--sync_feature", default="sync", choices=["sync", "selva_sync"],
                        help="manifest column for sync features (must match training)")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--solver_name", default="unipc", choices=["unipc", "dpm++", "euler"])
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_skip_existing", action="store_false", dest="skip_existing")
    args = parser.parse_args()

    device = torch.device("cuda")
    subsets = ["sep", "gen"] if args.subset == "both" else [args.subset]

    # minimal cfg for train.sample_batch (mirrors the trainer's eval sampling)
    cfg = OmegaConf.create({
        "shift": args.shift,
        "eval": {"sample_steps": args.sample_steps, "solver_name": args.solver_name,
                 "guidance_scale": args.guidance_scale},
    })

    dataset = V2STFeatureDataset(args.data_dir, split=args.split,
                                 sample_posterior=False, apply_cfg_dropout=False,
                                 sync_feature=args.sync_feature)
    my_indices = list(range(args.gpu_id, len(dataset), args.num_gpus))
    log.info("[GPU %d/%d] %d/%d '%s' tracks, subsets=%s",
             args.gpu_id, args.num_gpus, len(my_indices), len(dataset), args.split, subsets)

    neg_text = torch.from_numpy(
        np.load(args.data_dir / "negative_text.npy").copy()).to(device, torch.bfloat16)

    model = build_model(args.checkpoint, device)
    vae = init_mmaudio_vae(str(REPO_ROOT / "ckpts"), 0,
                           sample_rate=SAMPLE_RATE).bfloat16().eval()

    target_len = int(args.duration * SAMPLE_RATE)
    for subset in subsets:
        audio_dir = args.output_dir / subset / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        # gen noise deterministic per (seed, gpu) — same recipe as the trainer
        generator = torch.Generator(device="cpu").manual_seed(args.seed * 1000 + args.gpu_id)

        skipped = errors = 0
        for chunk_start in tqdm(range(0, len(my_indices), args.batch_size),
                                desc=f"GPU{args.gpu_id}:{subset}"):
            chunk = my_indices[chunk_start:chunk_start + args.batch_size]
            items = [dataset[i] for i in chunk]
            out_paths = [audio_dir / f"{u['id']}.flac" for u in items]
            if args.skip_existing and all(p.exists() for p in out_paths):
                skipped += len(items)
                continue
            try:
                text_list = [u["text"].to(device, torch.bfloat16) for u in items]
                clip_list = [u["clip"].to(device, torch.bfloat16) for u in items]
                sync_list = [u["sync"].to(device, torch.bfloat16) for u in items]

                if subset == "sep":
                    init = torch.stack([u["mixed"] for u in items]).to(device, torch.bfloat16)
                else:
                    init = torch.randn(len(items), LATENT_LEN, LATENT_DIM,
                                       generator=generator).to(device, torch.bfloat16)

                latents = sample_batch(model, cfg, device, init, text_list, clip_list,
                                       sync_list, neg_text, subset=subset)
                wavs = vae.wrapped_decode(latents.transpose(1, 2))  # [B, 1, N]
                wavs = wavs.squeeze(1).float().cpu()[:, :target_len]

                for wav, out_path in zip(wavs, out_paths):
                    torchaudio.save(str(out_path), wav.unsqueeze(0),
                                    sample_rate=SAMPLE_RATE, channels_first=True)
            except Exception as e:
                log.error("Error on batch %s: %s", [p.stem for p in out_paths], e)
                errors += 1

        log.info("[GPU %d] %s done: skipped=%d, errors=%d -> %s",
                 args.gpu_id, subset, skipped, errors, audio_dir)


if __name__ == "__main__":
    main()
