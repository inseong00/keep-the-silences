#!/usr/bin/env python3
"""Foley-Omni selective V2A training (FSDP, LoRA, flow matching, wandb + av-benchmark).

Two per-sample tasks selected by a `task.sep_prob` coin (1.0 = stage1, 0.0 =
stage2, intermediate values = mixture ablations):
    separation (sep): GenCeption-style feed-forward (arXiv:2607.09024) — the
        clean MIXED latent is fed at t=0, one forward pass, and the negated
        output -v_hat is the single-track prediction: loss = MSE(-v_hat, x1).
        (At t=0 the pretrained model's -v_hat ~= its input latent, so the
        prediction starts near the target.)
        Inference is a single forward pass: x1_hat = -model(mixed, t=0). No CFG.
    generation (gen): standard flow matching,
        x_t = (1-s)*x_single + s*eps, v = eps - x_single, 50-step UniPC + CFG.
Validation and av-benchmark evaluation run per subset (val-sep/* and val-gen/*):
same val tracks and the same GT cache; only the sep/gen path differs.

The paper uses full fine-tuning (lora.enable: false in both stage configs).
Optional LoRA (cfg.lora) puts rank-r adapters on every block's attention q/k/v/o
and ffn linears; its saved checkpoints are LoRA-merged (v2st.pth-compatible),
with the raw adapters alongside as *.lora.pth. Gradient dropping (cfg.grad_drop) skips optimizer
steps whose global grad norm spikes above a running-median multiple.

Launch:
    torchrun --nproc_per_node=8 -m train.train --config train/configs/stage1_sep.yaml [key=value ...]

Prerequisites:
    1. python train/prepare_data.py --manifest raw.jsonl --out_dir <data_dir>
    2. (for av-benchmark eval) run train/build_gt_cache.py in the foley-avbench env
    3. pip install wandb  (see train/requirements-train.txt)

Sanity checks:
    - overfit: torchrun ... overfit_single_batch=true max_steps=300 \
          null_video_prob=0 null_text_prob=0 sample_posterior=false
      -> train/loss must collapse toward ~0
    - eval pipeline: torchrun ... debug=true max_steps=12
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import logging
import math
from collections import deque
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# NOTE: never import foley_omni.distributed - its __init__ monkey-patches
# xfuser, which is not installed in this environment.
from diffusers import FlowMatchEulerDiscreteScheduler

from foley_omni.utils.flow_match import FlowMatchScheduler
from foley_omni.utils.fm_solvers import (FlowDPMSolverMultistepScheduler, get_sampling_sigmas,
                                         retrieve_timesteps)
from foley_omni.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from foley_omni.utils.model_loading_utils import (_extract_model_state_dict, init_fusion_score_model,
                                                  init_mmaudio_vae)
from train.dataset import CLIP_SHAPE, SYNC_SHAPE, V2STFeatureDataset, collate_v2st
from train.ema_utils import ShardedPostHocEMA
from train.lora_utils import inject_lora, mark_only_lora_trainable
from train.fsdp_utils import (atomic_torch_save, gather_full_state_dict, load_resume_state,
                              save_full_model_checkpoint, save_resume_state, shard_model)
from train.logging_utils import (Integrator, PartialTimeEstimator, TimeEstimator, WanDBLogger,
                                 info_if_rank_zero)
from train.video_utils import mux_audio_video

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

LATENT_LEN = 314
LATENT_DIM = 20
SAMPLE_RATE = 16000
NUM_TRAIN_TIMESTEPS = 1000
VAL_TIMESTEP_GRID = 8  # fixed timestep ids for low-variance val loss


def setup_distributed():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, local_rank, dist.get_world_size()


def build_model(cfg, local_rank, log):
    model, _, _ = init_fusion_score_model(rank=local_rank, meta_init=True,
                                          sample_rate=cfg.sample_rate)
    try:
        sd = torch.load(cfg.init_checkpoint, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        sd = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=False)
    sd, layout = _extract_model_state_dict(sd)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    info_if_rank_zero(log, f"checkpoint layout={layout}, "
                           f"missing={len(missing)}, unexpected={len(unexpected)}")
    if unexpected:
        info_if_rank_zero(log, f"unexpected keys (first 10): {unexpected[:10]}")

    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    assert not meta_params, (
        f"{len(meta_params)} params not covered by {cfg.init_checkpoint}: {meta_params[:10]}")

    # freqs are plain attributes built on the meta device; rebuild them
    model.set_rope_params()

    if cfg.gradient_checkpointing:
        # WanModel.__init__ force-resets the flag at its end; enable explicitly
        model.audio_model.enable_gradient_checkpointing()
        assert model.audio_model.gradient_checkpointing

    if cfg.lora.enable:
        # after the meta-coverage assert (LoRA params are freshly created on the
        # checkpoint tensors' device) and before FSDP wrapping
        n_layers = inject_lora(model, r=int(cfg.lora.r), alpha=float(cfg.lora.alpha))
        trainable, total = mark_only_lora_trainable(model)
        info_if_rank_zero(log, f"LoRA injected: {n_layers} layers, r={cfg.lora.r}, "
                               f"alpha={cfg.lora.alpha}; trainable {trainable:,}/{total:,} "
                               f"({100 * trainable / total:.2f}%)")

    model.train()
    # every rank loaded identical weights via mmap -> no rank0 broadcast needed
    return shard_model(model, device_id=local_rank, sync_module_states=False)


def build_flow_scheduler(cfg) -> FlowMatchScheduler:
    fm = FlowMatchScheduler(shift=cfg.shift, sigma_min=0.0, extra_one_step=True)
    fm.set_timesteps(NUM_TRAIN_TIMESTEPS, training=True)
    return fm


def move_batch(batch, device):
    return {
        "x1": [u.to(device, non_blocking=True) for u in batch["x1"]],
        "mixed": [u.to(device, non_blocking=True) for u in batch["mixed"]],
        "text": [u.to(device, torch.bfloat16, non_blocking=True) for u in batch["text"]],
        "clip": [u.to(device, torch.bfloat16, non_blocking=True) for u in batch["clip"]],
        "sync": [u.to(device, torch.bfloat16, non_blocking=True) for u in batch["sync"]],
        "ids": batch["ids"],
    }


def active_subsets(cfg):
    """Which val/eval subsets to run: explicit list, or derived from sep_prob."""
    subsets = cfg.task.val_subsets
    if subsets == "auto":
        p = float(cfg.task.sep_prob)
        if p >= 1.0:
            return ["sep"]
        if p <= 0.0:
            return ["gen"]
        return ["sep", "gen"]
    subsets = list(subsets)
    assert subsets and all(s in ("sep", "gen") for s in subsets), subsets
    return subsets


def forward_model(model, x_list, t, text_list, clip_list, sync_list):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, pred = model(
            vid=None,
            audio=x_list,
            t=t,
            vid_context=None,
            audio_context=text_list,
            vid_seq_len=None,
            audio_seq_len=LATENT_LEN,
            clip_features=clip_list,
            sync_features=sync_list,
        )
    return pred


def compute_loss(model, fm, batch, device, cfg, timestep_ids=None, task_mask=None,
                 apply_weight=True):
    """Per-sample task coin over two objectives, one shared forward pass.

    task_mask[i] == True  -> separation, GenCeption feed-forward: the model sees
        the clean mixed latent at t=0 and MSE(-pred, x1) == MSE(pred, -x1) trains
        the negated output to be the single track. No timestep sampling, no bell
        weight (reported sigma is 0 -> bin 0 of the binned-loss histogram).
    task_mask[i] == False -> generation, standard flow matching:
        x_t = (1-s)*x1 + s*eps, target = eps - x1, bell timestep weights.
    apply_weight=False skips the bell weights (validation uses raw MSE: the bell
    weight is exactly 0 at sigma=1, which would zero out val batches that only
    draw the first grid timestep).
    Returns (loss, per_sample_loss, sigma, task_mask)."""
    x1 = torch.stack(batch["x1"]).to(device)  # [B, 314, 20] fp32, single-track target
    bsz = x1.shape[0]
    mixed = torch.stack(batch["mixed"]).to(device)
    noise = torch.randn_like(x1)

    if task_mask is None:
        task_mask = torch.rand(bsz) < float(cfg.task.sep_prob)
    task_mask = task_mask.to(device)
    mask3 = task_mask.view(bsz, 1, 1)

    if timestep_ids is None:
        timestep_ids = torch.randint(0, fm.timesteps.numel(), (bsz,))
    sigma = fm.sigmas[timestep_ids].to(device).view(bsz, 1, 1)  # fp32 (gen only)
    xt = torch.where(mask3, mixed, (1 - sigma) * x1 + sigma * noise).to(torch.bfloat16)
    # sep: MSE(-pred, x1) rewritten as MSE(pred, -x1); gen: velocity eps - x1
    target = torch.where(mask3, -x1, noise - x1)
    t_gen = fm.timesteps[timestep_ids].to(device)  # [B], 0..1000 scale
    t = torch.where(task_mask, torch.zeros_like(t_gen), t_gen)

    pred = forward_model(model, list(xt.unbind(0)), t,
                         batch["text"], batch["clip"], batch["sync"])
    pred = torch.stack(pred).float()

    per_sample = F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2))
    if cfg.use_timestep_weight and apply_weight:
        bell = fm.linear_timesteps_weights[timestep_ids].to(device)
        weighted = per_sample * torch.where(task_mask, torch.ones_like(bell), bell)
    else:
        weighted = per_sample
    sigma_out = torch.where(task_mask, torch.zeros_like(t_gen), sigma.flatten())
    return weighted.mean(), per_sample.detach(), sigma_out.detach(), task_mask


@torch.no_grad()
def validation_pass(model, fm, val_loader, device, cfg, val_integrator, subset):
    """Val loss for one subset: 'sep' (feed-forward at t=0; the timestep grid is
    ignored) or 'gen' (all-noise flow matching over the fixed grid)."""
    model.eval()
    grid = torch.linspace(0, fm.timesteps.numel() - 1, VAL_TIMESTEP_GRID).long()
    rank_offset = dist.get_rank()  # spread grid coverage across ranks
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device)
    torch.manual_seed(cfg.seed)  # fixed noise + fixed timesteps -> comparable val loss
    for i, batch in enumerate(val_loader):
        batch = move_batch(batch, device)
        bsz = len(batch["x1"])
        ids = grid[(torch.arange(bsz) + i * bsz + rank_offset) % len(grid)]
        mask = torch.full((bsz,), subset == "sep", dtype=torch.bool)
        loss, per_sample, sigma, _ = compute_loss(model, fm, batch, device, cfg,
                                                  timestep_ids=ids, task_mask=mask,
                                                  apply_weight=False)
        val_integrator.add_dict({"loss": loss})
        val_integrator.add_binned_tensor("binned_loss", per_sample, sigma)
    torch.random.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(cuda_state, device)
    model.train()


def get_sampling_scheduler(cfg, device):
    """Mirror of FoleyOmniEngine.get_scheduler_time_steps (avoids importing
    fusion_engine, which pulls optimum.quanto and loads yaml at import)."""
    steps = int(cfg.eval.sample_steps)
    solver = cfg.eval.solver_name
    shift = float(cfg.shift)
    if solver == "unipc":
        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=NUM_TRAIN_TIMESTEPS,
                                                shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(steps, device=device, shift=shift)
        timesteps = scheduler.timesteps
    elif solver == "dpm++":
        scheduler = FlowDPMSolverMultistepScheduler(num_train_timesteps=NUM_TRAIN_TIMESTEPS,
                                                    shift=1, use_dynamic_shifting=False)
        timesteps, _ = retrieve_timesteps(scheduler, device=device,
                                          sigmas=get_sampling_sigmas(steps, shift))
    elif solver == "euler":
        scheduler = FlowMatchEulerDiscreteScheduler(shift=shift)
        timesteps, _ = retrieve_timesteps(scheduler, steps, device=device)
    else:
        raise NotImplementedError(f"Unsupported solver: {solver}")
    return scheduler, timesteps


@torch.no_grad()
def sample_batch(model, cfg, device, init, text_list, clip_list, sync_list, neg_text,
                 subset="gen"):
    """subset='sep': GenCeption feed-forward — init is the clean MIXED latent,
    one forward pass at t=0, the negated output IS the single-track latent.
    No CFG, no solver (neg_text is unused on this path).
    subset='gen': CFG sampling, mirroring inference_v2st.py (pos vs
    negative-prompt + zeroed clip/sync); init is Gaussian noise at sigma=1.
    Returns final latents [B, 314, 20]."""
    bsz = init.shape[0]
    if subset == "sep":
        t = torch.zeros(bsz, device=device)
        pred = forward_model(model, list(init.unbind(0)), t,
                             text_list, clip_list, sync_list)
        return -torch.stack(pred)

    scheduler, timesteps = get_sampling_scheduler(cfg, device)
    guidance = float(cfg.eval.guidance_scale)

    zero_clip = torch.zeros(CLIP_SHAPE, device=device, dtype=torch.bfloat16)
    zero_sync = torch.zeros(SYNC_SHAPE, device=device, dtype=torch.bfloat16)
    neg_text_list = [neg_text] * bsz

    x = init
    for t_a in timesteps:
        t = torch.full((bsz,), t_a, device=device)
        pred_pos = forward_model(model, list(x.unbind(0)), t, text_list, clip_list, sync_list)
        pred_neg = forward_model(model, list(x.unbind(0)), t, neg_text_list,
                                 [zero_clip] * bsz, [zero_sync] * bsz)
        guided = torch.stack(pred_neg) + guidance * (torch.stack(pred_pos) - torch.stack(pred_neg))
        x = scheduler.step(guided, t_a, x, return_dict=False)[0]
    return x


@torch.no_grad()
def inference_pass(model, vae, eval_dataset, neg_text, device, cfg, log, it, rank,
                   world_size, save_eval, subset):
    """Every rank generates its strided share of the val split and writes
    <run_dir>/val-<subset>/<iter>/<id>.flac (flat stems = av_bench pairing keys).
    subset='sep' is a single feed-forward pass on the mixed latent;
    subset='gen' samples from per-rank seeded noise. All ranks must participate
    (FSDP collectives). The first `eval.preview_videos` dataset indices also get
    a GT-video + generated-audio mp4 under val-<subset>-video/<iter>/.
    Returns the audio dir."""
    model.eval()
    iter_naming = f"{it:09d}" if save_eval else "val-cache"
    out_subdir = Path(f"val-{subset}")

    n_total = min(len(eval_dataset), int(cfg.eval.max_eval_samples))
    my_indices = list(range(rank, n_total, world_size))
    n_preview = int(cfg.eval.get("preview_videos", 0))
    gt_video_dir = Path(cfg.data_dir) / "val_gt_video"
    bsz = int(cfg.eval.batch_size)
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed * 1000 + rank)

    audio_dir = None
    first_logged = False
    for chunk_start in range(0, len(my_indices), bsz):
        chunk = my_indices[chunk_start:chunk_start + bsz]
        items = [eval_dataset[i] for i in chunk]
        text_list = [u["text"].to(device, torch.bfloat16) for u in items]
        clip_list = [u["clip"].to(device, torch.bfloat16) for u in items]
        sync_list = [u["sync"].to(device, torch.bfloat16) for u in items]

        if subset == "sep":
            init = torch.stack([u["mixed"] for u in items]).to(device, torch.bfloat16)
        else:
            init = torch.randn(len(items), LATENT_LEN, LATENT_DIM,
                               generator=generator).to(device, torch.bfloat16)
        latents = sample_batch(model, cfg, device, init, text_list, clip_list, sync_list,
                               neg_text, subset=subset)

        wavs = vae.wrapped_decode(latents.transpose(1, 2))  # [B, 1, N]
        wavs = wavs.squeeze(1).float().cpu()[:, :int(cfg.eval.audio_length * SAMPLE_RATE)]

        for idx, item, wav in zip(chunk, items, wavs):
            audio_dir = log.log_audio(iter_naming, item["id"], wav.unsqueeze(0), it=None,
                                      subdir=out_subdir, sample_rate=SAMPLE_RATE)
            if rank == 0 and not first_logged:
                log.log_audio(f"val-{subset}-sample", item["id"], wav.unsqueeze(0), it=it,
                              sample_rate=SAMPLE_RATE)
                first_logged = True

            # preview mp4 for the first `preview_videos` dataset indices (a fixed
            # set across rounds and runs, so they can be compared side by side)
            if save_eval and idx < n_preview:
                video_path = (Path(log.run_dir) / f"val-{subset}-video" / iter_naming /
                              f"{item['id']}.mp4")
                ok = mux_audio_video(gt_video_dir / f"{item['id']}.mp4",
                                     audio_dir / f"{item['id']}.flac",
                                     video_path, float(cfg.eval.audio_length))
                if ok and rank == 0 and idx == 0:
                    log.log_video(f"val-{subset}-video", item["id"], video_path, it)

    model.train()
    if audio_dir is None:  # this rank had no items; reconstruct the shared path
        audio_dir = Path(log.run_dir) / out_subdir / iter_naming
    return audio_dir


def run_avbench_eval(log, audio_dir, it, cfg, prefix):
    """rank0 only: evaluate generated flacs in a subprocess running in the
    foley-avbench env (separate dependency pins from the training env). Non-fatal.
    Metrics land in wandb as <prefix>/<metric> (e.g. val-sep/FD-PANN)."""
    torch.cuda.empty_cache()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        output_json = Path(tmp.name)
    cmd = [
        str(cfg.eval.python), str(REPO_ROOT / "train" / "evaluate_avbench.py"),
        "--pred_dir", str(audio_dir),
        "--gt_cache", str(cfg.eval.gt_cache),
        "--audio_length", str(cfg.eval.audio_length),
        "--output_json", str(output_json),
    ]
    # ΔdB_act-inact, only if an activity-interval annotation exists for the val split
    intervals = cfg.eval.get("intervals")
    if intervals and Path(intervals).is_file():
        cmd += ["--intervals", str(intervals)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            log.warning(f"av-benchmark eval ({prefix}) failed (rc={result.returncode}):\n"
                        f"{result.stderr[-2000:]}")
            return
        with open(output_json) as f:
            metrics = json.load(f)
        for k, v in metrics.items():
            log.log_scalar(f"{prefix}/{k}", v, it)
            log.info(f"{prefix}/{k:<24}: {v:.6f}")
    except subprocess.TimeoutExpired:
        log.warning(f"av-benchmark eval ({prefix}) timed out after 1h")
    except Exception as e:
        log.warning(f"av-benchmark eval ({prefix}) error: {e}")
    finally:
        output_json.unlink(missing_ok=True)


def log_extra_samples(model, vae, batch, neg_text, device, cfg, log, it, rank):
    """GT single-track decode + one sep (feed-forward) and one gen (CFG-sampled)
    clip from the first item of the current batch (all ranks must run the
    sampled forwards: FSDP collectives). Only rank0's wandb uploads."""
    try:
        x1_gt = batch["x1"][0].to(device)
        gt_wav = vae.wrapped_decode(x1_gt.T.unsqueeze(0).to(torch.bfloat16))
        gt_wav = gt_wav.squeeze().float().cpu()[:int(cfg.eval.audio_length * SAMPLE_RATE)]
        if rank == 0:
            log.log_audio("train", f"audio-gt-r{rank}", gt_wav.unsqueeze(0), it=it,
                          sample_rate=SAMPLE_RATE)

        model.eval()
        conds = ([batch["text"][0]], [batch["clip"][0]], [batch["sync"][0]])
        inits = {
            "sep": batch["mixed"][0].to(device, torch.bfloat16).unsqueeze(0),
            "gen": torch.randn(1, LATENT_LEN, LATENT_DIM, device=device,
                               dtype=torch.bfloat16),
        }
        for subset in active_subsets(cfg):
            latents = sample_batch(model, cfg, device, inits[subset], *conds, neg_text,
                                   subset=subset)
            wav = vae.wrapped_decode(latents.transpose(1, 2)).squeeze().float().cpu()
            wav = wav[:int(cfg.eval.audio_length * SAMPLE_RATE)]
            if rank == 0:
                log.log_audio("train", f"audio-{subset}-r{rank}", wav.unsqueeze(0), it=it,
                              sample_rate=SAMPLE_RATE)
    except Exception as e:
        if cfg.debug:
            raise
        log.warning(f"log_extra_samples failed at it={it}: {e}")
    finally:
        model.train()


def build_lr_scheduler(optimizer, cfg):
    warmup = max(int(cfg.warmup_steps), 1)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        if cfg.lr_schedule == "cosine":
            progress = (step - warmup) / max(cfg.max_steps - warmup, 1)
            floor = cfg.lr_min / cfg.lr
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "train" / "configs" / "stage1_sep.yaml"))
    args, overrides = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))

    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    if cfg.debug:
        cfg.log_text_interval = 1
        cfg.val_interval = 5
        cfg.eval_interval = 10
        cfg.save_eval_interval = 10
        cfg.ckpt_interval = 10
        cfg.log_extra_interval = 5
        cfg.ema.checkpoint_every = 5
        cfg.eval.max_eval_samples = min(int(cfg.eval.max_eval_samples), 16)

    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(stream=sys.stdout)])
    run_dir = Path(cfg.output_dir)
    log = WanDBLogger(cfg.exp_id, run_dir, logging.getLogger(),
                      is_rank0=(rank == 0),
                      wandb_project=cfg.wandb.project,
                      wandb_entity=cfg.wandb.entity,
                      wandb_mode=cfg.wandb.mode,
                      wandb_tags=list(cfg.wandb.tags),
                      wandb_config=OmegaConf.to_container(cfg, resolve=True))
    log.batch_timer = TimeEstimator(cfg.max_steps, cfg.log_text_interval)
    log.data_timer = PartialTimeEstimator(cfg.max_steps, 1, ema_alpha=0.9)

    info_if_rank_zero(log, f"config: {OmegaConf.to_yaml(cfg)}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    # --- data ---
    data_dir = Path(cfg.data_dir)
    train_ds = V2STFeatureDataset(data_dir, split="train",
                                  null_video_prob=cfg.null_video_prob,
                                  null_text_prob=cfg.null_text_prob,
                                  sample_posterior=cfg.sample_posterior,
                                  apply_cfg_dropout=True,
                                  sync_feature=cfg.sync_feature)
    try:
        val_ds = V2STFeatureDataset(data_dir, split="val",
                                    sample_posterior=False, apply_cfg_dropout=False,
                                    sync_feature=cfg.sync_feature)
    except ValueError:
        val_ds = None
        info_if_rank_zero(log, "no val split found; validation and eval are disabled")

    train_sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size_per_gpu,
                              sampler=train_sampler, num_workers=cfg.num_workers,
                              collate_fn=collate_v2st, persistent_workers=cfg.num_workers > 0)
    if val_ds is not None:
        val_sampler = DistributedSampler(val_ds, shuffle=False, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size_per_gpu,
                                sampler=val_sampler, num_workers=2, collate_fn=collate_v2st)
    info_if_rank_zero(log, f"train samples: {len(train_ds)}, "
                           f"val samples: {len(val_ds) if val_ds else 0}")

    neg_text = torch.from_numpy(
        np.load(data_dir / "negative_text.npy").copy()).to(device, torch.bfloat16)

    # --- model / optim ---
    model = build_model(cfg, local_rank, log)
    fm = build_flow_scheduler(cfg)
    # alpha/r for merging LoRA into saved checkpoints (None = no LoRA = full FT)
    lora_scale = float(cfg.lora.alpha) / float(cfg.lora.r) if cfg.lora.enable else None
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert trainable_params, "no trainable parameters"
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, betas=tuple(cfg.betas),
                                  weight_decay=cfg.weight_decay, eps=1e-8)
    lr_scheduler = build_lr_scheduler(optimizer, cfg)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable_params)
    info_if_rank_zero(log, f"model wrapped in FSDP; params/rank (sharded): {n_params:,} "
                           f"(trainable: {n_train:,})")

    # post-hoc EMA (Karras): per-rank sharded, snapshots gathered on rank0
    ema = None
    if cfg.ema.enable:
        ema = ShardedPostHocEMA(model,
                                sigma_rels=list(cfg.ema.sigma_rels),
                                update_every=int(cfg.ema.update_every),
                                checkpoint_folder=run_dir / "ema_ckpts",
                                rank=rank)
        info_if_rank_zero(log, f"post-hoc EMA enabled: sigma_rels={list(cfg.ema.sigma_rels)}, "
                               f"snapshot every {cfg.ema.checkpoint_every} steps")

    step = 0
    if cfg.resume:
        step = load_resume_state(model, optimizer, lr_scheduler, cfg.resume)
        if ema is not None:
            ema_path = Path(cfg.resume) / f"ema_rank{rank}.pth"
            if ema_path.exists():
                ema.load_state_dict(torch.load(ema_path, map_location="cpu",
                                               weights_only=True))
                info_if_rank_zero(log, f"EMA state resumed (step {ema.step})")
            else:
                info_if_rank_zero(log, "no EMA state in resume dir; EMA restarts from "
                                       "current weights")
        info_if_rank_zero(log, f"resumed at step {step}")

    # frozen VAE + BigVGAN for decoding sampled latents (small; not sharded)
    vae = None
    if val_ds is not None or cfg.log_extra_interval > 0:
        vae = init_mmaudio_vae(cfg.ckpt_dir, local_rank,
                               sample_rate=cfg.sample_rate).bfloat16().eval()

    train_integrator = Integrator(log, distributed=True)
    val_integrator = Integrator(log, distributed=True)

    eval_enabled = bool(cfg.eval.enabled) and val_ds is not None

    # per-rank data seeds after the deterministic setup above
    np.random.seed(cfg.seed + rank * 1000)
    random.seed(cfg.seed + rank * 1000)
    torch.manual_seed(cfg.seed + rank * 1000)

    grad_accum = max(int(cfg.grad_accum_steps), 1)
    # gradient dropping (GenCeption): skip optimizer steps whose global grad
    # norm spikes above multiplier x running-median of recently ACCEPTED norms.
    # clip_grad_norm_ returns the same pre-clip global norm on every rank, so
    # all ranks take the same branch deterministically.
    gd = cfg.grad_drop
    gnorm_hist = deque(maxlen=int(gd.window))
    n_grad_dropped = 0
    # per-step grad-norm record (rank0; norm is identical on every rank): the
    # 50-step wandb mean hides the tail, but fixed drop thresholds must be set
    # from the per-step distribution -- see outputs/<exp>/grad_norms.csv
    gnorm_csv = None
    if rank == 0:
        gnorm_csv_path = run_dir / "grad_norms.csv"
        write_header = not gnorm_csv_path.exists()
        gnorm_csv = open(gnorm_csv_path, "a")
        if write_header:
            gnorm_csv.write("step,grad_norm,dropped\n")
    consecutive_drops = 0  # self-lock guard: accepted-only history never adapts if
    # every step is dropped, so after max_consecutive drops the step is force-
    # accepted (and its norm enters the history), letting the median catch up.
    # steps whose state the in-loop hooks already persisted -- the finally block
    # is only a safety net for off-grid exits and must not redo their work
    saved_ckpt_step = saved_ema_step = -1
    overfit_batch = None
    epoch = step * grad_accum // max(len(train_loader), 1)
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    # per-task loss accumulators (see split logging in the loop)
    split_acc = {k: torch.zeros((), device=device)
                 for k in ("sep_sum", "sep_cnt", "gen_sum", "gen_cnt")}

    info_if_rank_zero(log, "starting training")
    log.data_timer.start()
    try:
        while step < cfg.max_steps:
            train_sampler.set_epoch(epoch)
            epoch += 1
            for batch in train_loader:
                if cfg.overfit_single_batch:
                    if overfit_batch is None:
                        overfit_batch = batch
                    batch = overfit_batch
                batch = move_batch(batch, device)
                log.data_timer.end()

                micro += 1
                is_step = (micro % grad_accum == 0)
                if grad_accum > 1 and not is_step:
                    with model.no_sync():
                        loss, per_sample, sigma, task_mask = compute_loss(
                            model, fm, batch, device, cfg)
                        (loss / grad_accum).backward()
                else:
                    loss, per_sample, sigma, task_mask = compute_loss(
                        model, fm, batch, device, cfg)
                    (loss / grad_accum).backward()

                train_integrator.add_dict({"loss": loss.detach()})
                train_integrator.add_binned_tensor("binned_loss", per_sample, sigma)
                # per-task split (unweighted MSE); accumulated manually because a
                # rank can see zero samples of one task in an interval, which
                # would desync the Integrator's collectives
                split_acc["sep_sum"] += per_sample[task_mask].sum()
                split_acc["sep_cnt"] += task_mask.sum()
                split_acc["gen_sum"] += per_sample[~task_mask].sum()
                split_acc["gen_cnt"] += (~task_mask).sum()

                if not is_step:
                    log.data_timer.start()
                    continue

                grad_norm = model.clip_grad_norm_(cfg.max_grad_norm)
                gnorm = float(grad_norm)
                drop = False
                if gd.enable:
                    if not math.isfinite(gnorm):
                        drop = True  # never force-accept a non-finite norm
                    elif gd.mode == "fixed":
                        # stationary-free: no history, no force-accept needed
                        drop = gnorm > float(gd.fixed_threshold)
                    elif gd.mode == "dynamic":
                        if (step >= int(gd.warmup_exempt_steps)
                                and len(gnorm_hist) >= int(gd.min_history)
                                and gnorm > float(gd.multiplier) * float(np.median(gnorm_hist))):
                            if consecutive_drops >= int(gd.max_consecutive):
                                info_if_rank_zero(
                                    log, f"step {step + 1}: grad norm {gnorm:.3f} still over "
                                         f"threshold after {consecutive_drops} consecutive "
                                         f"drops; force-accepting (median catches up)")
                            else:
                                drop = True
                    else:
                        raise ValueError(f"unknown grad_drop.mode: {gd.mode!r}")
                if drop:
                    n_grad_dropped += 1
                    consecutive_drops += 1
                    info_if_rank_zero(log, f"step {step + 1}: grad norm {gnorm:.3f} over "
                                           f"threshold; dropping this batch "
                                           f"(total dropped: {n_grad_dropped})")
                else:
                    consecutive_drops = 0
                    if math.isfinite(gnorm):
                        gnorm_hist.append(gnorm)  # accepted norms only
                    optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if gnorm_csv is not None:
                    gnorm_csv.write(f"{step},{gnorm:.6f},{int(drop)}\n")
                    gnorm_csv.flush()

                if ema is not None and step >= cfg.ema.start and not drop:
                    ema.update()

                train_integrator.add_scalar("grad_norm", grad_norm)
                if step % cfg.log_text_interval == 0 and rank == 0:
                    log.log_scalar("train/grad_dropped_total", n_grad_dropped, step)

                if step % cfg.log_text_interval == 0:
                    train_integrator.add_scalar("lr", lr_scheduler.get_last_lr()[0])
                    train_integrator.finalize("train", step)
                    train_integrator.reset_except_hooks()
                    # all-reduce the per-task split (all ranks always participate)
                    packed = torch.stack([split_acc["sep_sum"], split_acc["sep_cnt"],
                                          split_acc["gen_sum"], split_acc["gen_cnt"]])
                    dist.all_reduce(packed)
                    if rank == 0:
                        sep_sum, sep_cnt, gen_sum, gen_cnt = packed.tolist()
                        if sep_cnt > 0:
                            log.log_scalar("train/loss_sep", sep_sum / sep_cnt, step)
                        if gen_cnt > 0:
                            log.log_scalar("train/loss_gen", gen_sum / gen_cnt, step)
                    for k in split_acc:
                        split_acc[k].zero_()

                if vae is not None and cfg.log_extra_interval > 0 \
                        and step % cfg.log_extra_interval == 0:
                    log_extra_samples(model, vae, batch, neg_text, device, cfg, log,
                                      step, rank)

                if val_ds is not None and step % cfg.val_interval == 0:
                    for subset in active_subsets(cfg):
                        info_if_rank_zero(log, f"step {step}: validating ({subset})")
                        validation_pass(model, fm, val_loader, device, cfg,
                                        val_integrator, subset)
                        dist.barrier()
                        val_integrator.finalize(f"val-{subset}", step, ignore_timer=True)
                        val_integrator.reset_except_hooks()

                if eval_enabled and step % cfg.eval_interval == 0:
                    save_eval = step % cfg.save_eval_interval == 0
                    for subset in active_subsets(cfg):
                        info_if_rank_zero(
                            log, f"step {step}: generating ({subset}) for av-benchmark eval")
                        audio_dir = inference_pass(model, vae, val_ds, neg_text, device,
                                                   cfg, log, step, rank, world_size,
                                                   save_eval, subset)
                        dist.barrier()
                        if rank == 0:
                            run_avbench_eval(log, audio_dir, step, cfg,
                                             prefix=f"val-{subset}")
                        dist.barrier()

                if ema is not None and step % cfg.ema.checkpoint_every == 0:
                    info_if_rank_zero(log, f"step {step}: saving EMA snapshots")
                    ema.checkpoint(model, gather_full_state_dict)
                    saved_ema_step = step

                # ckpt_interval null -> no periodic saves; the finally block still
                # writes the final checkpoint + resume state on exit
                if cfg.ckpt_interval and step % cfg.ckpt_interval == 0:
                    save_full_model_checkpoint(model, run_dir / f"model_step{step}.pth",
                                               lora_scale=lora_scale)
                    save_resume_state(model, optimizer, lr_scheduler, step,
                                      run_dir / "resume_latest")
                    if ema is not None:
                        atomic_torch_save(ema.state_dict(),
                                          run_dir / "resume_latest" / f"ema_rank{rank}.pth")
                    saved_ckpt_step = step

                log.data_timer.start()
                if step >= cfg.max_steps:
                    break
    except Exception as e:
        log.error(f"error at step {step}: {e}")
        raise
    finally:
        if step > 0 and not cfg.debug:
            # Skip whatever the in-loop hooks already wrote for this step: when the
            # intervals divide max_steps evenly, redoing it costs ~15 min and ~210GB
            # of identical bytes. Gate on what actually completed (not on step %
            # interval) so a crash mid-save still gets a full safety-net write.
            final_path = run_dir / f"model_step{step}_final.pth"
            if saved_ckpt_step == step:
                if rank == 0 and not final_path.exists():
                    final_path.symlink_to(f"model_step{step}.pth")
            else:
                save_full_model_checkpoint(model, final_path, lora_scale=lora_scale)
                save_resume_state(model, optimizer, lr_scheduler, step,
                                  run_dir / "resume_latest")
                if ema is not None:
                    atomic_torch_save(ema.state_dict(),
                                      run_dir / "resume_latest" / f"ema_rank{rank}.pth")
            if ema is not None:
                if saved_ema_step != step:
                    ema.checkpoint(model, gather_full_state_dict)
                merge_hint = (f" --base_checkpoint {cfg.init_checkpoint}"
                              f" --lora_scale {lora_scale}") if lora_scale is not None else ""
                info_if_rank_zero(
                    log, "final EMA snapshot saved; synthesize with: python "
                         f"train/synthesize_ema.py --exp_id {run_dir} "
                         f"--sigma_rel 0.05 --output {run_dir / 'model_ema_final.pth'}"
                         f"{merge_hint}")

    info_if_rank_zero(log, f"training complete at step {step}")
    log.complete()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
