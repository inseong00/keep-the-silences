"""FSDP helpers for Foley-Omni fine-tuning.

`shard_model` is copied from foley_omni/distributed/fsdp.py (that package
cannot be imported: its __init__ monkey-patches xfuser, which is not
installed) with two changes: `use_orig_params=True` and a `sync_module_states`
pass-through.
"""

import logging
import os
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

log = logging.getLogger(__name__)

_FULL_SD_CONFIG = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
_FULL_OPTIM_CONFIG = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
# rank0_only is save-only; loading needs the full dict on every rank
_FULL_SD_LOAD_CONFIG = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
_FULL_OPTIM_LOAD_CONFIG = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)


def atomic_torch_save(obj, path):
    """torch.save to a temp file, then rename over `path`. A crash mid-save
    leaves the previous file intact instead of a truncated/empty one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def shard_model(
    model,
    device_id,
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
    buffer_dtype=torch.float32,
    process_group=None,
    sharding_strategy=ShardingStrategy.FULL_SHARD,
    sync_module_states=True,
):
    blocks = list(model.audio_model.blocks)
    assert blocks, "model.audio_model.blocks is empty; nothing to wrap"

    return FSDP(
        module=model,
        process_group=process_group,
        sharding_strategy=sharding_strategy,
        auto_wrap_policy=partial(lambda_auto_wrap_policy, lambda_fn=lambda m: m in blocks),
        mixed_precision=MixedPrecision(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            buffer_dtype=buffer_dtype),
        device_id=device_id,
        sync_module_states=sync_module_states,
        use_orig_params=True,
    )


def gather_full_state_dict(fsdp_model) -> dict:
    """Full fp32 state dict on rank0 CPU (empty dict on other ranks)."""
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, _FULL_SD_CONFIG):
        return fsdp_model.state_dict()


def save_full_model_checkpoint(fsdp_model, path, lora_scale=None):
    """Save a raw `audio_model.*` OrderedDict, byte-format-identical to
    v2st.pth, so inference_v2st.yaml `model_checkpoint:` can point at it.

    When the model carries LoRA layers, pass `lora_scale` (= alpha/r): the
    LoRA weights are merged into the base weights so the saved file keeps the
    v2st key format, and the raw LoRA weights are additionally saved next to
    it as `<stem>.lora.pth` (small; useful for inspection/re-merging)."""
    from train.lora_utils import lora_only_state_dict, merge_lora_state_dict

    state_dict = gather_full_state_dict(fsdp_model)
    if dist.get_rank() == 0:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lora_sd = lora_only_state_dict(state_dict)
        if lora_sd:
            assert lora_scale is not None, \
                "model has LoRA layers; save_full_model_checkpoint needs lora_scale"
            atomic_torch_save(lora_sd, path.with_suffix(".lora.pth"))
            state_dict = merge_lora_state_dict(state_dict, lora_scale)
        atomic_torch_save(state_dict, path)
        log.info("Saved inference-compatible checkpoint: %s (%d keys%s)",
                 path, len(state_dict),
                 f", merged {len(lora_sd) // 2} LoRA layers" if lora_sd else "")
    dist.barrier()


def save_resume_state(fsdp_model, optimizer, lr_scheduler, step, out_dir):
    """Full resume state (model + optimizer + scheduler + step) on rank0."""
    out_dir = Path(out_dir)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT,
                              _FULL_SD_CONFIG, _FULL_OPTIM_CONFIG):
        model_sd = fsdp_model.state_dict()
        optim_sd = FSDP.optim_state_dict(fsdp_model, optimizer)
    if dist.get_rank() == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_torch_save({
            "model": model_sd,
            "optimizer": optim_sd,
            "lr_scheduler": lr_scheduler.state_dict(),
            "step": step,
        }, out_dir / "resume.pth")
        log.info("Saved resume state at step %d: %s", step, out_dir / "resume.pth")
    dist.barrier()


def load_resume_state(fsdp_model, optimizer, lr_scheduler, resume_dir) -> int:
    """Load a resume.pth saved by save_resume_state. Returns the step."""
    resume_path = Path(resume_dir) / "resume.pth"
    if not resume_path.is_file() or resume_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"{resume_path} is missing or empty (a crash mid-save truncates it); "
            f"restart without resume= or point init_checkpoint at the latest "
            f"model_step*.pth")
    # mmap: all ranks read the same file through shared page cache
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False, mmap=True)

    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT,
                              _FULL_SD_LOAD_CONFIG, _FULL_OPTIM_LOAD_CONFIG):
        fsdp_model.load_state_dict(ckpt["model"])
        optim_sd = FSDP.optim_state_dict_to_load(fsdp_model, optimizer, ckpt["optimizer"])
    optimizer.load_state_dict(optim_sd)
    lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
    step = int(ckpt["step"])
    log.info("Resumed from %s at step %d", resume_path, step)
    return step
