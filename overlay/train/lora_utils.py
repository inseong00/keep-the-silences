"""Minimal LoRA for the Foley-Omni WanModel DiT under FSDP.

Hand-rolled instead of peft because of three environment constraints:
  - FSDP(use_orig_params=True) wraps whole WanAttentionBlocks; LoRALinear
    subclasses nn.Linear so the base `weight`/`bias` keep their original
    state-dict keys (`...self_attn.q.weight`) and only `lora_A`/`lora_B`
    are added -- resume/gather paths need no key remapping.
  - checkpoints are raw `audio_model.*` OrderedDicts (v2st.pth format);
    `merge_lora_state_dict` folds LoRA into that format on plain dicts.
  - the meta-init + strict-coverage assert in train.build_model requires
    LoRA params to be created on a real device AFTER the base load.

The `alpha/r` scale is NOT stored in checkpoints (post-hoc EMA least-squares
weights do not sum to 1, so a stored scale tensor would get corrupted by
snapshot synthesis). Callers pass it explicitly; with the default alpha == r
the scale is exactly 1.0.

Injection targets (all nn.Linear in the 30 transformer blocks):
    audio_model.blocks[i].{self_attn,cross_attn}.{q,k,v,o}   3072 -> 3072
    audio_model.blocks[i].ffn.{0,2}                          3072 <-> 14336
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

_ATTN_TARGETS = ("q", "k", "v", "o")
_FFN_TARGETS = ("0", "2")  # ffn is nn.Sequential(Linear, GELU, Linear)


class LoRALinear(nn.Linear):
    """nn.Linear + low-rank residual: y = W x + b + scale * B (A x).

    Subclassing keeps the base parameter keys unchanged; `lora_A`/`lora_B`
    appear as sibling keys under the same module prefix.
    """

    def __init__(self, in_features, out_features, r, alpha, bias=True,
                 device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.r = r
        self.scale = alpha / r  # plain attribute, NOT saved in the state dict
        factory = {"device": device, "dtype": dtype}
        self.lora_A = nn.Parameter(torch.empty(r, in_features, **factory))
        self.lora_B = nn.Parameter(torch.empty(out_features, r, **factory))
        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        # peft convention: A kaiming-uniform, B zero -> identity at init
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @classmethod
    def from_linear(cls, base: nn.Linear, r: int, alpha: float) -> "LoRALinear":
        new = cls(base.in_features, base.out_features, r=r, alpha=alpha,
                  bias=base.bias is not None,
                  device=base.weight.device, dtype=base.weight.dtype)
        # share the loaded tensors (no copy); base stays frozen during training
        new.weight = base.weight
        if base.bias is not None:
            new.bias = base.bias
        return new

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


def inject_lora(model, r: int, alpha: float) -> int:
    """Replace the target nn.Linear layers of every transformer block with
    LoRALinear (in place). Returns the number of layers converted."""
    n = 0
    for block in model.audio_model.blocks:
        for attn_name in ("self_attn", "cross_attn"):
            attn = getattr(block, attn_name)
            for proj in _ATTN_TARGETS:
                setattr(attn, proj, LoRALinear.from_linear(getattr(attn, proj), r, alpha))
                n += 1
        for idx in _FFN_TARGETS:
            block.ffn[int(idx)] = LoRALinear.from_linear(block.ffn[int(idx)], r, alpha)
            n += 1
    return n


def mark_only_lora_trainable(model) -> tuple[int, int]:
    """Freeze everything except lora_A/lora_B. Returns (trainable, total) counts."""
    model.requires_grad_(False)
    trainable = 0
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad_(True)
            trainable += p.numel()
    total = sum(p.numel() for p in model.parameters())
    assert trainable > 0, "no LoRA parameters found; call inject_lora first"
    return trainable, total


def is_lora_key(key: str) -> bool:
    return key.endswith(".lora_A") or key.endswith(".lora_B")


def lora_only_state_dict(sd: dict) -> dict:
    return {k: v for k, v in sd.items() if is_lora_key(k)}


def merge_lora_state_dict(sd: dict, scale: float = 1.0) -> dict:
    """Fold `<p>.lora_A`/`<p>.lora_B` into `<p>.weight` (W += scale * B @ A)
    on a plain state dict and drop the LoRA keys. Returns a new dict in the
    original v2st.pth key format. No-op if the dict has no LoRA keys."""
    merged = {k: v for k, v in sd.items() if not is_lora_key(k)}
    n = 0
    for key in sd:
        if not key.endswith(".lora_A"):
            continue
        prefix = key[:-len(".lora_A")]
        a = sd[key].float()
        b = sd[f"{prefix}.lora_B"].float()
        w_key = f"{prefix}.weight"
        merged[w_key] = (merged[w_key].float() + scale * (b @ a)).to(sd[w_key].dtype)
        n += 1
    if n:
        log.info("merged %d LoRA layers into base weights (scale=%.4f)", n, scale)
    return merged


def merge_lora_into_base(base_sd: dict, lora_sd: dict, scale: float = 1.0) -> dict:
    """Merge a LoRA-only state dict (e.g. a synthesized EMA) into a full base
    checkpoint. Keys must share the same `audio_model.*` prefix convention."""
    missing = [k for k in lora_sd if not is_lora_key(k)]
    assert not missing, f"non-LoRA keys in lora_sd: {missing[:5]}"
    combined = dict(base_sd)
    combined.update(lora_sd)
    return merge_lora_state_dict(combined, scale)
