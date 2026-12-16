"""FSDP-compatible post-hoc EMA (Karras et al., arXiv:2312.02696).

ACMAudio/MMAudio use `nitrous_ema.PostHocEMA`, which deepcopies the full
module — impossible under FSDP FULL_SHARD (no rank holds the full model).
This module reimplements the same math on the *sharded* parameters:

  - every optimizer step, each rank lerps fp32 EMA copies of its local shards
    (one copy per sigma_rel; power-function decay, Algorithm 2)
  - at snapshot time, params and EMA shards are swapped in place so the
    existing FULL_STATE_DICT gather path produces a full EMA state dict on
    rank0 (saved to <folder>/<ind>.<step>.pth), then params are restored
  - after training, train/synthesize_ema.py combines the snapshots into an
    EMA of any target sigma_rel via least squares (Algorithm 3)

Decay math and snapshot/synthesis semantics mirror nitrous_ema exactly, so
synthesized weights match what ACMAudio's pipeline would produce.
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)


def sigma_rel_to_gamma(sigma_rel: float) -> float:
    t = sigma_rel ** -2
    return np.roots([1, 7, 16 - t, 12 - t]).real.max().item()


def p_dot_p(t_a, gamma_a, t_b, gamma_b):
    t_ratio = t_a / t_b
    t_exp = torch.where(t_a < t_b, gamma_b, -gamma_a)
    t_max = torch.maximum(t_a, t_b)
    num = (gamma_a + 1) * (gamma_b + 1) * t_ratio ** t_exp
    den = (gamma_a + gamma_b + 1) * t_max
    return num / den


def solve_weights(t_i, gamma_i, t_r, gamma_r):
    rv = lambda x: x.double().reshape(-1, 1)
    cv = lambda x: x.double().reshape(1, -1)
    A = p_dot_p(rv(t_i), rv(gamma_i), cv(t_i), cv(gamma_i))
    b = p_dot_p(rv(t_i), rv(gamma_i), cv(t_r), cv(gamma_r))
    return torch.linalg.solve(A, b)


class ShardedPostHocEMA:
    """Per-rank EMA over an FSDP(use_orig_params=True) model's local shards."""

    def __init__(self, fsdp_model, sigma_rels=(0.05, 0.1), update_every=1,
                 checkpoint_folder="./ema_ckpts", rank=0):
        assert len(sigma_rels) >= 2, "post-hoc synthesis needs >= 2 sigma_rels"
        self.sigma_rels = list(sigma_rels)
        self.gammas = [sigma_rel_to_gamma(s) for s in sigma_rels]
        assert len(set(self.gammas)) == len(self.gammas)
        self.update_every = update_every
        self.rank = rank
        self.checkpoint_folder = Path(checkpoint_folder)

        # stable Parameter references; .data is the local shard outside forward.
        # Only TRAINABLE params are tracked/snapshotted: under LoRA the frozen
        # base never moves, and including constant keys in the snapshots would
        # corrupt them at synthesis time (Algorithm-3 least-squares weights do
        # not sum to 1).
        named = [(n.replace("_fsdp_wrapped_module.", ""), p)
                 for n, p in fsdp_model.named_parameters()
                 if (p.is_floating_point() or p.is_complex()) and p.requires_grad]
        assert named, "no trainable parameters to track"
        self.param_names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.ema_shards = [[p.detach().clone().float() for p in self.params]
                           for _ in self.gammas]
        self.step = 0
        self.initted = True  # initialized from current params at construction

        if rank == 0:
            self.checkpoint_folder.mkdir(parents=True, exist_ok=True)
            with open(self.checkpoint_folder / "meta.json", "w") as f:
                json.dump({"sigma_rels": self.sigma_rels, "gammas": self.gammas}, f)

    def _beta(self, gamma: float) -> float:
        # power-function decay, evaluated after the step increment (nitrous_ema)
        return (1.0 - 1.0 / (self.step + 1)) ** (1.0 + gamma)

    @torch.no_grad()
    def update(self):
        step = self.step
        self.step += 1
        if step % self.update_every != 0:
            return
        for gamma, shards in zip(self.gammas, self.ema_shards):
            beta = self._beta(gamma)
            for ema, p in zip(shards, self.params):
                ema.lerp_(p.detach().float(), 1.0 - beta)

    @torch.no_grad()
    def checkpoint(self, fsdp_model, gather_fn):
        """Save one EMA state dict per sigma_rel, restricted to the TRACKED
        (trainable) keys (rank0 writes; all ranks must call — the gather is
        collective). Params are swapped with the EMA shards for the gather and
        restored afterwards (exception-safe)."""
        for ind, shards in enumerate(self.ema_shards):
            # CPU backup keeps the transient GPU footprint at zero extra copies
            backup = [p.detach().to("cpu", copy=True) for p in self.params]
            try:
                for p, ema in zip(self.params, shards):
                    p.data.copy_(ema.to(p.dtype))
                state_dict = gather_fn(fsdp_model)
                if self.rank == 0:
                    tracked = set(self.param_names)
                    state_dict = {k: v for k, v in state_dict.items() if k in tracked}
                    assert len(state_dict) == len(tracked), (
                        f"gathered dict covers {len(state_dict)}/{len(tracked)} "
                        f"tracked params")
                    path = self.checkpoint_folder / f"{ind}.{self.step}.pth"
                    torch.save({"state_dict": state_dict,
                                "gamma": self.gammas[ind],
                                "sigma_rel": self.sigma_rels[ind],
                                "step": self.step}, path)
                    log.info("Saved EMA snapshot %s (sigma_rel=%.3f)",
                             path, self.sigma_rels[ind])
            finally:
                for p, bak in zip(self.params, backup):
                    p.data.copy_(bak.to(p.device))
            del backup

    def state_dict(self):
        """Per-rank resume state (valid only for the same world size)."""
        return {
            "step": self.step,
            "sigma_rels": self.sigma_rels,
            "ema_shards": [[t.cpu() for t in shards] for shards in self.ema_shards],
        }

    def load_state_dict(self, sd):
        assert sd["sigma_rels"] == self.sigma_rels, \
            f"sigma_rels mismatch: ckpt {sd['sigma_rels']} vs cfg {self.sigma_rels}"
        self.step = int(sd["step"])
        for shards, saved in zip(self.ema_shards, sd["ema_shards"]):
            assert len(shards) == len(saved)
            for ema, t in zip(shards, saved):
                assert ema.shape == t.shape, \
                    "EMA shard shape mismatch (resume requires the same world size)"
                ema.copy_(t.to(ema.device))
