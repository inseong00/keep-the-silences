#!/usr/bin/env python3
"""Synthesize a post-hoc EMA checkpoint from ShardedPostHocEMA snapshots.

Run after (or during) training, CPU-only, in the foley-omni env:

    python train/synthesize_ema.py \
        --exp_id outputs/<exp> \
        --sigma_rel 0.05 \
        --output outputs/<exp>/model_ema_final.pth \
        [--base_checkpoint ckpts/Foley-Omni/v2st.pth --lora_scale 1.0]

Implements Algorithm 3 of arXiv:2312.02696: solves least-squares weights over
all saved snapshots (2 sigma_rels x N steps) and writes their weighted sum.

Snapshots contain only the TRAINED keys. For a full fine-tune that is the
whole `audio_model.*` dict (v2st.pth format, directly loadable). For a LoRA
run the snapshots are LoRA-only; pass --base_checkpoint (the run's
init_checkpoint) to merge the synthesized LoRA EMA into the frozen base and
emit a full v2st-format dict, loadable by inference_v2st.yaml
`model_checkpoint:` or as `init_checkpoint` for a stage-2 run.
--lora_scale is alpha/r of the run (1.0 when alpha == r).

Snapshots are streamed one at a time (peak RAM ~= 2x model size).
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.ema_utils import sigma_rel_to_gamma, solve_weights  # noqa: E402
from train.lora_utils import is_lora_key, merge_lora_into_base  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", type=Path, required=True,
                        help="experiment ID folder containing ema_ckpts")
    parser.add_argument("--sigma_rel", type=float, default=0.05,
                        help="target EMA width (paper default sweep: 0.05-0.10)")
    parser.add_argument("--step", type=int, default=None,
                        help="synthesize at this step (default: latest snapshot)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output path for synthesized EMA checkpoint (default: "
                             "<exp_id>/ema_ckpts/model_ema_final.pth)")
    parser.add_argument("--base_checkpoint", type=Path, default=None,
                        help="base checkpoint to merge LoRA-only snapshots into "
                             "(the run's init_checkpoint)")
    parser.add_argument("--lora_scale", type=float, default=1.0,
                        help="alpha/r of the LoRA run (only used with --base_checkpoint)")
    parser.add_argument("--overlay_base", type=Path, default=None,
                        help="base checkpoint to overlay PARTIAL (non-LoRA) snapshots "
                             "onto, e.g. a SelVa adaLN+proj run whose snapshots hold "
                             "only the 31 trained keys: the output is the base dict "
                             "with those keys replaced, i.e. a full loadable model")
    args = parser.parse_args()

    ema_dir = args.exp_id / "ema_ckpts"
    snapshots = sorted(ema_dir.glob("*.pth"))
    if len(snapshots) < 2:
        raise SystemExit(f"need >= 2 snapshots in {ema_dir}, found {len(snapshots)}")

    gammas, steps = [], []
    for path in snapshots:
        # mmap: tensors stay lazily mapped, only the scalars are touched
        meta = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        gammas.append(float(meta["gamma"]))
        steps.append(int(meta["step"]))
        del meta
    log.info("Found %d snapshots: steps %s", len(snapshots), sorted(set(steps)))

    target_step = args.step if args.step is not None else max(steps)
    assert target_step <= max(steps), \
        f"target step {target_step} exceeds latest snapshot {max(steps)}"

    weights = solve_weights(
        torch.tensor(steps, dtype=torch.float64),
        torch.tensor(gammas, dtype=torch.float64),
        torch.tensor([float(target_step)], dtype=torch.float64),
        torch.tensor([sigma_rel_to_gamma(args.sigma_rel)], dtype=torch.float64),
    ).squeeze(-1)
    for path, w in zip(snapshots, weights.tolist()):
        log.info("  %-32s weight=%+.6f", path.name, w)

    out_sd = None
    for path, w in zip(snapshots, weights.tolist()):
        pkg = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        sd = pkg["state_dict"]
        if out_sd is None:
            out_sd = {k: v.float() * w for k, v in sd.items()}
        else:
            for k, v in sd.items():
                out_sd[k].add_(v.float() * w)
        del pkg, sd

    if args.output is None:
        args.output = ema_dir / "model_ema_final.pth"

    is_lora = any(is_lora_key(k) for k in out_sd)
    if args.overlay_base is not None:
        assert args.base_checkpoint is None, \
            "--overlay_base and --base_checkpoint are mutually exclusive"
        assert not is_lora, "--overlay_base is for plain partial snapshots, not LoRA"
        base_sd = torch.load(args.overlay_base, map_location="cpu", weights_only=True)
        unknown = [k for k in out_sd if k not in base_sd]
        assert not unknown, f"snapshot keys absent from the base: {unknown[:5]}"
        n_replaced = len(out_sd)
        base_sd.update({k: v.to(base_sd[k].dtype) for k, v in out_sd.items()})
        out_sd = base_sd
        log.info("Overlaid %d EMA keys onto %s (%d keys total)",
                 n_replaced, args.overlay_base, len(out_sd))
    elif args.base_checkpoint is not None:
        assert is_lora, "--base_checkpoint given but the snapshots have no LoRA keys"
        base_sd = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True,
                             mmap=True)
        out_sd = merge_lora_into_base(base_sd, out_sd, scale=args.lora_scale)
        log.info("Merged LoRA EMA into %s (scale=%.4f)", args.base_checkpoint,
                 args.lora_scale)
    elif is_lora:
        log.warning("Snapshots are LoRA-only and no --base_checkpoint was given: the "
                    "output is a LoRA-only dict and is NOT loadable as init_checkpoint "
                    "/ model_checkpoint until merged.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_sd, args.output)
    log.info("Synthesized EMA (sigma_rel=%.3f @ step %d) -> %s (%d keys)",
             args.sigma_rel, target_step, args.output, len(out_sd))


if __name__ == "__main__":
    main()
