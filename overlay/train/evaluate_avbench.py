#!/usr/bin/env python3
"""av-benchmark evaluation of generated audio. RUN IN THE `foley-avbench` ENV.

This script is invoked as a subprocess by train/train.py: av_bench and the
training stack have conflicting dependency pins, so they live in separate conda
envs. It intentionally imports nothing from foley_omni.

av_bench access goes through train/avbench_compat.py, which falls back to the
public `av_bench.extract.extract()` when the private fork's `extract_v2` is
absent (see that file).

    $AVBENCH_PYTHON train/evaluate_avbench.py \
        --pred_dir <dir of <id>.flac> --gt_cache <eval_cache/val> \
        --audio_length 10 --output_json <metrics.json>

Writes the metric dict (FD-*, KL-*, ISC-*, CLAP, ...) as JSON.
DeSync/IB-Score are skipped by default (invalid for single-track outputs;
--no-skip_video_related restores them, requires a GT cache built with
build_gt_cache.py --no-skip_video).

--intervals adds ΔdB_act-inact (train/delta_db.py) from an activity-interval
annotation JSON. Optional: splits without annotation just omit it.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=Path, required=True)
    parser.add_argument("--gt_cache", type=Path, required=True)
    parser.add_argument("--audio_length", type=float, default=10.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip_video_related", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="skip video-related pred features + DeSync/IB metrics "
                             "(default: invalid for single-track "
                             "outputs; --no-skip_video_related to "
                             "restore)")
    parser.add_argument("--skip_clap", action="store_true")
    parser.add_argument("--intervals", type=Path, default=None,
                        help="activity-interval JSON (see train/delta_db.py); adds "
                             "delta_db (ΔdB_act-inact)")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from avbench_compat import ensure_on_path, get_extract_v2, evaluate_compat
    ensure_on_path()

    import av_bench.utils

    # av_bench.clean_sample_name guesses the id format from its LENGTH and slices
    # accordingly; our ids `vgg_<11-char ytid>_<6-digit start>_stem_NN` are exactly
    # 30 chars, colliding with its '000000014_zxpo56cpUBU_000007-0' branch, which
    # returns id[10:28]. That silently unpaired 86% of val (only `fb_*` ids, being
    # shorter, survived). Our GT and pred keys both come from `<id>.flac`, so they
    # are already identical and need no mapping. Patched here rather than in the
    # av-benchmark checkout so other users of it keep the original behaviour.
    av_bench.utils.clean_sample_name = lambda sample_name: sample_name

    extract_v2 = get_extract_v2()

    pred_cache = args.pred_dir / "cache"
    log.info("Extracting features from predictions in %s ...", args.pred_dir)
    extract_v2(gt_audio_path=args.pred_dir,
               output_path=pred_cache,
               audio_length=args.audio_length,
               batch_size=args.batch_size,
               num_workers=args.num_workers,
               device=args.device,
               skip_video_related=args.skip_video_related,
               skip_clap=args.skip_clap)

    log.info("Evaluating against GT cache %s ...", args.gt_cache)
    metrics = evaluate_compat(gt_audio_cache=args.gt_cache,
                              pred_audio_cache=pred_cache,
                              pe_av_cache=args.gt_cache,
                              skip_video_related=args.skip_video_related,
                              skip_clap=args.skip_clap)

    if args.intervals:
        # Never let the contrast metric take the av-bench numbers down with it.
        try:
            from delta_db import score_dir
            log.info("Computing ΔdB_act-inact against %s ...", args.intervals)
            ann = json.loads(args.intervals.read_text())
            ann.pop("_meta", None)
            summary, _ = score_dir(args.pred_dir, ann)
            metrics["delta_db"] = summary["delta_db"]
        except Exception:
            log.exception("ΔdB_act-inact failed; keeping the av-bench metrics")

    metrics = {k: float(v) for k, v in metrics.items()}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info("Metrics: %s", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
