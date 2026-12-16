#!/usr/bin/env python3
"""Build the av-benchmark ground-truth feature cache for the val split.

Run ONCE in the `foley-avbench` conda env (av_bench installed editable):

    $AVBENCH_PYTHON train/build_gt_cache.py \
        --gt_audio_dir data/v2st_features/val_gt_audio \
        --gt_video_dir data/v2st_features/val_gt_video \
        --output data/v2st_features/eval_cache/val \
        --audio_length 10

Produces in --output:
  from GT audio (av_bench.extract_v2): pann_features.pth, vggish_features.pth,
  passt_features_embed.pth, passt_logits.pth, imagebind_audio.pth,
  synchformer_audio.pth, pe_av_audio.pth, clap_laion_audio.pth, clap_ms_audio.pth
  from the manifest prompts: clap_laion_text.pth, clap_ms_text.pth
  (per-id CLAP text embeddings of the target-track caption, same models as the
  audio embeddings extract_v2 computes for predictions)
  from GT video (SKIPPED by default, --no-skip_video to enable):
  imagebind_video.pth, synchformer_video.pth

Enabled metrics: FD-VGG/PANN/PASST, KL, ISC,
LAION/MS-CLAP-Score (generated audio vs target-track text prompt).
DeSync/IB-Score need the GT video features — skipped by default since
they measure alignment vs the multi-track mix and are invalid for
single-track outputs (evaluate() skips them silently when the pths are absent,
same as PE-AV-Score, whose video extractor av-benchmark never shipped).
"""

import argparse
import json
import logging
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from avbench_compat import avbench_root, ensure_on_path, get_extract_v2  # noqa: E402

# av-benchmark checkout (override with $AVBENCH_ROOT)
AVBENCH_ROOT = avbench_root()
# same checkpoint av_bench.extraction_models uses for the prediction-side audio
# embeddings -> text/audio cosine similarity is computed in one embedding space
CLAP_CKPT = AVBENCH_ROOT / "weights" / "music_speech_audioset_epoch_15_esc_89.98.pt"


def _caption_of(prompt: str) -> str:
    """Plain caption for CLAP: contents of [AUDIO_CAPTION]...[END_AUDIO_CAPTION]
    (all occurrences), falling back to stripping any [TAG] markers."""
    parts = re.findall(r"\[AUDIO_CAPTION\](.*?)\[END_AUDIO_CAPTION\]", prompt, re.S)
    if parts:
        return " ".join(p.strip() for p in parts)
    return re.sub(r"\[/?[A-Z_]+\]", " ", prompt).strip()


def extract_gt_text_features(gt_audio_dir: Path, manifest_path: Path, output: Path,
                             batch_size: int):
    """LAION/MS-CLAP text embeddings of each id's prompt caption, keyed by id
    (enables the CLAP-Score-vs-text metrics in av_bench.evaluate)."""
    import laion_clap
    from msclap import CLAP

    ids = sorted(p.stem for p in gt_audio_dir.glob("*.flac"))
    if not ids:
        raise FileNotFoundError(f"no .flac files in {gt_audio_dir}")

    prompts = {}
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                prompts[row["id"]] = row["prompt"]
    missing = [i for i in ids if i not in prompts]
    if missing:
        raise KeyError(f"{len(missing)} GT ids missing from {manifest_path}, "
                       f"e.g. {missing[:5]}")
    captions = [_caption_of(prompts[i]) for i in ids]
    log.info("%d text prompts found for %s (e.g. %r)", len(ids), gt_audio_dir, captions[0])

    laion_model = laion_clap.CLAP_Module(enable_fusion=False,
                                         amodel="HTSAT-base").cuda().eval()
    laion_model.load_ckpt(str(CLAP_CKPT), verbose=False)
    ms_model = CLAP(version="2023", use_cuda=True)

    out_laion, out_ms = {}, {}
    with torch.inference_mode():
        for i in tqdm(range(0, len(ids), batch_size), desc="GT text CLAP"):
            batch_ids = ids[i:i + batch_size]
            batch_caps = captions[i:i + batch_size]
            laion_emb = laion_model.get_text_embedding(batch_caps, use_tensor=True).cpu()
            ms_emb = ms_model.get_text_embeddings(batch_caps).cpu()
            for j, cid in enumerate(batch_ids):
                out_laion[cid] = laion_emb[j].clone()
                out_ms[cid] = ms_emb[j].clone()

    output.mkdir(parents=True, exist_ok=True)
    torch.save(out_laion, output / "clap_laion_text.pth")
    torch.save(out_ms, output / "clap_ms_text.pth")
    log.info("Saved text CLAP embeddings for %d ids", len(ids))


def extract_gt_video_features(video_dir: Path, output: Path, audio_length: float,
                              batch_size: int, num_workers: int):
    """Synchformer + ImageBind video features, keyed by file stem (= clip id).

    Adapted from av-benchmark/extract_video.py (which hardcodes a csv path).
    """
    from av_bench.data.video_dataset import VideoDataset, error_avoidance_collate
    from av_bench.synchformer.synchformer import Synchformer
    from imagebind.models import imagebind_model

    import extract_video as av_extract_video  # av-benchmark repo root module

    device = "cuda"
    video_paths = sorted(video_dir.glob("*.mp4"), key=lambda p: p.stem)
    if not video_paths:
        raise FileNotFoundError(f"no .mp4 files in {video_dir}")
    log.info("%d GT videos found in %s", len(video_paths), video_dir)

    dataset = VideoDataset(video_paths, duration_sec=audio_length)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                        collate_fn=error_avoidance_collate)

    sync_model = Synchformer().to(device).eval()
    sync_ckpt = Path(av_extract_video.__file__).parent / "weights" / "synchformer_state_dict.pth"
    sync_model.load_state_dict(torch.load(sync_ckpt, weights_only=True))
    imagebind = imagebind_model.imagebind_huge(pretrained=True).to(device).eval()

    out_sync, out_ib = {}, {}
    with torch.inference_mode():
        for data in tqdm(loader, desc="GT video features"):
            if data is None:
                continue
            names = data["name"]
            sync_feat = av_extract_video.encode_video_with_sync(
                sync_model, data["sync_video"].to(device)).cpu()
            ib_feat = av_extract_video.encode_video_with_imagebind(
                imagebind, data["ib_video"].to(device)).cpu()
            for i, n in enumerate(names):
                out_sync[n] = sync_feat[i].clone()
                out_ib[n] = ib_feat[i].clone()

    output.mkdir(parents=True, exist_ok=True)
    torch.save(out_sync, output / "synchformer_video.pth")
    torch.save(out_ib, output / "imagebind_video.pth")
    log.info("Saved video features for %d clips", len(out_sync))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt_audio_dir", type=Path, required=True)
    parser.add_argument("--gt_video_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio_length", type=float, default=10.0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--skip_video", action=argparse.BooleanOptionalAction, default=True,
                        help="skip GT video feature extraction (default: "
                             "DeSync/IB measure alignment vs the multi-track mix and are "
                             "invalid for single-track outputs; pass --no-skip_video to "
                             "extract them anyway)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="manifest.jsonl with id->prompt (default: "
                             "<gt_audio_dir>/../manifest.jsonl)")
    parser.add_argument("--skip_text", action="store_true",
                        help="skip text-prompt CLAP embedding extraction")
    args = parser.parse_args()

    ensure_on_path(AVBENCH_ROOT)
    extract_v2 = get_extract_v2()

    log.info("Extracting GT audio features (audio_length=%.1fs)...", args.audio_length)
    extract_v2(gt_audio_path=args.gt_audio_dir,
               output_path=args.output,
               ref_audio_path=None, # no reference audio set (This argument is only for ACMAudio)
               audio_length=args.audio_length,
               batch_size=args.batch_size,
               num_workers=args.num_workers,
               device="cuda",
               skip_clap=True,
               skip_video_related=True)

    if not args.skip_text:
        manifest = args.manifest or args.gt_audio_dir.parent / "manifest.jsonl"
        extract_gt_text_features(args.gt_audio_dir, manifest, args.output,
                                 batch_size=args.batch_size)

    if not args.skip_video:
        extract_gt_video_features(args.gt_video_dir, args.output, args.audio_length,
                                  batch_size=max(args.batch_size // 4, 1),
                                  num_workers=args.num_workers)

    log.info("GT cache complete: %s", args.output)


if __name__ == "__main__":
    main()
