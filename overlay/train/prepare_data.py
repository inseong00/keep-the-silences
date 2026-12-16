#!/usr/bin/env python3
"""Offline feature extraction for Foley-Omni selective V2A training
(separation: mixed latent -> single-track latent / generation: noise -> single).

Run this in the `foley-omni` environment (same as inference).

Input manifest (JSONL, one object per single track):

    {"id": "vid001_track0",
     "video": "/abs/path/scene.mp4",
     "single_audio": "/abs/path/track0.wav",   # REQUIRED: target single track
     "mixed_audio": "/abs/path/mixed.wav",     # optional; default = audio track of "video"
     "group_id": "vid001",                     # optional; default derived from video path.
                                               #  tracks from the same mixed/video share one group
     "start_sec": 0.0,                         # optional audio crop offset (applies to both
                                               #  single and mixed audio; video is read from t=0)
     "split": "train",                         # optional: "train" | "val" | "test", default "train"
     "prompt": "[AUDIO_CAPTION]target track description[END_AUDIO_CAPTION]"}

Rules:
  - `id` must be unique and filename-safe ([A-Za-z0-9._-]); it is the pairing key
    for av-benchmark evaluation.
  - `prompt` must already be in the final tag format used at inference
    (see examples/video_text_example.json); no formatter is applied.
  - Videos must cover at least 10 s from t=0; failures are logged to
    <out_dir>/skipped.jsonl.
  - Tracks sharing a group reuse one extraction of mixed latent + CLIP + Sync
    (stored under shared/); records of the same group are assigned to the same
    worker.

Per track the script saves:
    features/<id>.latent_mean.npy   [314, 20] fp32   single-track VAE posterior mean
    features/<id>.latent_std.npy    [314, 20] fp32   single-track VAE posterior std
    features/<id>.text.npy          [L, 4096] fp16   umT5-XXL embedding of `prompt`
Per group (shared across its tracks):
    shared/<ghash>.mixed_mean.npy   [314, 20] fp32   mixed-track VAE posterior mean
    shared/<ghash>.mixed_std.npy    [314, 20] fp32
    shared/<ghash>.clip.npy         [80, 1024] fp16
    shared/<ghash>.sync.npy         [240, 768] fp16

Additionally:
    null_text.npy / negative_text.npy    CFG null text / eval negative prompt
    manifest.jsonl                       consumed by train/dataset.py
    meta.json                            global constants
    val_gt_audio/<id>.flac               GT single-track audio of val clips (av_bench GT cache)
    val_gt_video/<id>.mp4                symlinks to val videos (same video may appear under
                                         several ids; av_bench pairs by file stem)
    test_gt_audio/ / test_gt_video/      same, for "split": "test" clips (held-out evaluation
                                         via train/batch_eval.py + train/evaluate_avbench.py)

Usage:
    python train/prepare_data.py --manifest raw.jsonl --out_dir data/stems \
        --gpu_ids 0,1,2,3,4,5,6,7
"""

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torchaudio
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "mmaudio"))

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

SAMPLE_RATE = 16000
# ~10.048 s: guarantees the VAE emits >= TARGET_LATENT_LEN latents
# (inference uses round(duration * 31.4) = 314 for 10 s; the true VAE rate is 31.25/s)
AUDIO_SAMPLES = 160_768
TARGET_LATENT_LEN = 314
TARGET_CLIP_LEN = 80
TARGET_SYNC_LEN = 240
DURATION_SEC = 10.0
DEFAULT_NEGATIVE_PROMPT = "robotic, muffled, echo, distorted"

_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def group_hash(group_id: str) -> str:
    return hashlib.md5(group_id.encode("utf-8")).hexdigest()[:16]


def load_raw_manifest(path):
    records = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for key in ("id", "video", "single_audio", "prompt"):
                if key not in rec:
                    raise ValueError(f"line {line_no}: missing required key '{key}'")
            if not _ID_RE.match(rec["id"]):
                raise ValueError(f"line {line_no}: id '{rec['id']}' is not filename-safe")
            rec.setdefault("mixed_audio", None)
            rec.setdefault("group_id", None)
            rec.setdefault("start_sec", 0.0)
            rec.setdefault("split", "train")
            if rec["group_id"] is None:
                # tracks of the same video (and same crop) form one group
                rec["group_id"] = f"{rec['video']}#{rec['start_sec']}"
            records.append(rec)
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate ids in manifest: {dupes[:10]}")
    return records


def load_audio_waveform(audio_path, video_path, start_sec, clip_id):
    """Return mono fp32 waveform at 16 kHz, cropped/padded to AUDIO_SAMPLES.
    If audio_path is None, the audio track of video_path is extracted."""
    if audio_path is None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", video_path,
                 "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), tmp_path],
                check=True, capture_output=True)
            wav, sr = torchaudio.load(tmp_path)
        finally:
            os.unlink(tmp_path)
    else:
        wav, sr = torchaudio.load(audio_path)

    wav = wav.float()
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    # ↓ normalize 추가
    abs_max = wav.abs().max()
    wav = wav / abs_max * 0.95

    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
                        sr,
                        SAMPLE_RATE,
                        lowpass_filter_width=64,
                        rolloff=0.9475937167399596,
                        resampling_method='sinc_interp_kaiser',
                        beta=14.769656459379492,
                    )
        wav = resampler(wav)

    start = int(float(start_sec) * SAMPLE_RATE)
    wav = wav[:, start:start + AUDIO_SAMPLES]
    n = wav.shape[1]
    if n < int(DURATION_SEC * SAMPLE_RATE):
        log.warning("audio for %s is only %.2fs after crop; right-padding with zeros",
                    clip_id, n / SAMPLE_RATE)
    if n < AUDIO_SAMPLES:
        wav = torch.nn.functional.pad(wav, (0, AUDIO_SAMPLES - n))
    return wav  # [1, AUDIO_SAMPLES]


def pad_or_truncate_rows(x, target_len, name, clip_id):
    """Pad by repeating the last row / truncate to target_len along dim 0."""
    n = x.shape[0]
    if n == target_len:
        return x
    if n > target_len:
        return x[:target_len]
    log.warning("%s features for %s have %d rows < %d; padding by repeating last row",
                name, clip_id, n, target_len)
    pad = x[-1:].expand(target_len - n, -1)
    return torch.cat([x, pad], dim=0)


def build_worker_models(gpu_id, ckpt_dir):
    from foley_omni.utils.model_loading_utils import init_mmaudio_vae, init_text_model
    from mmaudio.model.utils.features_utils import FeaturesUtils as VisualFeaturesUtils

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    vae = init_mmaudio_vae(ckpt_dir, gpu_id, sample_rate=SAMPLE_RATE).eval()

    synchformer_ckpt = os.path.join(ckpt_dir, "mmaudio/ext_weights/synchformer_state_dict.pth")
    visual = VisualFeaturesUtils(
        tod_vae_ckpt=None,
        enable_conditions=True,
        bigvgan_vocoder_ckpt=None,
        synchformer_ckpt=synchformer_ckpt,
        mode="16k",
        need_vae_encoder=False,
    ).eval().to(device)

    t5 = init_text_model(ckpt_dir, gpu_id)
    return device, vae, visual, t5


def verify_latent_length(vae, device):
    dummy = torch.zeros(1, AUDIO_SAMPLES, device=device)
    dist = vae.encode_audio(dummy)
    latent_len = dist.mean.shape[-1]
    assert latent_len >= TARGET_LATENT_LEN, (
        f"VAE produced {latent_len} latents for {AUDIO_SAMPLES} samples, "
        f"expected >= {TARGET_LATENT_LEN}")
    return latent_len


def encode_latent(vae, wav):
    """waveform [1, N] on device -> (mean, std) each [314, 20] fp32 numpy."""
    dist = vae.encode_audio(wav)
    mean = dist.mean[0, :, :TARGET_LATENT_LEN].T.cpu().float().numpy()
    std = dist.std[0, :, :TARGET_LATENT_LEN].T.cpu().float().numpy()
    assert mean.shape == (TARGET_LATENT_LEN, 20), mean.shape
    return mean, std


def extract_group_features(rec, ghash, shared_dir, device, vae, visual, skip_existing):
    """Mixed latent + CLIP + Sync, shared by all tracks of the group."""
    from mmaudio.eval_utils import load_video

    paths = {
        "mixed_mean": shared_dir / f"{ghash}.mixed_mean.npy",
        "mixed_std": shared_dir / f"{ghash}.mixed_std.npy",
        "clip": shared_dir / f"{ghash}.clip.npy",
        "sync": shared_dir / f"{ghash}.sync.npy",
    }
    if skip_existing and all(p.exists() for p in paths.values()):
        return paths

    wav = load_audio_waveform(rec["mixed_audio"], rec["video"], rec["start_sec"],
                              f"{rec['id']} (mixed)").to(device)
    mixed_mean, mixed_std = encode_latent(vae, wav)

    video_info = load_video(Path(rec["video"]), DURATION_SEC)
    clip_frames = video_info.clip_frames.unsqueeze(0).to(device)
    sync_frames = video_info.sync_frames.unsqueeze(0).to(device)
    with torch.no_grad():
        clip_feat = visual.encode_video_with_clip(clip_frames)[0]
        sync_feat = visual.encode_video_with_sync(sync_frames)[0]
    clip_feat = pad_or_truncate_rows(clip_feat, TARGET_CLIP_LEN, "clip", rec["id"])
    sync_feat = pad_or_truncate_rows(sync_feat, TARGET_SYNC_LEN, "sync", rec["id"])
    assert clip_feat.shape == (TARGET_CLIP_LEN, 1024), clip_feat.shape
    assert sync_feat.shape == (TARGET_SYNC_LEN, 768), sync_feat.shape

    np.save(paths["mixed_mean"], mixed_mean)
    np.save(paths["mixed_std"], mixed_std)
    np.save(paths["clip"], clip_feat.cpu().half().numpy())
    np.save(paths["sync"], sync_feat.cpu().half().numpy())
    return paths


def process_records_on_gpu(records, out_dir, gpu_id, ckpt_dir, skip_existing, progress_queue):
    out_dir = Path(out_dir)
    feature_dir = out_dir / "features"
    shared_dir = out_dir / "shared"

    device, vae, visual, t5 = build_worker_models(gpu_id, ckpt_dir)
    verify_latent_length(vae, device)

    group_cache = {}  # ghash -> shared feature paths (per-worker; groups are worker-local)
    rows, skipped = [], []
    for rec in records:
        cid = rec["id"]
        ghash = group_hash(rec["group_id"])
        track_paths = {
            "latent_mean": feature_dir / f"{cid}.latent_mean.npy",
            "latent_std": feature_dir / f"{cid}.latent_std.npy",
            "text": feature_dir / f"{cid}.text.npy",
        }
        try:
            # --- group-shared: mixed latent + CLIP + Sync ---
            if ghash not in group_cache:
                group_cache[ghash] = extract_group_features(
                    rec, ghash, shared_dir, device, vae, visual, skip_existing)
            shared_paths = group_cache[ghash]

            # --- per-track: single latent + text ---
            if skip_existing and all(p.exists() for p in track_paths.values()):
                text_len = int(np.load(track_paths["text"], mmap_mode="r").shape[0])
            else:
                wav = load_audio_waveform(rec["single_audio"], rec["video"], rec["start_sec"],
                                          cid).to(device)
                mean, std = encode_latent(vae, wav)
                text_feat = t5([rec["prompt"]], device)[0]  # [L, 4096]
                text_len = int(text_feat.shape[0])

                np.save(track_paths["latent_mean"], mean)
                np.save(track_paths["latent_std"], std)
                np.save(track_paths["text"], text_feat.cpu().half().numpy())

            # --- val/test split extras for the av_bench GT caches (GT = single track) ---
            if rec["split"] in ("val", "test"):
                gt_flac = out_dir / f"{rec['split']}_gt_audio" / f"{cid}.flac"
                if not gt_flac.exists():
                    wav_cpu = load_audio_waveform(rec["single_audio"], rec["video"],
                                                  rec["start_sec"], cid)
                    wav_cpu = wav_cpu[:, :int(DURATION_SEC * SAMPLE_RATE)]
                    torchaudio.save(str(gt_flac), wav_cpu, sample_rate=SAMPLE_RATE,
                                    channels_first=True)
                gt_video = out_dir / f"{rec['split']}_gt_video" / f"{cid}.mp4"
                if not gt_video.exists():
                    os.symlink(os.path.abspath(rec["video"]), gt_video)

            rows.append({
                "id": cid,
                "group_id": rec["group_id"],
                "split": rec["split"],
                "prompt": rec["prompt"],
                "latent_mean": str(track_paths["latent_mean"].relative_to(out_dir)),
                "latent_std": str(track_paths["latent_std"].relative_to(out_dir)),
                "mixed_mean": str(shared_paths["mixed_mean"].relative_to(out_dir)),
                "mixed_std": str(shared_paths["mixed_std"].relative_to(out_dir)),
                "clip": str(shared_paths["clip"].relative_to(out_dir)),
                "sync": str(shared_paths["sync"].relative_to(out_dir)),
                "text": str(track_paths["text"].relative_to(out_dir)),
                "latent_len": TARGET_LATENT_LEN,
                "text_len": text_len,
            })
        except Exception as exc:
            log.error("Error processing %s on GPU %d: %s", cid, gpu_id, exc)
            skipped.append({"id": cid, "reason": str(exc)})
        finally:
            progress_queue.put(1)

    return rows, skipped


def precompute_special_texts(out_dir, gpu_id, ckpt_dir, negative_prompt):
    from foley_omni.utils.model_loading_utils import init_text_model

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    t5 = init_text_model(ckpt_dir, gpu_id)
    null_emb, neg_emb = t5(["", negative_prompt], device)
    np.save(out_dir / "null_text.npy", null_emb.cpu().half().numpy())
    np.save(out_dir / "negative_text.npy", neg_emb.cpu().half().numpy())
    del t5
    torch.cuda.empty_cache()


def chunk_by_group(records, total_workers):
    """Round-robin whole groups across workers so shared features are
    extracted exactly once (per-worker group cache)."""
    groups = {}
    for rec in records:
        groups.setdefault(rec["group_id"], []).append(rec)
    # largest groups first for better balance
    ordered = sorted(groups.values(), key=len, reverse=True)
    chunks = [[] for _ in range(total_workers)]
    for group in ordered:
        min(chunks, key=len).extend(group)
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="raw JSONL manifest")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--ckpt_dir", type=str, default=str(REPO_ROOT / "ckpts"))
    parser.add_argument("--gpu_ids", type=str, default=None,
                        help="comma-separated GPU ids, e.g. '0,1,2'; default: all")
    parser.add_argument("--workers_per_gpu", type=int, default=1,
                        help="keep at 1: each worker holds umT5-XXL (11 GB)")
    parser.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--no_skip_existing", action="store_false", dest="skip_existing")
    args = parser.parse_args()

    records = load_raw_manifest(args.manifest)
    n_groups = len({r["group_id"] for r in records})
    log.info("Loaded %d records in %d groups (%d val, %d test)", len(records), n_groups,
             sum(r["split"] == "val" for r in records),
             sum(r["split"] == "test" for r in records))

    out_dir = args.out_dir
    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    (out_dir / "shared").mkdir(exist_ok=True)
    for split in ("val", "test"):
        (out_dir / f"{split}_gt_audio").mkdir(exist_ok=True)
        (out_dir / f"{split}_gt_video").mkdir(exist_ok=True)

    if args.gpu_ids is not None:
        gpu_ids = [int(x) for x in args.gpu_ids.split(",") if x.strip()]
    else:
        gpu_ids = list(range(torch.cuda.device_count()))
    total_workers = len(gpu_ids) * args.workers_per_gpu
    log.info("Using GPUs %s with %d workers/GPU", gpu_ids, args.workers_per_gpu)

    if mp.get_start_method(allow_none=True) != "spawn":
        mp.set_start_method("spawn", force=True)

    # null / negative text embeddings (single pass on the first GPU, in a
    # subprocess so the 11 GB T5 is freed before the worker pool starts)
    if not ((out_dir / "null_text.npy").exists() and (out_dir / "negative_text.npy").exists()):
        proc = mp.Process(target=precompute_special_texts,
                          args=(out_dir, gpu_ids[0], args.ckpt_dir, args.negative_prompt))
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError("null/negative text precompute failed")
    log.info("null_text.npy / negative_text.npy ready")

    chunks = chunk_by_group(records, total_workers)
    manager = mp.Manager()
    progress_queue = manager.Queue()
    process_args = [
        (chunk, str(out_dir), gpu_ids[i // args.workers_per_gpu], args.ckpt_dir,
         args.skip_existing, progress_queue)
        for i, chunk in enumerate(chunks) if chunk
    ]

    all_rows, all_skipped = [], []
    with mp.Pool(processes=len(process_args)) as pool:
        procs = [pool.apply_async(process_records_on_gpu, a) for a in process_args]
        with tqdm(total=len(records), desc="Extracting features") as pbar:
            done = 0
            while done < len(records):
                try:
                    progress_queue.get(timeout=1)
                    done += 1
                    pbar.update(1)
                except Exception:
                    if all(p.ready() for p in procs):
                        break
        for p in procs:
            rows, skipped = p.get()
            all_rows.extend(rows)
            all_skipped.extend(skipped)

    all_rows.sort(key=lambda r: r["id"])
    with open(out_dir / "manifest.jsonl", "w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if all_skipped:
        with open(out_dir / "skipped.jsonl", "w") as f:
            for row in all_skipped:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.warning("%d tracks skipped; see %s", len(all_skipped), out_dir / "skipped.jsonl")

    with open(out_dir / "meta.json", "w") as f:
        json.dump({
            "sample_rate": SAMPLE_RATE,
            "audio_samples": AUDIO_SAMPLES,
            "latent_len": TARGET_LATENT_LEN,
            "clip_len": TARGET_CLIP_LEN,
            "sync_len": TARGET_SYNC_LEN,
            "duration_sec": DURATION_SEC,
            "negative_prompt": args.negative_prompt,
            "null_text": "null_text.npy",
            "negative_text": "negative_text.npy",
        }, f, indent=2)

    log.info("Done: %d/%d tracks -> %s", len(all_rows), len(records), out_dir)


if __name__ == "__main__":
    main()
