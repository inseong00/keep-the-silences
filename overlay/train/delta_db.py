#!/usr/bin/env python3
"""Annotation-referenced activity contrast, ΔdB_act-inact (paper §4, Eq. 3).

For each generated track:
    L[n]  = 20 log10( r[n] / max_k r[k] )      frame RMS, 10 ms hop, peak-relative
    ΔdB   = median_{n in A} L[n] - median_{n in I} L[n]
where A are the frames inside the annotated activity intervals and I the rest.
The split-level score is the mean over tracks. Tracks whose role is "ambience"
(one interval covering the whole clip, so I is empty) are excluded, as are tracks
with fewer than 5 frames in A or I.

Usage:
    python train/delta_db.py --pred_dir <dir of <id>.flac|.wav> --intervals intervals.json \
        [--output_json out.json] [--per_track]

intervals.json maps each track id (= audio file stem) to its annotation:
    {"clip_0001_stem_01": {"role": "onset",            # onset | span | ambience
                           "duration": 8.04,            # optional: audio is cut to this
                           "intervals": [[1.22, 1.34], [2.45, 2.55]]},
     ...}
"""

import argparse
import json
import logging
from pathlib import Path

import librosa
import numpy as np

log = logging.getLogger(__name__)

SR = 16000
FRAME = 1024
HOP = 160          # 10 ms at 16 kHz
MIN_FRAMES = 5


def frame_db(y):
    """Per-frame RMS in dB relative to the track's peak frame, plus frame times."""
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    t = librosa.frames_to_time(np.arange(len(db)), sr=SR, hop_length=HOP)
    return db, t


def interval_mask(intervals, t):
    m = np.zeros(len(t), dtype=bool)
    for a, b in intervals:
        m |= (t >= a) & (t < b)
    return m


def track_contrast(y, intervals):
    """ΔdB_act-inact of one waveform, or None if A or I is (nearly) empty."""
    db, t = frame_db(y)
    act = interval_mask(intervals, t)
    inact = ~act
    if act.sum() < MIN_FRAMES or inact.sum() < MIN_FRAMES:
        return None
    a, i = float(np.median(db[act])), float(np.median(db[inact]))
    return {"delta_db": a - i, "active_db": a, "inactive_db": i}


def _audio_index(directory):
    index = {}
    for pattern in ("*.flac", "*.wav"):
        for p in Path(directory).glob(pattern):
            index[p.stem] = p
    return index


def score_dir(pred_dir, ann):
    """Returns ({"delta_db": mean, "n_tracks": k, ...}, per_track list)."""
    preds = _audio_index(pred_dir)
    missing = sorted(set(ann) - set(preds))
    if missing:
        log.warning("%d annotated ids have no audio in %s (e.g. %s)",
                    len(missing), pred_dir, missing[:3])
    rows = []
    for rid, entry in sorted(ann.items()):
        if rid not in preds or entry.get("role") == "ambience":
            continue
        y, _ = librosa.load(str(preds[rid]), sr=SR, mono=True)
        if entry.get("duration") is not None:
            y = y[:int(round(entry["duration"] * SR))]
        res = track_contrast(y, entry["intervals"])
        if res is not None:
            rows.append({"id": rid, "role": entry.get("role"), **res})
    if not rows:
        raise RuntimeError("no scorable tracks (check ids / roles / intervals)")
    summary = {k: float(np.mean([r[k] for r in rows]))
               for k in ("delta_db", "active_db", "inactive_db")}
    summary["n_tracks"] = len(rows)
    return summary, rows


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred_dir", type=Path, required=True)
    parser.add_argument("--intervals", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--per_track", action="store_true", help="include per-track rows")
    args = parser.parse_args()

    with open(args.intervals) as f:
        ann = json.load(f)
    ann.pop("_meta", None)
    summary, rows = score_dir(args.pred_dir, ann)
    out = {**summary, "tracks": rows} if args.per_track else summary
    print(json.dumps(summary, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
