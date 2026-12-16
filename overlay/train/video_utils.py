"""Mux generated audio onto the GT video for listening checks.

Preview clips let us hear whether the generated track lines up with the visual
events -- the thing av-benchmark's DeSync only summarizes as a number.

The source video is stream-copied (no re-encode) and always taken from t=0,
matching how prepare_data.py extracted the CLIP/Synchformer features that the
model conditioned on.
"""

import subprocess
from pathlib import Path


def mux_audio_video(video_path, audio_path, out_path, duration: float) -> bool:
    """Write <out_path>.mp4 = video_path's first `duration` seconds + audio_path.

    Never raises: a missing source or a failing ffmpeg returns False so an eval
    round degrades to audio-only instead of killing the run.
    """
    video_path, audio_path, out_path = Path(video_path), Path(audio_path), Path(out_path)
    if not video_path.exists() or not audio_path.exists():
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-i", str(video_path), "-i", str(audio_path),
             "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "copy",            # source is already h264; skip re-encoding
             "-c:a", "aac", "-b:a", "192k",  # browser/wandb playable
             "-t", f"{duration}",
             "-movflags", "+faststart",
             str(out_path)],
            check=True, capture_output=True, timeout=120)
    except Exception:
        return False
    return out_path.exists()
