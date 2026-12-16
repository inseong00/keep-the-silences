"""wandb logger + metric integrator + timers for Foley-Omni fine-tuning.

Ported from ACMAudio (acmaudio/utils/{logger,log_integrator,time_estimator,
tensor_utils}.py) with the following changes:
  - EmailSender / timezone / SLURM email hooks removed
  - wandb entity/mode/tags are configurable
  - log_string writes to wandb run summary (avoids stepless wandb.log)
  - Integrator.reset_except_hooks also clears binned tensors (upstream leak)
"""

import datetime
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio


def info_if_rank_zero(logger, msg: str):
    if torch.distributed.get_rank() == 0:
        logger.info(msg)


def plot_spectrogram(spectrogram: np.ndarray, title=None, ylabel="freq_bin", ax=None):
    if ax is None:
        _, ax = plt.subplots(1, 1)
    if title is not None:
        ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.imshow(spectrogram, origin="lower", aspect="auto", interpolation="nearest")


def distribute_into_histogram(loss: torch.Tensor,
                              t: torch.Tensor,
                              num_bins: int = 25):
    """t must be normalized to [0, 1)."""
    loss = loss.detach().flatten().float()
    t = t.detach().flatten()
    t = (t.clamp(0, 1 - 1e-6) * num_bins).long()
    hist = torch.zeros(num_bins, device=loss.device)
    count = torch.zeros(num_bins, device=loss.device)
    hist.scatter_add_(0, t, loss)
    count.scatter_add_(0, t, torch.ones_like(loss))
    return hist, count


class TimeEstimator:

    def __init__(self, total_iter: int, step_size: int, ema_alpha: float = 0.7):
        self.avg_time_window = []
        self.exp_avg_time = None
        self.alpha = ema_alpha
        self.last_time = time.time()
        self.total_iter = total_iter
        self.step_size = step_size
        self._buffering_exp = True

    def update(self):
        curr_time = time.time()
        time_per_iter = curr_time - self.last_time
        self.last_time = curr_time
        self._record(time_per_iter)

    def _record(self, time_per_iter: float):
        self.avg_time_window.append(time_per_iter)
        if self._buffering_exp:
            if self.exp_avg_time is not None:
                # discard the first call to not pollute the ema
                self._buffering_exp = False
            self.exp_avg_time = time_per_iter
        else:
            self.exp_avg_time = self.alpha * self.exp_avg_time + (1 - self.alpha) * time_per_iter

    def get_est_remaining(self, it: int):
        if self.exp_avg_time is None:
            return 0
        return (self.total_iter - it) * self.exp_avg_time / self.step_size

    def get_and_reset_avg_time(self):
        if not self.avg_time_window:
            return 0.0
        avg = sum(self.avg_time_window) / len(self.avg_time_window) / self.step_size
        self.avg_time_window = []
        return avg


class PartialTimeEstimator(TimeEstimator):
    """For spans where start and end do not align (e.g. dataloader wait)."""

    def update(self):
        raise RuntimeError("Use start()/end() for PartialTimeEstimator")

    def start(self):
        self.last_time = time.time()

    def end(self):
        assert self.last_time is not None, "call start() before end()"
        time_per_iter = time.time() - self.last_time
        self.last_time = None
        self._record(time_per_iter)


class WanDBLogger:
    """wandb + python-logger + on-disk artifact logger; rank0 owns wandb."""

    def __init__(self,
                 exp_id: str,
                 run_dir: Union[Path, str],
                 py_logger: logging.Logger,
                 *,
                 is_rank0: bool = False,
                 wandb_project: str = "foley-omni",
                 wandb_entity: Optional[str] = None,
                 wandb_mode: str = "online",
                 wandb_tags: Optional[list] = None,
                 wandb_config: Optional[dict] = None):
        self.exp_id = exp_id
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.py_log = py_logger

        if is_rank0:
            import wandb as _wandb
            self._wandb = _wandb
            self._run = _wandb.init(
                project=wandb_project,
                entity=wandb_entity,
                name=exp_id,
                dir=str(self.run_dir),
                mode=wandb_mode,
                tags=list(wandb_tags) if wandb_tags else None,
                config=wandb_config or {},
                resume="allow",
            )
        else:
            self._wandb = None
            self._run = None

        try:
            import git
            repo = git.Repo(".")
            git_info = f"{repo.active_branch} {repo.head.commit.hexsha}"
        except Exception:
            git_info = "None"
        self.log_string("git", git_info)

        # attached by the trainer
        self.batch_timer: TimeEstimator = None
        self.data_timer: PartialTimeEstimator = None

        self.nan_count = defaultdict(int)

    def log_scalar(self, tag: str, x: float, it: int):
        if self._wandb is None:
            return
        if math.isnan(x) and "grad_norm" not in tag:
            self.nan_count[tag] += 1
            if self.nan_count[tag] == 10:
                self.py_log.error(f"NaN detected in {tag} for 10 consecutive logs (it={it})")
        else:
            self.nan_count[tag] = 0
        self._wandb.log({tag: x}, step=it)

    def log_metrics(self,
                    prefix: str,
                    metrics: dict,
                    it: int,
                    ignore_timer: bool = False):
        msg = f"{self.exp_id}-{prefix} - it {it:6d}: "
        metrics_msg = ""
        log_dict = {}
        for k, v in sorted(metrics.items()):
            log_dict[f"{prefix}/{k}"] = v
            metrics_msg += f"{k: >10}:{v:.7f},\t"

        if self.batch_timer is not None and not ignore_timer:
            self.batch_timer.update()
            avg_time = self.batch_timer.get_and_reset_avg_time()
            data_time = self.data_timer.get_and_reset_avg_time()
            log_dict[f"{prefix}/avg_time"] = avg_time
            log_dict[f"{prefix}/data_time"] = data_time

            est = datetime.timedelta(seconds=self.batch_timer.get_est_remaining(it))
            if est.days > 0:
                remaining_str = f"{est.days}d {est.seconds // 3600}h"
            else:
                remaining_str = f"{est.seconds // 3600}h {(est.seconds % 3600) // 60}m"
            eta = (datetime.datetime.now().astimezone() + est).strftime("%Y-%m-%d %H:%M:%S %Z")
            msg += f"avg_time:{avg_time:.3f},data:{data_time:.3f},remaining:{remaining_str},eta:{eta},\t"

        if self._wandb is not None:
            self._wandb.log(log_dict, step=it)
        self.py_log.info(f"{msg} {metrics_msg}")

    def log_histogram(self, tag: str, hist: torch.Tensor, it: int):
        if self._wandb is None:
            return
        hist_np = hist.cpu().numpy()
        fig, ax = plt.subplots()
        x_range = np.linspace(0, 1, len(hist_np))
        ax.bar(x_range, hist_np, width=1 / (len(hist_np) - 1))
        self._wandb.log({tag: self._wandb.Image(fig)}, step=it)
        plt.close(fig)

    def log_audio(self,
                  prefix: str,
                  tag: str,
                  waveform: torch.Tensor,
                  it: Optional[int] = None,
                  *,
                  subdir: Optional[Path] = None,
                  sample_rate: int = 16000) -> Path:
        """Saves flac; uploads to wandb only when `it` is given. Returns the
        directory (av_bench consumes the flat <tag>.flac layout when it=None)."""
        audio_dir = self.run_dir / subdir / prefix if subdir is not None else self.run_dir / prefix
        audio_dir.mkdir(exist_ok=True, parents=True)

        name = f"{tag}.flac" if it is None else f"{it:09d}_{tag}.flac"
        waveform = waveform.detach().cpu().float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        torchaudio.save(str(audio_dir / name), waveform, sample_rate=sample_rate,
                        channels_first=True)

        if self._wandb is not None and it is not None:
            wav_np = waveform.numpy()
            if wav_np.ndim == 2:
                wav_np = wav_np.T  # (samples, channels)
            self._wandb.log({f"{prefix}/{tag}": self._wandb.Audio(wav_np, sample_rate=sample_rate)},
                            step=it)
        return Path(audio_dir)

    def log_video(self, prefix: str, tag: str, video_path: Path, it: int):
        """Uploads an already-written mp4 to wandb (rank0 only). Unlike log_audio
        this writes nothing -- the muxing step owns the file on disk."""
        if self._wandb is None or it is None:
            return
        self._wandb.log({f"{prefix}/{tag}": self._wandb.Video(str(video_path), format="mp4")},
                        step=it)

    def log_spectrogram(self,
                        prefix: str,
                        tag: str,
                        spec: torch.Tensor,
                        it: Optional[int],
                        *,
                        subdir: Optional[Path] = None):
        spec_dir = self.run_dir / subdir / prefix if subdir is not None else self.run_dir / prefix
        spec_dir.mkdir(exist_ok=True, parents=True)
        name = f"{tag}.png" if it is None else f"{it:09d}_{tag}.png"

        fig, ax = plt.subplots(1, 1)
        plot_spectrogram(spec.detach().cpu().float().numpy(), ax=ax)
        plt.tight_layout()
        plt.savefig(spec_dir / name)
        if self._wandb is not None and it is not None:
            self._wandb.log({f"{prefix}/{tag}": self._wandb.Image(fig)}, step=it)
        plt.close(fig)

    def log_string(self, tag: str, x: str):
        self.py_log.info(f"{tag} - {x}")
        if self._run is not None:
            self._run.summary[tag] = x

    def log_dict_as_json(self, tag: str, d: dict, it: int):
        self.py_log.info(f"{tag} @ {it}: {json.dumps(d, indent=2, default=str)}")

    def debug(self, x):
        self.py_log.debug(x)

    def info(self, x):
        self.py_log.info(x)

    def warning(self, x):
        self.py_log.warning(x)

    def error(self, x):
        self.py_log.error(x)

    def critical(self, x):
        self.py_log.critical(x)

    def complete(self):
        if self._wandb is not None:
            self._wandb.finish()


class Integrator:
    """Accumulates scalars over iterations; finalize() all-reduce-averages
    across ranks and emits them through the logger on rank0."""

    def __init__(self, logger: WanDBLogger, distributed: bool = True):
        self.values = {}
        self.counts = {}
        self.hooks = []
        self.binned_tensors = {}
        self.binned_tensor_indices = {}
        self.logger = logger
        self.distributed = distributed
        self.local_rank = torch.distributed.get_rank() if distributed else 0
        self.world_size = torch.distributed.get_world_size() if distributed else 1

    def add_scalar(self, key: str, x):
        if isinstance(x, torch.Tensor):
            x = x.detach()
            if x.dtype in (torch.long, torch.int, torch.bool):
                x = x.float()
        if key not in self.values:
            self.counts[key] = 1
            self.values[key] = x
        else:
            self.counts[key] += 1
            self.values[key] += x

    def add_dict(self, tensor_dict: dict):
        for k, v in tensor_dict.items():
            self.add_scalar(k, v)

    def add_binned_tensor(self, key: str, x: torch.Tensor, indices: torch.Tensor):
        """indices must be normalized to [0, 1) (e.g. sigma)."""
        self.binned_tensors.setdefault(key, []).append(x.detach().flatten())
        self.binned_tensor_indices.setdefault(key, []).append(indices.detach().flatten())

    def add_hook(self, hook: Callable):
        self.hooks.append(hook)

    def reset_except_hooks(self):
        self.values = {}
        self.counts = {}
        self.binned_tensors = {}
        self.binned_tensor_indices = {}

    def finalize(self, prefix: str, it: int, ignore_timer: bool = False) -> None:
        for hook in self.hooks:
            k, v = hook(self.values)
            self.add_scalar(k, v)

        outputs = {}
        for k, v in self.values.items():
            avg = v / self.counts[k]
            if self.distributed:
                avg = avg.cuda() if isinstance(avg, torch.Tensor) else torch.tensor(avg).cuda()
                torch.distributed.reduce(avg, dst=0)
                if self.local_rank == 0:
                    outputs[k] = (avg / self.world_size).cpu().item()
            else:
                outputs[k] = avg.item() if isinstance(avg, torch.Tensor) else avg

        if (not self.distributed) or (self.local_rank == 0):
            self.logger.log_metrics(prefix, outputs, it, ignore_timer=ignore_timer)

        for k, v in self.binned_tensors.items():
            x = torch.cat(v, dim=0)
            indices = torch.cat(self.binned_tensor_indices[k], dim=0)
            hist, count = distribute_into_histogram(x, indices)
            if self.distributed:
                torch.distributed.reduce(hist, dst=0)
                torch.distributed.reduce(count, dst=0)
            if (not self.distributed) or (self.local_rank == 0):
                hist = hist / count.clamp(min=1)
                self.logger.log_histogram(f"{prefix}/{k}", hist, it)
