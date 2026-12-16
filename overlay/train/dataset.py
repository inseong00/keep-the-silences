"""Dataset over precomputed selective-V2A features (see train/prepare_data.py).

Each item carries both endpoints of the two flow-matching paths:
  x1    -- single-track latent (target; VAE posterior sample)
  mixed -- mixed-track latent (bridge source for separation; posterior mean)
The task coin (mixed vs noise source) is flipped in the train loop, not here.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CLIP_SHAPE = (80, 1024)
SYNC_SHAPE = (240, 768)


def _load_npy(path):
    return torch.from_numpy(np.load(path).copy())


class V2STFeatureDataset(Dataset):
    """Yields one clip's features; CFG dropout uses two independent coins
    (video = clip+sync jointly zeroed, text = replaced by the T5("") embedding),
    matching the null conditioning used at inference (_make_zero_feature_like)."""

    def __init__(self,
                 data_dir,
                 split: str = "train",
                 null_video_prob: float = 0.1,
                 null_text_prob: float = 0.1,
                 sample_posterior: bool = True,
                 apply_cfg_dropout: bool = True,
                 sync_feature: str = "sync"):
        self.data_dir = Path(data_dir)
        self.null_video_prob = null_video_prob
        self.null_text_prob = null_text_prob
        self.sample_posterior = sample_posterior
        self.apply_cfg_dropout = apply_cfg_dropout
        # which manifest column supplies the sync features:
        #   "sync"       — group-shared plain Synchformer (all-events timing)
        #   "selva_sync" — per-track TextSynch (text-conditioned; extract_selva_sync.py)
        self.sync_feature = sync_feature

        manifest_path = self.data_dir / "manifest.jsonl"
        self.rows = []
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("split", "train") == split:
                    self.rows.append(row)
        if not self.rows:
            raise ValueError(f"no '{split}' rows in {manifest_path}")
        missing = sum(self.sync_feature not in r for r in self.rows)
        if missing:
            raise ValueError(
                f"sync_feature '{self.sync_feature}' missing from {missing}/"
                f"{len(self.rows)} '{split}' rows of {manifest_path} — run the "
                f"corresponding extraction/manifest update first")

        self.null_text = _load_npy(self.data_dir / "null_text.npy").float()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        mean = _load_npy(self.data_dir / row["latent_mean"]).float()  # [314, 20]
        if self.sample_posterior:
            std = _load_npy(self.data_dir / row["latent_std"]).float()
            x1 = mean + std * torch.randn_like(mean)
        else:
            x1 = mean

        # bridge source: deterministic encode (posterior mean) of the mixed track
        mixed = _load_npy(self.data_dir / row["mixed_mean"]).float()  # [314, 20]

        clip = _load_npy(self.data_dir / row["clip"]).float()  # [80, 1024]
        sync = _load_npy(self.data_dir / row[self.sync_feature]).float()  # [240, 768]
        text = _load_npy(self.data_dir / row["text"]).float()  # [L, 4096]

        if self.apply_cfg_dropout:
            if torch.rand(1).item() < self.null_video_prob:
                clip = torch.zeros(CLIP_SHAPE)
                sync = torch.zeros(SYNC_SHAPE)
            if torch.rand(1).item() < self.null_text_prob:
                text = self.null_text.clone()

        return {"x1": x1, "mixed": mixed, "text": text, "clip": clip, "sync": sync,
                "id": row["id"], "group_id": row.get("group_id", row["id"])}


def collate_v2st(batch):
    """Keep lists: the model forward takes lists (text is ragged)."""
    return {
        "x1": [b["x1"] for b in batch],
        "mixed": [b["mixed"] for b in batch],
        "text": [b["text"] for b in batch],
        "clip": [b["clip"] for b in batch],
        "sync": [b["sync"] for b in batch],
        "ids": [b["id"] for b in batch],
        "group_ids": [b["group_id"] for b in batch],
    }
