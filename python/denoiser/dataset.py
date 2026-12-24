from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import load_aovs
from .model import pack_features


class RenderPairDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "train", augment: bool = False):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.items = [it for it in manifest["pairs"] if it["split"] == split]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.items[idx]
        noisy = load_aovs(self.root / item["noisy"])
        ref = load_aovs(self.root / item["reference"])
        color = torch.from_numpy(noisy["color"].transpose(2, 0, 1))
        albedo = torch.from_numpy(noisy["albedo"].transpose(2, 0, 1))
        normal = torch.from_numpy(noisy["normal"].transpose(2, 0, 1))
        depth = torch.from_numpy(noisy["depth"].transpose(2, 0, 1))
        target = torch.from_numpy(ref["color"].transpose(2, 0, 1))
        if self.augment and torch.rand(()) < 0.5:
            color = torch.flip(color, dims=[2])
            albedo = torch.flip(albedo, dims=[2])
            normal = torch.flip(normal, dims=[2])
            normal[0] = -normal[0]
            depth = torch.flip(depth, dims=[2])
            target = torch.flip(target, dims=[2])
        feat = pack_features(color[None], albedo[None], normal[None], depth[None])[0]
        target_log = torch.log1p(torch.clamp(target, min=0.0))
        return {"feat": feat, "target_log": target_log, "target": target, "noisy": color}
