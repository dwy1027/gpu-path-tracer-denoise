from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .io import load_aovs
from .model import pack_features


class RenderPairDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        augment: bool = False,
        crop: int = 0,
    ):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.items = [it for it in manifest["pairs"] if it["split"] == split]
        self.augment = augment
        self.crop = crop

    def __len__(self) -> int:
        return len(self.items)

    def _crop_all(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.crop <= 0:
            return tensors
        _, h, w = tensors[0].shape
        ch = min(self.crop, h)
        cw = min(self.crop, w)
        if self.augment:
            top = int(torch.randint(0, h - ch + 1, (1,)).item()) if h > ch else 0
            left = int(torch.randint(0, w - cw + 1, (1,)).item()) if w > cw else 0
        else:
            top = max(0, (h - ch) // 2)
            left = max(0, (w - cw) // 2)
        return [t[:, top : top + ch, left : left + cw] for t in tensors]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.items[idx]
        noisy = load_aovs(self.root / item["noisy"])
        ref = load_aovs(self.root / item["reference"])
        color = torch.from_numpy(noisy["color"].transpose(2, 0, 1))
        albedo = torch.from_numpy(noisy["albedo"].transpose(2, 0, 1))
        normal = torch.from_numpy(noisy["normal"].transpose(2, 0, 1))
        depth = torch.from_numpy(noisy["depth"].transpose(2, 0, 1))
        target = torch.from_numpy(ref["color"].transpose(2, 0, 1))
        color, albedo, normal, depth, target = self._crop_all([color, albedo, normal, depth, target])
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
