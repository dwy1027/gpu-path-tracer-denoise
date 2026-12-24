#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from denoiser.filters import denoise_classical
from denoiser.io import load_aovs, save_png, write_pfm
from denoiser.model import DenoiseUNet, pack_features, unpack_radiance


def load_model(path: Path, device: torch.device) -> DenoiseUNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = DenoiseUNet(in_channels=ckpt.get("in_channels", 10), base=ckpt.get("base", 32))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def denoise_learned(model: DenoiseUNet, aovs: dict, device: torch.device) -> tuple[np.ndarray, float]:
    color = torch.from_numpy(aovs["color"].transpose(2, 0, 1)[None]).to(device)
    albedo = torch.from_numpy(aovs["albedo"].transpose(2, 0, 1)[None]).to(device)
    normal = torch.from_numpy(aovs["normal"].transpose(2, 0, 1)[None]).to(device)
    depth = torch.from_numpy(aovs["depth"].transpose(2, 0, 1)[None]).to(device)
    feat = pack_features(color, albedo, normal, depth)
    t0 = time.perf_counter()
    with torch.no_grad():
        pred = unpack_radiance(model(feat))[0].cpu().numpy().transpose(1, 2, 0)
    return pred.astype(np.float32), time.perf_counter() - t0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="prefix of noisy PFM AOVs")
    p.add_argument("--out", required=True)
    p.add_argument("--method", choices=["atrous", "bilateral", "learned"], default="learned")
    p.add_argument("--checkpoint", default="checkpoints/denoiser.pt")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    aovs = load_aovs(args.input)
    if args.method == "learned":
        device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        model = load_model(Path(args.checkpoint), device)
        pred, seconds = denoise_learned(model, aovs, device)
    else:
        pred, seconds = denoise_classical(aovs["color"], aovs["albedo"], aovs["normal"], aovs["depth"], args.method)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_pfm(str(out) + ".pfm", pred)
    save_png(str(out) + ".png", pred)
    print(f"denoise_seconds={seconds:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
