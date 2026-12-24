#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from denoiser.model import DenoiseUNet


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/denoiser.pt")
    p.add_argument("--out", default="checkpoints/denoiser.onnx")
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--width", type=int, default=64)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = DenoiseUNet(in_channels=ckpt.get("in_channels", 10), base=ckpt.get("base", 32))
    model.load_state_dict(ckpt["model"])
    model.eval()
    dummy = torch.zeros(1, 10, args.height, args.width)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["features"],
        output_names=["denoised_log"],
        dynamic_axes={"features": {2: "height", 3: "width"}, "denoised_log": {2: "height", 3: "width"}},
        opset_version=18,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
