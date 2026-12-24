#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from denoiser.filters import atrous_svgf
from denoiser.io import read_pfm, write_pfm
from denoiser.metrics import psnr, ssim
from denoiser.model import DenoiseUNet, pack_features
import torch


def test_metrics_identity():
    img = np.random.rand(16, 16, 3).astype(np.float32)
    assert psnr(img, img) >= 90.0
    assert ssim(img, img) > 0.99


def test_pfm_roundtrip(tmp_path: Path):
    img = np.linspace(0, 1, 12, dtype=np.float32).reshape(2, 2, 3)
    path = tmp_path / "t.pfm"
    write_pfm(path, img)
    back = read_pfm(path)
    assert np.allclose(img, back)


def test_atrous_runs():
    rng = np.random.default_rng(0)
    color = rng.random((12, 12, 3), dtype=np.float32)
    albedo = np.full_like(color, 0.5)
    normal = np.zeros_like(color)
    normal[..., 2] = 1.0
    depth = np.ones((12, 12, 3), dtype=np.float32)
    out = atrous_svgf(color, albedo, normal, depth, iterations=2)
    assert out.shape == color.shape
    assert np.isfinite(out).all()


def test_unet_forward():
    model = DenoiseUNet()
    color = torch.rand(1, 3, 32, 32)
    albedo = torch.rand(1, 3, 32, 32)
    normal = torch.rand(1, 3, 32, 32)
    depth = torch.rand(1, 3, 32, 32)
    feat = pack_features(color, albedo, normal, depth)
    out = model(feat)
    assert out.shape == (1, 3, 32, 32)


def main() -> int:
    test_metrics_identity()
    tmp = Path("/tmp/pt_py_test")
    tmp.mkdir(exist_ok=True)
    test_pfm_roundtrip(tmp)
    test_atrous_runs()
    test_unet_forward()
    print("python tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
