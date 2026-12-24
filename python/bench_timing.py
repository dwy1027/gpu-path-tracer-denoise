#!/usr/bin/env python3
"""Warm-up plus median timing for renders, classical denoisers, and U-Net inference."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from denoiser.io import load_aovs
from denoiser.model import pack_features, unpack_radiance
from infer import denoise_learned, load_model


def median(xs: list[float]) -> float:
    return float(statistics.median(xs)) if xs else float("nan")


def time_render(binary: Path, scene: str, width: int, height: int, spp: int, out: Path, warmup: int, runs: int) -> dict:
    cmd_base = [
        str(binary),
        "--scene",
        scene,
        "--width",
        str(width),
        "--height",
        str(height),
        "--spp",
        str(spp),
        "--out",
        str(out),
    ]
    for _ in range(warmup):
        subprocess.check_call(cmd_base, stdout=subprocess.DEVNULL)
    samples = []
    for i in range(runs):
        proc = subprocess.run(cmd_base, check=True, capture_output=True, text=True)
        seconds = None
        for line in proc.stdout.splitlines():
            if line.startswith("render_seconds="):
                seconds = float(line.split("=", 1)[1])
        if seconds is None:
            raise RuntimeError(proc.stdout)
        samples.append(seconds)
    return {"warmup": warmup, "runs": runs, "samples": samples, "median": median(samples)}


def time_denoise_bin(binary: Path, method: str, device: str, prefix: Path, out: Path, warmup: int, runs: int) -> dict:
    cmd = [
        str(binary),
        "--input",
        str(prefix),
        "--out",
        str(out),
        "--method",
        method,
        "--device",
        device,
        "--warmup",
        str(warmup),
    ]
    samples = []
    for _ in range(runs):
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        seconds = None
        for line in proc.stdout.splitlines():
            if line.startswith("denoise_seconds="):
                seconds = float(line.split("=", 1)[1])
        if seconds is None:
            raise RuntimeError(proc.stdout)
        samples.append(seconds)
    return {"warmup": warmup, "runs": runs, "samples": samples, "median": median(samples)}


def time_unet(checkpoint: Path, prefix: Path, device: torch.device, warmup: int, runs: int) -> dict:
    model = load_model(checkpoint, device)
    aovs = load_aovs(prefix)
    for _ in range(warmup):
        denoise_learned(model, aovs, device)
    samples = []
    for _ in range(runs):
        _, seconds = denoise_learned(model, aovs, device)
        samples.append(seconds)
    return {"warmup": warmup, "runs": runs, "samples": samples, "median": median(samples), "device": str(device)}


def time_onnx(onnx_path: Path, prefix: Path, warmup: int, runs: int) -> dict:
    try:
        import onnxruntime as ort
    except ImportError:
        return {"status": "not measured", "reason": "onnxruntime is not installed"}
    if not onnx_path.exists():
        return {"status": "not measured", "reason": f"missing {onnx_path}"}
    providers = ort.get_available_providers()
    use = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in providers else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=use)
    aovs = load_aovs(prefix)
    color = torch.from_numpy(aovs["color"].transpose(2, 0, 1)[None])
    albedo = torch.from_numpy(aovs["albedo"].transpose(2, 0, 1)[None])
    normal = torch.from_numpy(aovs["normal"].transpose(2, 0, 1)[None])
    depth = torch.from_numpy(aovs["depth"].transpose(2, 0, 1)[None])
    feat = pack_features(color, albedo, normal, depth).numpy().astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"features": feat})
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"features": feat})
        samples.append(time.perf_counter() - t0)
    return {
        "status": "measured",
        "providers": sess.get_providers(),
        "cuda_ep": "CUDAExecutionProvider" in sess.get_providers(),
        "warmup": warmup,
        "runs": runs,
        "samples": samples,
        "median": median(samples),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/gpu/timing.json")
    p.add_argument("--cpu", default="build/pt_cpu")
    p.add_argument("--cuda", default="build-cuda/pt_cuda")
    p.add_argument("--denoise-cpu", default="build/pt_denoise")
    p.add_argument("--denoise-cuda", default="build-cuda/pt_denoise_cuda")
    p.add_argument("--checkpoint", default="checkpoints/denoiser_gpu.pt")
    p.add_argument("--onnx", default="checkpoints/denoiser_gpu.onnx")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--runs", type=int, default=7)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--spp", type=int, default=32)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / "timing_work"
    work.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "warmup": args.warmup,
        "runs": args.runs,
        "width": args.width,
        "height": args.height,
        "spp": args.spp,
        "tensorrt": {"status": "not measured", "reason": "filled by run_gpu.sh if trtexec runs"},
    }

    cpu_prefix = work / "cornell_cpu"
    report["cpu_render"] = time_render(Path(args.cpu), "cornell", args.width, args.height, args.spp, cpu_prefix, args.warmup, args.runs)

    cuda_ok = Path(args.cuda).exists()
    if cuda_ok:
        probe = subprocess.run(
            [args.cuda, "--scene", "cornell", "--width", "8", "--height", "8", "--spp", "1", "--out", str(work / "probe")],
            capture_output=True,
            text=True,
        )
        cuda_ok = probe.returncode == 0
    if cuda_ok:
        cuda_prefix = work / "cornell_cuda"
        report["cuda_render"] = time_render(
            Path(args.cuda), "cornell", args.width, args.height, args.spp, cuda_prefix, args.warmup, args.runs
        )
        if Path(args.denoise_cuda).exists():
            report["cuda_atrous"] = time_denoise_bin(
                Path(args.denoise_cuda), "atrous", "cuda", cuda_prefix, work / "atrous_cuda", args.warmup, args.runs
            )
            report["cuda_bilateral"] = time_denoise_bin(
                Path(args.denoise_cuda), "bilateral", "cuda", cuda_prefix, work / "bilateral_cuda", args.warmup, args.runs
            )
    else:
        report["cuda_render"] = {"status": "not measured", "reason": "CUDA renderer unavailable"}
        report["cuda_atrous"] = {"status": "not measured"}
        report["cuda_bilateral"] = {"status": "not measured"}

    if Path(args.denoise_cpu).exists():
        report["cpu_atrous"] = time_denoise_bin(
            Path(args.denoise_cpu), "atrous", "cpu", cpu_prefix, work / "atrous_cpu", 0, max(1, args.runs // 2)
        )
        report["cpu_bilateral"] = time_denoise_bin(
            Path(args.denoise_cpu), "bilateral", "cpu", cpu_prefix, work / "bilateral_cpu", 0, max(1, args.runs // 2)
        )

    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        report["unet_pytorch"] = time_unet(ckpt, cpu_prefix, device, args.warmup, args.runs)
        report["unet_onnx"] = time_onnx(Path(args.onnx), cpu_prefix, args.warmup, args.runs)
    else:
        report["unet_pytorch"] = {"status": "not measured", "reason": f"missing {ckpt}"}
        report["unet_onnx"] = {"status": "not measured", "reason": f"missing {ckpt}"}

    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
