#!/usr/bin/env python3
"""Compare CPU and CUDA renders with the same scene, seed, and sample count."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from denoiser.io import read_pfm


def render(binary: Path, scene: str, width: int, height: int, spp: int, seed: int, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary),
        "--scene",
        scene,
        "--width",
        str(width),
        "--height",
        str(height),
        "--spp",
        str(spp),
        "--seed-offset",
        str(seed),
        "--out",
        str(out),
    ]
    subprocess.check_call(cmd)


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a.astype(np.float64) - b.astype(np.float64)
    abs_diff = np.abs(diff)
    per_pixel = np.mean(abs_diff, axis=2)
    return {
        "mean_a": [float(x) for x in a.mean(axis=(0, 1))],
        "mean_b": [float(x) for x in b.mean(axis=(0, 1))],
        "mae": float(abs_diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max_abs": float(abs_diff.max()),
        "p50_pixel_mae": float(np.percentile(per_pixel, 50)),
        "p95_pixel_mae": float(np.percentile(per_pixel, 95)),
        "p99_pixel_mae": float(np.percentile(per_pixel, 99)),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", default="build/pt_cpu")
    p.add_argument("--cuda", default="build-cuda/pt_cuda")
    p.add_argument("--out", default="results/gpu/consistency")
    p.add_argument("--scene", default="cornell")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--spp", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ref-spp", type=int, default=256)
    p.add_argument("--low-spp", type=int, default=32)
    p.add_argument("--tol-mae", type=float, default=0.05)
    p.add_argument("--tol-converge", type=float, default=0.08)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "scene": args.scene,
        "width": args.width,
        "height": args.height,
        "spp": args.spp,
        "seed": args.seed,
        "status": "not measured",
    }

    cuda_bin = Path(args.cuda)
    if not cuda_bin.exists():
        report["reason"] = f"missing CUDA binary {cuda_bin}"
        (out / "consistency.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        return 0

    probe = subprocess.run([str(cuda_bin), "--help"], capture_output=True, text=True)
    # pt_cuda --help still checks the device and returns 2 if none is present.
    device_probe = subprocess.run(
        [str(cuda_bin), "--scene", "cornell", "--width", "8", "--height", "8", "--spp", "1", "--out", str(out / "probe")],
        capture_output=True,
        text=True,
    )
    if device_probe.returncode != 0:
        report["reason"] = (device_probe.stderr or device_probe.stdout or "CUDA render failed").strip()
        (out / "consistency.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        return 0

    cpu_prefix = out / "cpu_match"
    cuda_prefix = out / "cuda_match"
    render(Path(args.cpu), args.scene, args.width, args.height, args.spp, args.seed, cpu_prefix)
    render(cuda_bin, args.scene, args.width, args.height, args.spp, args.seed, cuda_prefix)
    cpu_img = read_pfm(str(cpu_prefix) + ".pfm")
    cuda_img = read_pfm(str(cuda_prefix) + ".pfm")
    match = stats(cpu_img, cuda_img)

    ref_prefix = out / "cpu_ref"
    cpu_low = out / "cpu_low"
    cuda_low = out / "cuda_low"
    render(Path(args.cpu), args.scene, args.width, args.height, args.ref_spp, 0, ref_prefix)
    render(Path(args.cpu), args.scene, args.width, args.height, args.low_spp, 0, cpu_low)
    render(cuda_bin, args.scene, args.width, args.height, args.low_spp, 0, cuda_low)
    ref = read_pfm(str(ref_prefix) + ".pfm")
    cpu_conv = stats(read_pfm(str(cpu_low) + ".pfm"), ref)
    cuda_conv = stats(read_pfm(str(cuda_low) + ".pfm"), ref)

    report = {
        "status": "measured",
        "scene": args.scene,
        "width": args.width,
        "height": args.height,
        "spp": args.spp,
        "seed": args.seed,
        "match": match,
        "match_pass": match["mae"] <= args.tol_mae,
        "convergence": {
            "ref_spp": args.ref_spp,
            "low_spp": args.low_spp,
            "cpu_vs_ref": cpu_conv,
            "cuda_vs_ref": cuda_conv,
            "cpu_pass": cpu_conv["mae"] <= args.tol_converge,
            "cuda_pass": cuda_conv["mae"] <= args.tol_converge,
        },
        "tolerances": {"match_mae": args.tol_mae, "converge_mae": args.tol_converge},
    }
    (out / "consistency.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
