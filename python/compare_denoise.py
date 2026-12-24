#!/usr/bin/env python3
"""Compare CPU and CUDA classical denoisers on the same AOV inputs."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from denoiser.io import read_pfm


def run(binary: Path, method: str, device: str, prefix: Path, out: Path) -> None:
    subprocess.check_call(
        [str(binary), "--input", str(prefix), "--out", str(out), "--method", method, "--device", device]
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--cpu", default="build/pt_denoise")
    p.add_argument("--cuda", default="build-cuda/pt_denoise_cuda")
    p.add_argument("--out", default="results/gpu/denoise_match.json")
    p.add_argument("--tol", type=float, default=1e-4)
    args = p.parse_args()

    report = {"status": "not measured", "tol": args.tol}
    cuda = Path(args.cuda)
    if not cuda.exists():
        report["reason"] = f"missing {cuda}"
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        return 0

    work = Path(args.out).parent / "denoise_match"
    work.mkdir(parents=True, exist_ok=True)
    prefix = Path(args.input)
    methods = {}
    try:
        for method in ("atrous", "bilateral"):
            cpu_out = work / f"{method}_cpu"
            cuda_out = work / f"{method}_cuda"
            run(Path(args.cpu), method, "cpu", prefix, cpu_out)
            run(cuda, method, "cuda", prefix, cuda_out)
            a = read_pfm(str(cpu_out) + ".pfm")
            b = read_pfm(str(cuda_out) + ".pfm")
            mae = float(np.mean(np.abs(a - b)))
            methods[method] = {"mae": mae, "max_abs": float(np.max(np.abs(a - b))), "pass": mae <= args.tol}
        report = {"status": "measured", "tol": args.tol, "methods": methods}
    except subprocess.CalledProcessError as exc:
        report["reason"] = str(exc)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
