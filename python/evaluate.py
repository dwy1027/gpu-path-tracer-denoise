#!/usr/bin/env python3
"""Render evaluation scenes, denoise, and write metrics plus comparison figures."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from denoiser.filters import denoise_classical
from denoiser.io import auto_exposure, load_aovs, read_pfm, reinhard, save_png, write_pfm
from denoiser.metrics import evaluate_pair
from infer import denoise_learned, load_model
import torch


SCENES = ["cornell", "spheres", "studio"]


def render(binary: Path, scene: str, width: int, height: int, spp: int, seed: int, out: Path) -> float:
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
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    seconds = wall
    for line in proc.stdout.splitlines():
        if line.startswith("render_seconds="):
            seconds = float(line.split("=", 1)[1])
    (out.parent / (out.name + "_render.log")).write_text(proc.stdout + proc.stderr)
    return seconds


def panel_image(img: np.ndarray, exposure: float) -> np.ndarray:
    return np.clip(reinhard(img, exposure), 0.0, 1.0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--binary", default="build/pt_cpu")
    p.add_argument("--checkpoint", default="checkpoints/denoiser.pt")
    p.add_argument("--out", default="results/cpu_eval")
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--height", type=int, default=96)
    p.add_argument("--low-spp", type=int, default=4)
    p.add_argument("--high-spp", type=int, default=128)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    binary = Path(args.binary)
    device = torch.device(args.device)
    model = load_model(Path(args.checkpoint), device)

    rows = []
    log_lines = []
    for scene in SCENES:
        noisy_prefix = out / f"{scene}_noisy"
        ref_prefix = out / f"{scene}_ref"
        t_noisy = render(binary, scene, args.width, args.height, args.low_spp, 7, noisy_prefix)
        t_ref = render(binary, scene, args.width, args.height, args.high_spp, 0, ref_prefix)
        noisy = load_aovs(noisy_prefix)
        ref = read_pfm(str(ref_prefix) + ".pfm")
        exposure = auto_exposure(ref)

        noisy_metrics = evaluate_pair(noisy["color"], ref)
        atrous, t_atrous = denoise_classical(noisy["color"], noisy["albedo"], noisy["normal"], noisy["depth"], "atrous")
        bilateral, t_bilateral = denoise_classical(
            noisy["color"], noisy["albedo"], noisy["normal"], noisy["depth"], "bilateral"
        )
        learned, t_learned = denoise_learned(model, noisy, device)

        write_pfm(out / f"{scene}_atrous.pfm", atrous)
        write_pfm(out / f"{scene}_bilateral.pfm", bilateral)
        write_pfm(out / f"{scene}_learned.pfm", learned)
        save_png(out / f"{scene}_noisy.png", noisy["color"], exposure)
        save_png(out / f"{scene}_ref.png", ref, exposure)
        save_png(out / f"{scene}_atrous.png", atrous, exposure)
        save_png(out / f"{scene}_bilateral.png", bilateral, exposure)
        save_png(out / f"{scene}_learned.png", learned, exposure)

        atrous_m = evaluate_pair(atrous, ref)
        bilateral_m = evaluate_pair(bilateral, ref)
        learned_m = evaluate_pair(learned, ref)

        row = {
            "scene": scene,
            "width": args.width,
            "height": args.height,
            "low_spp": args.low_spp,
            "high_spp": args.high_spp,
            "render_seconds_noisy": t_noisy,
            "render_seconds_ref": t_ref,
            "denoise_seconds_atrous": t_atrous,
            "denoise_seconds_bilateral": t_bilateral,
            "denoise_seconds_learned": t_learned,
            "noisy": noisy_metrics,
            "atrous": atrous_m,
            "bilateral": bilateral_m,
            "learned": learned_m,
        }
        rows.append(row)
        log_lines.append(json.dumps(row))
        print(
            f"{scene}: noisy PSNR={noisy_metrics['psnr']:.3f} SSIM={noisy_metrics['ssim']:.4f} | "
            f"atrous PSNR={atrous_m['psnr']:.3f} SSIM={atrous_m['ssim']:.4f} | "
            f"bilateral PSNR={bilateral_m['psnr']:.3f} SSIM={bilateral_m['ssim']:.4f} | "
            f"learned PSNR={learned_m['psnr']:.3f} SSIM={learned_m['ssim']:.4f}"
        )

        fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
        panels = [
            ("noisy", noisy["color"]),
            ("A-trous", atrous),
            ("bilateral", bilateral),
            ("U-Net", learned),
            ("reference", ref),
        ]
        for ax, (title, img) in zip(axes, panels):
            ax.imshow(panel_image(img, exposure))
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{scene}  {args.width}x{args.height}  {args.low_spp} spp vs {args.high_spp} spp")
        fig.tight_layout()
        fig.savefig(out / f"{scene}_compare.png", dpi=140)
        plt.close(fig)

    summary = {
        "command": "python/evaluate.py",
        "binary": str(binary),
        "width": args.width,
        "height": args.height,
        "low_spp": args.low_spp,
        "high_spp": args.high_spp,
        "device": str(device),
        "scenes": rows,
        "gpu": {
            "cuda_render_seconds": "not measured",
            "tensorrt_denoise_seconds": "not measured",
            "note": "This environment has no GPU. Run scripts/run_gpu.sh on the RTX 4090.",
        },
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "metrics.log").write_text("\n".join(log_lines) + "\n")

    labels = [r["scene"] for r in rows]
    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 1.5 * width, [r["noisy"]["psnr"] for r in rows], width, label="noisy")
    ax.bar(x - 0.5 * width, [r["atrous"]["psnr"] for r in rows], width, label="A-trous")
    ax.bar(x + 0.5 * width, [r["bilateral"]["psnr"] for r in rows], width, label="bilateral")
    ax.bar(x + 1.5 * width, [r["learned"]["psnr"] for r in rows], width, label="U-Net")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("PSNR (dB, tonemapped)")
    ax.set_title("Denoising PSNR vs high-spp reference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "psnr_bars.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 1.5 * width, [r["noisy"]["ssim"] for r in rows], width, label="noisy")
    ax.bar(x - 0.5 * width, [r["atrous"]["ssim"] for r in rows], width, label="A-trous")
    ax.bar(x + 0.5 * width, [r["bilateral"]["ssim"] for r in rows], width, label="bilateral")
    ax.bar(x + 1.5 * width, [r["learned"]["ssim"] for r in rows], width, label="U-Net")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("SSIM (tonemapped)")
    ax.set_title("Denoising SSIM vs high-spp reference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "ssim_bars.png", dpi=140)
    plt.close(fig)
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
