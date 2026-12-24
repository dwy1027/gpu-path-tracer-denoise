# Results

## CPU measurements

Produced in the CPU-only environment with:

```bash
make cpu
make cpu-eval
```

Primary files:

- `cpu_eval/metrics.json` — PSNR, SSIM, render time, denoise time
- `cpu_eval/evaluate.log` — same metrics, one line per scene
- `cpu_eval/train.log` — U-Net training losses
- `cpu_eval/*_compare.png` — noisy / filter / U-Net / reference panels
- `cpu_eval/psnr_bars.png`, `cpu_eval/ssim_bars.png`, `cpu_eval/train_curve.png`

## GPU measurements

CUDA render time, TensorRT denoise time, and 4090 training numbers are **not measured** here. Run:

```bash
make gpu-all
```

on the WSL2 + RTX 4090 machine described in `docs/WSL2.md`, then commit the logs and images under `results/gpu/`.
