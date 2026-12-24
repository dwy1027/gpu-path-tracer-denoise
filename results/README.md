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

Produced by the owner with `make gpu-all` on an RTX 4090. See `gpu/env.log`, `gpu/*.log`, and `gpu/eval/metrics.json`.

- CUDA 512x512 timings: `gpu/cornell_16spp.log`, `gpu/cornell_64spp.log`, `gpu/cornell_256spp.log`, and the matching spheres/studio logs
- CPU vs CUDA Cornell 128x128 32 spp: `gpu/cornell_cpu.log`, `gpu/cornell_cuda.log`
- Denoising metrics at 256x256: `gpu/eval/metrics.json`, `gpu/evaluate.log`
- CUDA training: `gpu/train.log`
- TensorRT: `gpu/tensorrt.log` records that `trtexec` was not found, so TensorRT denoise time is **not measured**
- The updated `make gpu-all` path writes consistency, CUDA denoiser, and warmup/median timing files. Those new files are **not measured** until the owner reruns the script.
