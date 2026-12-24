# GPU path tracer with learned denoising

A physically based Monte Carlo path tracer with a CPU reference implementation, a CUDA backend that shares the same math, and two denoisers: a classical A-trous / joint-bilateral baseline and a small U-Net trained on low-spp vs high-spp pairs produced by this renderer.

The CPU path, unit tests, dataset generation, training, and PSNR/SSIM evaluation run without a GPU. CUDA rendering and GPU training were measured on the owner RTX 4090. TensorRT inference stays **not measured** because `trtexec` was not available during that run.

## Motivation

Low sample counts make path-traced images noisy. A useful denoiser needs the renderer to emit auxiliary buffers (albedo, normal, depth) and a reference image at high sample count. This repository keeps the integrator, materials, and acceleration structure in one place so the CPU reference and the CUDA kernel implement the same estimator, then uses those renders to compare a hand-written filter against a learned model.

## Architecture

```
                 +------------------+
   scene/mesh -->|  SAH BVH build   |
                 +--------+---------+
                          |
          +---------------+----------------+
          |                                |
          v                                v
   CPU path tracer                  CUDA megakernel
   (OpenMP, same headers)           (sm_89 default)
          |                                |
          +---------------+----------------+
                          |
                          v
              beauty + albedo/normal/depth AOVs
                          |
            +-------------+--------------+
            |                            |
            v                            v
     A-trous / bilateral           U-Net (PyTorch)
            |                            |
            +-------------+--------------+
                          |
                          v
                 PSNR / SSIM vs high-spp
```

Shared headers (`include/pt/*.h`) contain the vector math, PCG RNG, BVH traversal, Disney/GGX/Lambert/dielectric BSDFs, environment lighting, MIS, Russian roulette, and the path integrator. The CUDA kernel includes those headers and evaluates the same `trace_path` function.

## Repository layout

```
include/pt/          shared CPU/CUDA headers
src/cpu/             BVH build, OBJ/glTF loaders, CPU renderer
src/cuda/            CUDA renderer and host launch
python/              dataset, training, inference, metrics, ONNX export
scripts/             CPU evaluation, GPU run, CUDA arch detection
tests/               C++ and Python unit tests
scenes/              built-in scene notes and tiny test meshes
results/             measured CPU outputs and GPU placeholders
docs/WSL2.md         owner instructions for the RTX 4090 machine
```

## Features

- SAH BVH with binned construction and 32-byte compact nodes
- Triangle meshes, OBJ loading, and a minimal glTF 2.0 / GLB loader
- Lambert, GGX metal, dielectric, and a Disney-style metallic-roughness BSDF
- Multiple importance sampling of BSDF samples and next-event estimation (area lights and environment)
- Russian roulette, progressive accumulation, environment sky + sun
- AOV outputs: albedo, shading normal, depth
- Classical denoisers: joint bilateral and single-frame SVGF-style A-trous
- Learned U-Net that consumes noisy RGB plus AOVs
- ONNX export; TensorRT engine build is optional on the owner machine

## Build, test, run

CPU build (this environment and CI):

```bash
make cpu
make test
```

Render a scene:

```bash
./build/pt_cpu --scene cornell --width 128 --height 128 --spp 32 --out output/cornell
./build/pt_cpu --scene spheres --width 128 --height 128 --spp 32 --out output/spheres
./build/pt_cpu --scene studio  --width 128 --height 128 --spp 32 --out output/studio
```

Reproduce the CPU measurements:

```bash
make cpu-eval
```

That command generates a small 64x64 training set, trains the U-Net on CPU, exports ONNX, and writes metrics under `results/cpu_eval/`.

CUDA compile (needs `nvcc`; a GPU is required only to run):

```bash
make cuda
# architecture: nvidia-smi compute capability, default sm_89
bash scripts/detect_cuda_arch.sh
```

Owner GPU pipeline:

```bash
make gpu-all
```

`scripts/run_gpu.sh` checks for `cmake`, `nvcc`, `nvidia-smi`, and the Python package `onnxscript` before building. The updated GPU path generates about 400 CUDA-rendered 256x256 pairs from Cornell, spheres, and a procedural random scene, holds out studio, trains with random 128x128 crops, flips, cosine learning-rate decay, and early stopping. It also runs a CPU/CUDA consistency check, CUDA A-trous/bilateral timing, and U-Net timing with warmup and a median of repeated runs.

See [docs/WSL2.md](docs/WSL2.md) for WSL2 + CUDA 13.2 + PyTorch 2.16 steps, including optional TensorRT/`trtexec` setup.

## Results

All numbers below were produced on a CPU-only Linux machine with `make cpu-eval` / the commands recorded in `results/cpu_eval/`. Raw values are in `results/cpu_eval/metrics.json` and `results/cpu_eval/evaluate.log`.

Evaluation setup: 96x96, 4 spp noisy input, 128 spp reference. PSNR and SSIM are computed on Reinhard-tonemapped images with exposure taken from the reference.

| Scene | Noisy PSNR / SSIM | A-trous PSNR / SSIM | Bilateral PSNR / SSIM | U-Net PSNR / SSIM |
| --- | --- | --- | --- | --- |
| cornell | 21.513 / 0.5289 | 23.837 / 0.7087 | 24.742 / 0.7002 | 23.336 / 0.5915 |
| spheres | 24.390 / 0.6422 | 26.932 / 0.7739 | 27.447 / 0.7656 | 26.585 / 0.7157 |
| studio | 21.737 / 0.4276 | 23.429 / 0.6528 | 24.025 / 0.6435 | 23.117 / 0.5307 |

CPU render time for the same 96x96 frames:

| Scene | 4 spp (s) | 128 spp (s) |
| --- | --- | --- |
| cornell | 0.021160 | 0.481923 |
| spheres | 0.011871 | 0.314163 |
| studio | 0.013804 | 0.374938 |

Denoise time on the same CPU (seconds):

| Scene | A-trous | Bilateral | U-Net |
| --- | --- | --- | --- |
| cornell | 5.863 | 0.521 | 0.020 |
| spheres | 5.881 | 0.521 | 0.010 |
| studio | 5.978 | 0.523 | 0.009 |

Training: 42 train pairs and 6 validation pairs at 64x64, 4 spp vs 64 spp, 80 epochs on CPU, 28.520 s. Command log: `results/cpu_eval/train.log`.

Comparison figures:

- `results/cpu_eval/cornell_compare.png`
- `results/cpu_eval/spheres_compare.png`
- `results/cpu_eval/studio_compare.png`
- `results/cpu_eval/psnr_bars.png`
- `results/cpu_eval/ssim_bars.png`
- `results/cpu_eval/train_curve.png`

### GPU measurements

These numbers come from the owner run of `make gpu-all` on an RTX 4090. Raw logs are under `results/gpu/`. `results/gpu/env.log` records `NVIDIA GeForce RTX 4090`, CUDA UMD 13.3, and `nvcc` 13.2.

CUDA render time at 512x512:

| Scene | 16 spp (s) | 64 spp (s) | 256 spp (s) |
| --- | --- | --- | --- |
| cornell | 0.0778811 | 0.149074 | 0.341158 |
| spheres | 0.087415 | 0.12362 | 0.246515 |
| studio | 0.10654 | 0.104247 | 0.260484 |

Cornell 128x128, 32 spp: CPU `0.0472439` s (`results/gpu/cornell_cpu.log`), CUDA `0.0736464` s (`results/gpu/cornell_cuda.log`). At this resolution the CUDA launch overhead dominates, so the CPU path is faster.

A pixel comparison of the committed 8-bit previews `results/gpu/cornell_cpu.png` and `results/gpu/cornell_cuda.png` gives MAE `8.204` and PSNR `23.835` dB. Each preview uses its own auto exposure, and the HDR PFM files were not committed, so this is a preview-image comparison rather than a linear radiance match.

GPU evaluation: 256x256, 4 spp noisy vs 256 spp reference, CUDA renderer, U-Net on CUDA. Raw values: `results/gpu/eval/metrics.json`.

| Scene | Noisy PSNR / SSIM | A-trous | Bilateral | U-Net |
| --- | --- | --- | --- | --- |
| cornell | 21.783 / 0.4262 | 24.860 / 0.7198 | 25.930 / 0.6754 | 21.910 / 0.4121 |
| spheres | 24.359 / 0.5834 | 27.438 / 0.7896 | 28.009 / 0.7673 | 24.408 / 0.5786 |
| studio | 21.877 / 0.3572 | 24.100 / 0.6912 | 24.671 / 0.6646 | 22.083 / 0.3567 |

CUDA render time for those evaluation frames:

| Scene | 4 spp (s) | 256 spp (s) |
| --- | --- | --- |
| cornell | 0.0484887 | 0.166414 |
| spheres | 0.0446562 | 0.204864 |
| studio | 0.0856802 | 0.238129 |

Denoise time on the 4090 host (seconds):

| Scene | A-trous | Bilateral | U-Net |
| --- | --- | --- | --- |
| cornell | 27.711 | 2.223 | 1.435 |
| spheres | 29.041 | 2.261 | 0.003 |
| studio | 28.455 | 2.277 | 0.004 |

The first U-Net call includes CUDA/PyTorch warmup; later calls are a few milliseconds.

GPU training: 12 train pairs and 6 validation pairs at 128x128, 4 spp vs 128 spp, 40 epochs on CUDA, 26.387 s (`results/gpu/train.log`). ONNX export succeeded. TensorRT engine build was skipped because `trtexec` was not on `PATH` (`results/gpu/tensorrt.log`), so TensorRT denoise time is **not measured**.

The numbers above are from the first owner `make gpu-all` run. The larger CUDA dataset, CUDA classical denoisers, warmup/median timing, CPU/CUDA consistency statistics, and ONNX Runtime CUDA inference are implemented, but those new measurements are **not measured** until the owner reruns `make gpu-all`.

GPU figures:

- `results/gpu/cornell_256spp.png`
- `results/gpu/spheres_256spp.png`
- `results/gpu/studio_256spp.png`
- `results/gpu/eval/cornell_compare.png`
- `results/gpu/eval/psnr_bars.png`
- `results/gpu/eval/ssim_bars.png`

## Limitations

- The learned model in `results/cpu_eval/` was trained on a small CPU dataset. It improves PSNR over the noisy input, and the classical filters still score higher on these 4 spp frames.
- The owner GPU training run used 12 training pairs. On the 256x256 CUDA evaluation, that U-Net stayed close to the noisy input, while A-trous and bilateral improved PSNR and SSIM.
- A larger CUDA training set, held-out studio evaluation, CUDA classical denoisers, and warmup/median timings are ready for the owner to rerun. Those new results are not measured yet.
- The A-trous implementation is a single-frame Python filter, not a temporal SVGF history buffer.
- Dielectric materials use a smooth refraction path when roughness is near zero; rough transmission is not a full Walter BSDF.
- glTF loading covers triangle POSITION / NORMAL / index accessors. Animation, skins, and full PBR texture graphs are out of scope.
- A radiance clamp at luminance 50 is applied equally on CPU and CUDA to limit fireflies at low spp.
- TensorRT denoise time is not measured because `trtexec` was not available on the owner machine during `make gpu-all`.

## Tech Stack

- C++17, OpenMP
- CUDA (optional; default architecture `sm_89`)
- Python 3.12, PyTorch, NumPy, SciPy, Pillow, Matplotlib
- ONNX / ONNX Runtime; TensorRT optional
- CMake, Make, GitHub Actions
- stb_image_write for PNG output

## References

- Matt Pharr, Wenzel Jakob, and Greg Humphreys. *Physically Based Rendering: From Theory to Implementation*, 4th edition. MIT Press, 2023. https://pbr-book.org/
- Eric Veach. *Robust Monte Carlo Methods for Light Transport Simulation*. PhD thesis, Stanford University, 1997. https://graphics.stanford.edu/papers/veach_thesis/
- Christoph Schied, Anton Kaplanyan, Chris Wyman, Anjul Patney, Chakravarty R. Alla Chaitanya, John Burgess, Shiqiu Liu, Carsten Dachsbacher, Aaron Lefohn, and Marco Salvi. Spatiotemporal Variance-Guided Filtering: Real-Time Reconstruction for Path Traced Global Illumination. *High Performance Graphics*, 2017. https://research.nvidia.com/publication/2017-07_spatiotemporal-variance-guided-filtering-real-time-reconstruction-path-traced
- Steve Bako, Thijs Vogels, Brian McWilliams, Mark Meyer, Jan Novák, Alex Harvill, Pradeep Sen, Tony DeRose, and Fabrice Rousselle. Kernel-Predicting Convolutional Networks for Denoising Monte Carlo Renderings. *ACM Transactions on Graphics*, 36(4), 2017. https://doi.org/10.1145/3072959.3073708
- Chakravarty R. Alla Chaitanya, Anton Kaplanyan, Christoph Schied, Marco Salvi, Aaron Lefohn, Derek Nowrouzezahrai, and Timo Aila. Interactive Reconstruction of Monte Carlo Image Sequences using a Recurrent Denoising Autoencoder. *ACM Transactions on Graphics*, 36(4), 2017. https://doi.org/10.1145/3072959.3073601
- Intel Open Image Denoise. https://www.openimagedenoise.org/
- Morgan McGuire. Computer Graphics Archive. https://casual-effects.com/data
- Bruce Walter, Stephen R. Marschner, Hongsong Li, and Kenneth E. Torrance. Microfacet Models for Refraction through Rough Surfaces. *Eurographics Symposium on Rendering*, 2007.
- Brent Burley. Physically-Based Shading at Disney. *SIGGRAPH Course: Practical Physically Based Shading in Film and Game Production*, 2012.
- Eric Heitz. Sampling the GGX Distribution of Visible Normals. *Journal of Computer Graphics Techniques*, 7(4), 2018.
- Tomas Möller and Ben Trumbore. Fast, Minimum Storage Ray/Triangle Intersection. *Journal of Graphics Tools*, 2(1), 1997.
- Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, and Eero P. Simoncelli. Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing*, 13(4), 2004.
- Khronos Group. glTF 2.0 Specification. https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
- NVIDIA CUDA Toolkit documentation. https://docs.nvidia.com/cuda/
- ONNX. https://onnx.ai/
- NVIDIA TensorRT documentation. https://docs.nvidia.com/deeplearning/tensorrt/

## License

MIT. Copyright (c) 2026 Wenyu Dong.
