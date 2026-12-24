# WSL2 + RTX 4090 instructions

These steps are for the owner machine:

- Windows 11 + WSL2 Ubuntu 24.04
- NVIDIA RTX 4090 (24 GB, compute capability 8.9)
- CUDA Toolkit 13.2
- PyTorch 2.16 with CUDA 13.2 (`cu132`)
- Python 3.12

GPU timings and large-scale training are **not measured** in the CPU-only CI environment. Run this document, then commit the logs and images under `results/gpu/`.

## 1. CUDA and compiler

In WSL2:

```bash
nvidia-smi
nvcc --version
python3 --version
```

`nvidia-smi` should report the 4090. The build reads the compute capability from `nvidia-smi` and falls back to `sm_89`:

```bash
bash scripts/detect_cuda_arch.sh
# optional override
export PT_CUDA_ARCH=89
```

Install build packages if needed:

```bash
sudo apt-get update
sudo apt-get install -y g++ cmake libomp-dev python3 python3-pip python3-venv
```

## 2. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Use the CUDA 13.2 wheel index that matches the installed PyTorch 2.16 build. If the local index name differs, install the wheel that `nvidia-smi` and `nvcc` already support.

## 3. One-command GPU run

From the repository root:

```bash
make gpu-all
```

This script:

1. Detects the CUDA architecture (`nvidia-smi`, default `sm_89`)
2. Builds `pt_cpu` and `pt_cuda`
3. Renders Cornell on CPU and CUDA and stores both images
4. Times 512x512 CUDA renders at 16 / 64 / 256 spp
5. Generates a 128x128 training set
6. Trains the U-Net on CUDA if PyTorch sees a GPU
7. Exports ONNX
8. Builds a TensorRT engine if `trtexec` is on `PATH`
9. Writes evaluation metrics under `results/gpu/`

Equivalent target: `scripts/run_gpu.sh`.

## 4. Manual checks

```bash
make cpu
make cuda
./build-cuda/pt_cuda --scene cornell --width 512 --height 512 --spp 64 --out results/gpu/cornell_512
./build-cuda/pt_cuda --scene spheres --width 512 --height 512 --spp 64 --out results/gpu/spheres_512
```

Compare CPU and CUDA images at the same resolution and spp. The two backends share the same headers for RNG, BSDF, BVH traversal, and the path integrator, so the images should match closely. Small float differences are expected.

## 5. TensorRT (optional)

After ONNX export:

```bash
trtexec --onnx=checkpoints/denoiser.onnx --saveEngine=checkpoints/denoiser.engine --fp16
```

TensorRT is not required for the CPU evaluation path.

## 6. What to commit

Commit measured files only:

- `results/gpu/*.log`
- `results/gpu/*.png`
- `results/gpu/eval/metrics.json`

Do not commit datasets, `.pt` weights, `.onnx` files, or TensorRT engines.
