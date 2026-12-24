# WSL2 + RTX 4090 instructions

These steps are for the owner machine:

- Windows 11 + WSL2 Ubuntu 24.04
- NVIDIA RTX 4090 (24 GB, compute capability 8.9)
- CUDA Toolkit 13.2
- PyTorch 2.16 with CUDA 13.2 (`cu132`)
- Python 3.12

The first owner run is already recorded under `results/gpu/`. The updated pipeline below produces the larger dataset, consistency check, CUDA denoisers, and warmup/median timings. Those new items stay **not measured** until this document is run again.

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
# scripts/run_gpu.sh exits early if cmake or onnxscript is missing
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

1. Checks for `cmake`, `g++`, `nvcc`, `nvidia-smi`, and `onnxscript`
2. Detects the CUDA architecture (`nvidia-smi`, default `sm_89`)
3. Builds `pt_cpu`, `pt_cuda`, `pt_denoise`, and `pt_denoise_cuda`
4. Compares CPU and CUDA renders with the same scene, seed, and spp
5. Generates about 400 CUDA-rendered 256x256 pairs, with studio held out
6. Trains the U-Net with crops, flips, cosine decay, and early stopping
7. Exports ONNX and times PyTorch plus ONNX Runtime inference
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

TensorRT is not required. If `trtexec` is missing, `make gpu-all` records that TensorRT time is not measured.

On WSL2 Ubuntu 24.04, one common install path is the NVIDIA TensorRT Debian repository for the CUDA version already on the machine. After the packages are installed:

```bash
which trtexec
trtexec --onnx=checkpoints/denoiser_gpu.onnx --saveEngine=checkpoints/denoiser_gpu.engine --fp16
```

If the TensorRT package layout puts `trtexec` under `/usr/src/tensorrt/bin` or `/usr/local/tensorrt/bin`, add that directory to `PATH` and rerun the command. Do not treat TensorRT time as measured until that command writes a log.

ONNX Runtime CUDA inference needs a GPU build of ONNX Runtime:

```bash
pip install onnxruntime-gpu
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

`CUDAExecutionProvider` should appear in that list before the ONNX CUDA timing is meaningful.

## 6. What to commit

Commit measured files only:

- `results/gpu/*.log`
- `results/gpu/*.png`
- `results/gpu/eval/metrics.json`

Do not commit datasets, `.pt` weights, `.onnx` files, or TensorRT engines.
