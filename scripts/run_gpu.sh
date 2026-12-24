#!/usr/bin/env bash
# Owner-run GPU pipeline for WSL2 + RTX 4090. Writes measurements under results/gpu/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"

need() {
  local name="$1"
  local hint="$2"
  if ! command -v "$name" >/dev/null 2>&1; then
    echo "missing required tool: $name" >&2
    echo "$hint" >&2
    exit 1
  fi
}

need cmake "Install CMake: sudo apt-get install -y cmake"
need g++ "Install a C++ compiler: sudo apt-get install -y g++"
need nvcc "Install the CUDA toolkit and make sure nvcc is on PATH"
need nvidia-smi "Install the NVIDIA driver for WSL2 and confirm nvidia-smi works"
need "$PYTHON" "Install Python 3.12"

if ! "$PYTHON" -c "import onnxscript" >/dev/null 2>&1; then
  echo "missing Python package: onnxscript" >&2
  echo "Install project Python deps: $PYTHON -m pip install -r requirements.txt" >&2
  exit 1
fi
if ! "$PYTHON" -c "import torch, onnx, onnxruntime" >/dev/null 2>&1; then
  echo "missing Python packages: torch, onnx, and/or onnxruntime" >&2
  echo "Install project Python deps: $PYTHON -m pip install -r requirements.txt" >&2
  exit 1
fi

ARCH="$(bash scripts/detect_cuda_arch.sh)"
mkdir -p results/gpu results/gpu/eval results/gpu/consistency

{
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cuda_arch=sm_${ARCH}"
  nvidia-smi || true
  nvcc --version || true
} | tee results/gpu/env.log

echo "== build CPU and CUDA (sm_${ARCH}) =="
make cpu
make cuda PT_CUDA_ARCH="${ARCH}"

echo "== CUDA availability =="
if ! ./build-cuda/pt_cuda --scene cornell --width 8 --height 8 --spp 1 --out results/gpu/probe >/dev/null; then
  echo "pt_cuda failed to start" | tee results/gpu/error.log
  exit 1
fi

echo "== CPU vs CUDA consistency =="
"$PYTHON" python/compare_cpu_cuda.py \
  --cpu build/pt_cpu --cuda build-cuda/pt_cuda \
  --out results/gpu/consistency \
  --scene cornell --width 64 --height 64 --spp 16 --seed 0 \
  --ref-spp 256 --low-spp 32 \
  | tee results/gpu/consistency.log

echo "== large CUDA training set =="
"$PYTHON" python/generate_dataset.py \
  --binary build-cuda/pt_cuda \
  --out data/dataset_gpu \
  --width 256 --height 256 \
  --low-spp 4 --high-spp 128 \
  --noise-seeds 2 \
  --gpu-scale \
  --heldout-views 16 \
  | tee results/gpu/dataset.log

DEVICE=cpu
if "$PYTHON" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
  DEVICE=cuda
fi

"$PYTHON" python/train.py \
  --data data/dataset_gpu \
  --out checkpoints/denoiser_gpu.pt \
  --epochs 80 \
  --batch 8 \
  --crop 128 \
  --patience 10 \
  --device "$DEVICE" \
  | tee results/gpu/train.log

"$PYTHON" python/export_onnx.py \
  --checkpoint checkpoints/denoiser_gpu.pt \
  --out checkpoints/denoiser_gpu.onnx \
  --height 256 --width 256 \
  | tee results/gpu/onnx.log

if command -v trtexec >/dev/null 2>&1; then
  trtexec --onnx=checkpoints/denoiser_gpu.onnx --saveEngine=checkpoints/denoiser_gpu.engine \
    --fp16 | tee results/gpu/tensorrt.log
else
  {
    echo "trtexec not found; TensorRT engine build skipped"
    echo "Install TensorRT in WSL2, then rerun:"
    echo "  trtexec --onnx=checkpoints/denoiser_gpu.onnx --saveEngine=checkpoints/denoiser_gpu.engine --fp16"
    echo "See docs/WSL2.md"
  } | tee results/gpu/tensorrt.log
fi

echo "== denoise one eval frame and match CPU vs CUDA filters =="
./build-cuda/pt_cuda --scene cornell --width 256 --height 256 --spp 4 --out results/gpu/eval/cornell_noisy \
  | tee results/gpu/eval/cornell_noisy_render.log
"$PYTHON" python/compare_denoise.py \
  --input results/gpu/eval/cornell_noisy \
  --cpu build/pt_denoise --cuda build-cuda/pt_denoise_cuda \
  --out results/gpu/denoise_match.json \
  | tee results/gpu/denoise_match.log

echo "== evaluate held-out studio plus the other scenes =="
"$PYTHON" python/evaluate.py \
  --binary build-cuda/pt_cuda \
  --checkpoint checkpoints/denoiser_gpu.pt \
  --out results/gpu/eval \
  --width 256 --height 256 \
  --low-spp 4 --high-spp 256 \
  --device "$DEVICE" \
  | tee results/gpu/evaluate.log

echo "== timing after training, with warmup and median =="
"$PYTHON" python/bench_timing.py \
  --cpu build/pt_cpu --cuda build-cuda/pt_cuda \
  --denoise-cpu build/pt_denoise --denoise-cuda build-cuda/pt_denoise_cuda \
  --checkpoint checkpoints/denoiser_gpu.pt \
  --onnx checkpoints/denoiser_gpu.onnx \
  --out results/gpu/timing.json \
  --warmup 2 --runs 7 --width 128 --height 128 --spp 32 \
  | tee results/gpu/timing.log

echo "GPU run complete. Commit results/gpu/ after reviewing the logs."
echo "New timings and the larger-dataset U-Net scores stay not measured until this script finishes."
