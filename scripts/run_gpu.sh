#!/usr/bin/env bash
# Owner-run GPU pipeline for WSL2 + RTX 4090. Writes measurements under results/gpu/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
ARCH="$(bash scripts/detect_cuda_arch.sh)"
mkdir -p results/gpu

{
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cuda_arch=sm_${ARCH}"
  nvidia-smi || true
  nvcc --version || true
} | tee results/gpu/env.log

echo "== build CUDA (sm_${ARCH}) =="
make cuda PT_CUDA_ARCH="${ARCH}"

echo "== CUDA availability =="
if ! ./build-cuda/pt_cuda --help >/dev/null 2>&1; then
  echo "pt_cuda failed to start" | tee results/gpu/error.log
  exit 1
fi

echo "== CPU vs CUDA Cornell 128x128 32 spp =="
./build/pt_cpu --scene cornell --width 128 --height 128 --spp 32 --out results/gpu/cornell_cpu \
  | tee results/gpu/cornell_cpu.log
./build-cuda/pt_cuda --scene cornell --width 128 --height 128 --spp 32 --out results/gpu/cornell_cuda \
  | tee results/gpu/cornell_cuda.log

echo "== CUDA timing sweep =="
for scene in cornell spheres studio; do
  for spp in 16 64 256; do
    ./build-cuda/pt_cuda --scene "$scene" --width 512 --height 512 --spp "$spp" \
      --out "results/gpu/${scene}_${spp}spp" \
      | tee "results/gpu/${scene}_${spp}spp.log"
  done
done

echo "== optional larger training set on GPU host CPU renderer =="
"$PYTHON" python/generate_dataset.py \
  --binary build/pt_cpu \
  --out data/dataset_gpu \
  --width 128 --height 128 \
  --low-spp 4 --high-spp 128 \
  --views-per-scene 8 \
  --noise-seeds 2 \
  | tee results/gpu/dataset.log

DEVICE=cpu
if "$PYTHON" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
  DEVICE=cuda
fi

"$PYTHON" python/train.py \
  --data data/dataset_gpu \
  --out checkpoints/denoiser_gpu.pt \
  --epochs 40 \
  --batch 8 \
  --device "$DEVICE" \
  | tee results/gpu/train.log

"$PYTHON" python/export_onnx.py \
  --checkpoint checkpoints/denoiser_gpu.pt \
  --out checkpoints/denoiser_gpu.onnx \
  --height 128 --width 128 \
  | tee results/gpu/onnx.log

if command -v trtexec >/dev/null 2>&1; then
  trtexec --onnx=checkpoints/denoiser_gpu.onnx --saveEngine=checkpoints/denoiser_gpu.engine \
    --fp16 | tee results/gpu/tensorrt.log
else
  echo "trtexec not found; TensorRT engine build skipped" | tee results/gpu/tensorrt.log
fi

"$PYTHON" python/evaluate.py \
  --binary build-cuda/pt_cuda \
  --checkpoint checkpoints/denoiser_gpu.pt \
  --out results/gpu/eval \
  --width 256 --height 256 \
  --low-spp 4 --high-spp 256 \
  --device "$DEVICE" \
  | tee results/gpu/evaluate.log

echo "GPU run complete. Commit results/gpu/ after reviewing the logs."
