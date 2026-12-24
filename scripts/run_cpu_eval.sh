#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"

mkdir -p results/cpu_eval data/dataset checkpoints

echo "== unit tests =="
( cd build && ctest --output-on-failure )
"$PYTHON" tests/test_python.py | tee results/cpu_eval/python_tests.log

echo "== dataset =="
"$PYTHON" python/generate_dataset.py \
  --binary build/pt_cpu \
  --out data/dataset \
  --width 64 --height 64 \
  --low-spp 4 --high-spp 64 \
  --views-per-scene 4 \
  --noise-seeds 1 \
  | tee results/cpu_eval/dataset.log

echo "== train =="
"$PYTHON" python/train.py \
  --data data/dataset \
  --out checkpoints/denoiser.pt \
  --epochs 20 \
  --patience 6 \
  --crop 0 \
  --batch 4 \
  --device cpu \
  | tee results/cpu_eval/train.log

echo "== onnx export =="
"$PYTHON" python/export_onnx.py \
  --checkpoint checkpoints/denoiser.pt \
  --out checkpoints/denoiser.onnx \
  --height 64 --width 64 \
  | tee results/cpu_eval/onnx.log

echo "== evaluate =="
"$PYTHON" python/evaluate.py \
  --binary build/pt_cpu \
  --checkpoint checkpoints/denoiser.pt \
  --out results/cpu_eval \
  --width 96 --height 96 \
  --low-spp 4 --high-spp 128 \
  --device cpu \
  | tee results/cpu_eval/evaluate.log

echo "CPU evaluation complete. See results/cpu_eval/"
