#!/usr/bin/env bash
# Print the CUDA SM architecture number (e.g. 89). Override with PT_CUDA_ARCH.
set -euo pipefail

if [[ -n "${PT_CUDA_ARCH:-}" ]]; then
  echo "${PT_CUDA_ARCH}"
  exit 0
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]')"
  if [[ "${cap}" =~ ^[0-9]+\.[0-9]+$ ]]; then
    major="${cap%%.*}"
    minor="${cap##*.}"
    echo "${major}${minor}"
    exit 0
  fi
fi

# Default for the owner's RTX 4090 (Ada, compute capability 8.9).
echo "89"
