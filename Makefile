# Single entry point for CPU builds, tests, evaluation, and owner GPU runs.

CXX ?= g++
BUILD ?= build
CUDA_BUILD ?= build-cuda
PYTHON ?= python3
JOBS ?= $(shell nproc 2>/dev/null || echo 4)
PT_CUDA_ARCH ?= $(shell bash scripts/detect_cuda_arch.sh)

.PHONY: all cpu cuda test python-test cpu-eval gpu-all clean

all: cpu

cpu:
	CXX=$(CXX) cmake -S . -B $(BUILD) -DPT_BUILD_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD) -j$(JOBS)

cuda:
	CXX=$(CXX) cmake -S . -B $(CUDA_BUILD) -DPT_BUILD_CUDA=ON -DPT_CUDA_ARCH=$(PT_CUDA_ARCH) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(CUDA_BUILD) -j$(JOBS)

test: cpu
	cd $(BUILD) && ctest --output-on-failure
	PYTHONPATH=python $(PYTHON) tests/test_python.py

python-test:
	PYTHONPATH=python $(PYTHON) tests/test_python.py

cpu-eval: cpu
	bash scripts/run_cpu_eval.sh

gpu-all:
	bash scripts/run_gpu.sh

clean:
	rm -rf $(BUILD) $(CUDA_BUILD)
