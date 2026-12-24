# GPU results: not measured

This directory is reserved for owner-run measurements on the RTX 4090.

Status:

- CUDA renderer speed: not measured
- CPU vs CUDA agreement: not measured
- TensorRT denoise time: not measured
- Large-scale GPU training: not measured

Run from the repository root on the WSL2 machine:

```bash
make gpu-all
```

The script writes logs and images into this directory. Commit those measured files after the run. Do not commit datasets, checkpoints, ONNX files, or TensorRT engines.
