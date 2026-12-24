# GPU results

This directory holds the owner run of `make gpu-all` on the RTX 4090.

Measured:

- CUDA render times at 512x512
- CPU and CUDA Cornell 128x128 timings and preview images
- CUDA evaluation PSNR/SSIM at 256x256
- CUDA U-Net training log
- ONNX export log

Not measured:

- TensorRT denoise time (`trtexec` was not on `PATH`; see `tensorrt.log`)
