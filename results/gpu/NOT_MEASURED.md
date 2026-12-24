# GPU results

This directory holds the first owner run of `make gpu-all` on the RTX 4090.

Measured in that run:

- CUDA render times at 512x512
- CPU and CUDA Cornell 128x128 timings and preview images
- CUDA evaluation PSNR/SSIM at 256x256
- CUDA U-Net training log from the small 12-pair set
- ONNX export log

Not measured until the owner reruns the updated `make gpu-all`:

- Larger CUDA dataset training and held-out studio scores
- CPU vs CUDA consistency statistics (`consistency/consistency.json`)
- CUDA A-trous and bilateral timings
- Warmup + median render and U-Net timings (`timing.json`)
- ONNX Runtime CUDA execution-provider inference time
- TensorRT denoise time (`trtexec` was not on `PATH`; see `tensorrt.log`)
