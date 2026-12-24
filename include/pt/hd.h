#pragma once

// Host/device annotation so the same math compiles as C++ and CUDA.

#ifdef __CUDACC__
#define PT_HD __host__ __device__
#define PT_INLINE __forceinline__
#else
#define PT_HD
#define PT_INLINE inline
#endif

#ifdef __CUDA_ARCH__
#define PT_DEVICE_CODE 1
#else
#define PT_DEVICE_CODE 0
#endif
