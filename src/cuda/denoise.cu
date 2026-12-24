#include "pt/denoise.h"

#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace pt {
namespace {

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__)); \
        }                                                                                \
    } while (0)

__device__ float d_luma(float r, float g, float b) { return 0.2126f * r + 0.7152f * g + 0.0722f * b; }

__global__ void normalize_kernel(float* n, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = n[i * 3], y = n[i * 3 + 1], z = n[i * 3 + 2];
    float l = sqrtf(x * x + y * y + z * z);
    if (l < 1e-6f) l = 1.f;
    n[i * 3] = x / l;
    n[i * 3 + 1] = y / l;
    n[i * 3 + 2] = z / l;
}

__global__ void bilateral_kernel(const float* color, const float* albedo, const float* normal, const float* depth,
                                 float* out, int w, int h, int radius, float inv_s, float inv_c, float inv_n,
                                 float inv_z, float inv_a) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = (y * w + x) * 3;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, wsum = 0.f;
    int y0 = y - radius < 0 ? 0 : y - radius;
    int y1 = y + radius + 1 > h ? h : y + radius + 1;
    int x0 = x - radius < 0 ? 0 : x - radius;
    int x1 = x + radius + 1 > w ? w : x + radius + 1;
    for (int yy = y0; yy < y1; ++yy) {
        for (int xx = x0; xx < x1; ++xx) {
            int j = (yy * w + xx) * 3;
            float ds2 = float((yy - y) * (yy - y) + (xx - x) * (xx - x));
            float dc2 = 0.f, da2 = 0.f;
            for (int c = 0; c < 3; ++c) {
                float dc = color[j + c] - color[i + c];
                float da = albedo[j + c] - albedo[i + c];
                dc2 += dc * dc;
                da2 += da * da;
            }
            float nd = normal[j] * normal[i] + normal[j + 1] * normal[i + 1] + normal[j + 2] * normal[i + 2];
            nd = fminf(1.f, fmaxf(0.f, nd));
            float dn = 1.f - nd;
            float dz = depth[j] - depth[i];
            float wgt = expf(-ds2 * inv_s - dc2 * inv_c - da2 * inv_a - (dn * dn) * inv_n - dz * dz * inv_z);
            acc0 += color[j] * wgt;
            acc1 += color[j + 1] * wgt;
            acc2 += color[j + 2] * wgt;
            wsum += wgt;
        }
    }
    float inv = 1.f / (wsum + 1e-8f);
    out[i] = acc0 * inv;
    out[i + 1] = acc1 * inv;
    out[i + 2] = acc2 * inv;
}

__global__ void demodulate_kernel(const float* color, const float* albedo, float* cur, float* lum, float* var, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int c = 0; c < 3; ++c) {
        float a = fmaxf(albedo[i * 3 + c], 1e-2f);
        cur[i * 3 + c] = color[i * 3 + c] / a;
    }
    float L = d_luma(fmaxf(cur[i * 3], 0.f), fmaxf(cur[i * 3 + 1], 0.f), fmaxf(cur[i * 3 + 2], 0.f));
    lum[i] = L;
    var[i] = fmaxf(L * L, 1e-6f);
}

__global__ void atrous_kernel(const float* cur, const float* lum, const float* var, const float* albedo,
                              const float* normal, const float* depth, float* nxt, float* nlum, int w, int h, int step,
                              float sigma_c, float sigma_n, float sigma_z, float sigma_a) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float k1[5] = {1.f / 16.f, 4.f / 16.f, 6.f / 16.f, 4.f / 16.f, 1.f / 16.f};
    int i = y * w + x;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc_l = 0.f, wsum = 0.f;
    for (int iy = -2; iy <= 2; ++iy) {
        for (int ix = -2; ix <= 2; ++ix) {
            int yy = y + iy * step;
            int xx = x + ix * step;
            if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
            int j = yy * w + xx;
            float kw = k1[iy + 2] * k1[ix + 2];
            float dl = fabsf(lum[i] - lum[j]);
            float wc = expf(-dl / (sigma_c * sqrtf(var[i]) + 1e-4f));
            float dn = normal[i * 3] * normal[j * 3] + normal[i * 3 + 1] * normal[j * 3 + 1] +
                       normal[i * 3 + 2] * normal[j * 3 + 2];
            dn = fmaxf(0.f, dn);
            float wn = powf(dn, 1.f / fmaxf(sigma_n, 1e-3f));
            float dz = fabsf(depth[i * 3] - depth[j * 3]);
            float wz = expf(-dz / (sigma_z * (fabsf(depth[i * 3]) + 1e-2f)));
            float da = 0.f;
            for (int c = 0; c < 3; ++c) {
                float d = albedo[i * 3 + c] - albedo[j * 3 + c];
                da += d * d;
            }
            da = sqrtf(da);
            float wa = expf(-da / sigma_a);
            float wgt = kw * wc * wn * wz * wa;
            acc0 += cur[j * 3] * wgt;
            acc1 += cur[j * 3 + 1] * wgt;
            acc2 += cur[j * 3 + 2] * wgt;
            acc_l += lum[j] * wgt;
            wsum += wgt;
        }
    }
    float inv = 1.f / fmaxf(wsum, 1e-8f);
    nxt[i * 3] = acc0 * inv;
    nxt[i * 3 + 1] = acc1 * inv;
    nxt[i * 3 + 2] = acc2 * inv;
    nlum[i] = acc_l * inv;
}

__global__ void modulate_kernel(const float* cur, const float* albedo, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int c = 0; c < 3; ++c) {
        float a = fmaxf(albedo[i * 3 + c], 1e-2f);
        out[i * 3 + c] = fmaxf(cur[i * 3 + c] * a, 0.f);
    }
}

__global__ void scale_var_kernel(float* var, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) var[i] *= 0.5f;
}

float* upload_image(const Image& img) {
    float* dev = nullptr;
    size_t bytes = sizeof(float) * img.data.size();
    CUDA_CHECK(cudaMalloc(&dev, bytes));
    CUDA_CHECK(cudaMemcpy(dev, img.data.data(), bytes, cudaMemcpyHostToDevice));
    return dev;
}

}  // namespace

Image denoise_bilateral_cuda(const Image& color, const Image& albedo, const Image& normal, const Image& depth,
                             const DenoiseParams& p, double* seconds) {
    const int w = color.width, h = color.height, n3 = w * h * 3;
    float *d_c = upload_image(color), *d_a = upload_image(albedo), *d_n = upload_image(normal), *d_z = upload_image(depth);
    float* d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_o, sizeof(float) * n3));
    int threads = 256;
    normalize_kernel<<<(w * h + threads - 1) / threads, threads>>>(d_n, w * h);
    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    bilateral_kernel<<<grid, block>>>(d_c, d_a, d_n, d_z, d_o, w, h, p.bilateral_radius,
                                      1.f / (2.f * p.sigma_s * p.sigma_s), 1.f / (2.f * p.sigma_c * p.sigma_c),
                                      1.f / (2.f * p.sigma_n * p.sigma_n), 1.f / (2.f * p.sigma_z * p.sigma_z),
                                      1.f / (2.f * p.sigma_a * p.sigma_a));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (seconds) *seconds = std::chrono::duration<double>(t1 - t0).count();
    Image out = color;
    CUDA_CHECK(cudaMemcpy(out.data.data(), d_o, sizeof(float) * n3, cudaMemcpyDeviceToHost));
    cudaFree(d_c);
    cudaFree(d_a);
    cudaFree(d_n);
    cudaFree(d_z);
    cudaFree(d_o);
    return out;
}

Image denoise_atrous_cuda(const Image& color, const Image& albedo, const Image& normal, const Image& depth,
                          const DenoiseParams& p, double* seconds) {
    const int w = color.width, h = color.height, n = w * h, n3 = n * 3;
    float *d_c = upload_image(color), *d_a = upload_image(albedo), *d_n = upload_image(normal), *d_z = upload_image(depth);
    float *d_cur = nullptr, *d_nxt = nullptr, *d_lum = nullptr, *d_nlum = nullptr, *d_var = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cur, sizeof(float) * n3));
    CUDA_CHECK(cudaMalloc(&d_nxt, sizeof(float) * n3));
    CUDA_CHECK(cudaMalloc(&d_lum, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_nlum, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_var, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_o, sizeof(float) * n3));
    int threads = 256;
    normalize_kernel<<<(n + threads - 1) / threads, threads>>>(d_n, n);
    demodulate_kernel<<<(n + threads - 1) / threads, threads>>>(d_c, d_a, d_cur, d_lum, d_var, n);
    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < p.atrous_iterations; ++it) {
        atrous_kernel<<<grid, block>>>(d_cur, d_lum, d_var, d_a, d_n, d_z, d_nxt, d_nlum, w, h, 1 << it, p.atrous_sigma_c,
                                       p.atrous_sigma_n, p.atrous_sigma_z, p.atrous_sigma_a);
        float* tmp = d_cur;
        d_cur = d_nxt;
        d_nxt = tmp;
        tmp = d_lum;
        d_lum = d_nlum;
        d_nlum = tmp;
        scale_var_kernel<<<(n + threads - 1) / threads, threads>>>(d_var, n);
    }
    modulate_kernel<<<(n + threads - 1) / threads, threads>>>(d_cur, d_a, d_o, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (seconds) *seconds = std::chrono::duration<double>(t1 - t0).count();
    Image out = color;
    CUDA_CHECK(cudaMemcpy(out.data.data(), d_o, sizeof(float) * n3, cudaMemcpyDeviceToHost));
    cudaFree(d_c);
    cudaFree(d_a);
    cudaFree(d_n);
    cudaFree(d_z);
    cudaFree(d_cur);
    cudaFree(d_nxt);
    cudaFree(d_lum);
    cudaFree(d_nlum);
    cudaFree(d_var);
    cudaFree(d_o);
    return out;
}

}  // namespace pt
