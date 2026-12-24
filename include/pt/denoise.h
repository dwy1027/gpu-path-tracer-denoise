#pragma once

#include "pt/image_io.h"

#include <string>

namespace pt {

struct DenoiseParams {
    int bilateral_radius = 5;
    float sigma_s = 3.f;
    float sigma_c = 0.25f;
    float sigma_n = 0.15f;
    float sigma_z = 0.08f;
    float sigma_a = 0.15f;
    int atrous_iterations = 5;
    float atrous_sigma_c = 0.6f;
    float atrous_sigma_n = 0.2f;
    float atrous_sigma_z = 1.f;
    float atrous_sigma_a = 0.25f;
};

Image denoise_bilateral_cpu(const Image& color, const Image& albedo, const Image& normal, const Image& depth,
                            const DenoiseParams& params);
Image denoise_atrous_cpu(const Image& color, const Image& albedo, const Image& normal, const Image& depth,
                         const DenoiseParams& params);

#ifdef PT_HAS_CUDA
Image denoise_bilateral_cuda(const Image& color, const Image& albedo, const Image& normal, const Image& depth,
                             const DenoiseParams& params, double* seconds);
Image denoise_atrous_cuda(const Image& color, const Image& albedo, const Image& normal, const Image& depth,
                          const DenoiseParams& params, double* seconds);
#endif

bool load_aov_prefix(const std::string& prefix, Image& color, Image& albedo, Image& normal, Image& depth);

}  // namespace pt
