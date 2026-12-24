#include "pt/denoise.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pt {
namespace {

float luma(float r, float g, float b) { return 0.2126f * r + 0.7152f * g + 0.0722f * b; }

void normalize_normals(Image& n) {
    for (int i = 0; i < n.width * n.height; ++i) {
        float x = n.data[i * 3], y = n.data[i * 3 + 1], z = n.data[i * 3 + 2];
        float l = std::sqrt(x * x + y * y + z * z);
        if (l < 1e-6f) l = 1.f;
        n.data[i * 3] = x / l;
        n.data[i * 3 + 1] = y / l;
        n.data[i * 3 + 2] = z / l;
    }
}

}  // namespace

bool load_aov_prefix(const std::string& prefix, Image& color, Image& albedo, Image& normal, Image& depth) {
    return read_pfm(prefix + ".pfm", color) && read_pfm(prefix + "_albedo.pfm", albedo) &&
           read_pfm(prefix + "_normal.pfm", normal) && read_pfm(prefix + "_depth.pfm", depth);
}

Image denoise_bilateral_cpu(const Image& color, const Image& albedo, const Image& normal_in, const Image& depth,
                            const DenoiseParams& p) {
    Image normal = normal_in;
    normalize_normals(normal);
    Image out = color;
    const int w = color.width, h = color.height, r = p.bilateral_radius;
    const float inv_s = 1.f / (2.f * p.sigma_s * p.sigma_s);
    const float inv_c = 1.f / (2.f * p.sigma_c * p.sigma_c);
    const float inv_n = 1.f / (2.f * p.sigma_n * p.sigma_n);
    const float inv_z = 1.f / (2.f * p.sigma_z * p.sigma_z);
    const float inv_a = 1.f / (2.f * p.sigma_a * p.sigma_a);

#pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int i = (y * w + x) * 3;
            float acc[3] = {0, 0, 0};
            float wsum = 0.f;
            for (int yy = std::max(0, y - r); yy < std::min(h, y + r + 1); ++yy) {
                for (int xx = std::max(0, x - r); xx < std::min(w, x + r + 1); ++xx) {
                    int j = (yy * w + xx) * 3;
                    float ds2 = float((yy - y) * (yy - y) + (xx - x) * (xx - x));
                    float dc2 = 0.f, da2 = 0.f;
                    for (int c = 0; c < 3; ++c) {
                        float dc = color.data[j + c] - color.data[i + c];
                        float da = albedo.data[j + c] - albedo.data[i + c];
                        dc2 += dc * dc;
                        da2 += da * da;
                    }
                    float nd = normal.data[j] * normal.data[i] + normal.data[j + 1] * normal.data[i + 1] +
                               normal.data[j + 2] * normal.data[i + 2];
                    nd = std::max(0.f, std::min(1.f, nd));
                    float dn = 1.f - nd;
                    float dz = depth.data[j] - depth.data[i];
                    float wgt = std::exp(-ds2 * inv_s - dc2 * inv_c - da2 * inv_a - (dn * dn) * inv_n - dz * dz * inv_z);
                    acc[0] += color.data[j] * wgt;
                    acc[1] += color.data[j + 1] * wgt;
                    acc[2] += color.data[j + 2] * wgt;
                    wsum += wgt;
                }
            }
            float inv = 1.f / (wsum + 1e-8f);
            out.data[i] = acc[0] * inv;
            out.data[i + 1] = acc[1] * inv;
            out.data[i + 2] = acc[2] * inv;
        }
    }
    return out;
}

Image denoise_atrous_cpu(const Image& color, const Image& albedo, const Image& normal_in, const Image& depth,
                         const DenoiseParams& p) {
    Image normal = normal_in;
    normalize_normals(normal);
    const int w = color.width, h = color.height, n = w * h;
    const float k1[5] = {1.f / 16.f, 4.f / 16.f, 6.f / 16.f, 4.f / 16.f, 1.f / 16.f};

    std::vector<float> cur(n * 3), nxt(n * 3), lum(n), nlum(n), var(n);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            float a = std::max(albedo.data[i * 3 + c], 1e-2f);
            cur[i * 3 + c] = color.data[i * 3 + c] / a;
        }
        lum[i] = luma(std::max(cur[i * 3], 0.f), std::max(cur[i * 3 + 1], 0.f), std::max(cur[i * 3 + 2], 0.f));
        var[i] = std::max(lum[i] * lum[i], 1e-6f);
    }

    for (int it = 0; it < p.atrous_iterations; ++it) {
        int step = 1 << it;
#pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                int i = y * w + x;
                float acc[3] = {0, 0, 0};
                float acc_l = 0.f, wsum = 0.f;
                for (int iy = -2; iy <= 2; ++iy) {
                    for (int ix = -2; ix <= 2; ++ix) {
                        int yy = y + iy * step;
                        int xx = x + ix * step;
                        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                        int j = yy * w + xx;
                        float kw = k1[iy + 2] * k1[ix + 2];
                        float dl = std::fabs(lum[i] - lum[j]);
                        float wc = std::exp(-dl / (p.atrous_sigma_c * std::sqrt(var[i]) + 1e-4f));
                        float dn = normal.data[i * 3] * normal.data[j * 3] +
                                   normal.data[i * 3 + 1] * normal.data[j * 3 + 1] +
                                   normal.data[i * 3 + 2] * normal.data[j * 3 + 2];
                        dn = std::max(0.f, dn);
                        float wn = std::pow(dn, 1.f / std::max(p.atrous_sigma_n, 1e-3f));
                        float dz = std::fabs(depth.data[i * 3] - depth.data[j * 3]);
                        float wz = std::exp(-dz / (p.atrous_sigma_z * (std::fabs(depth.data[i * 3]) + 1e-2f)));
                        float da = 0.f;
                        for (int c = 0; c < 3; ++c) {
                            float d = albedo.data[i * 3 + c] - albedo.data[j * 3 + c];
                            da += d * d;
                        }
                        da = std::sqrt(da);
                        float wa = std::exp(-da / p.atrous_sigma_a);
                        float wgt = kw * wc * wn * wz * wa;
                        acc[0] += cur[j * 3] * wgt;
                        acc[1] += cur[j * 3 + 1] * wgt;
                        acc[2] += cur[j * 3 + 2] * wgt;
                        acc_l += lum[j] * wgt;
                        wsum += wgt;
                    }
                }
                float inv = 1.f / std::max(wsum, 1e-8f);
                nxt[i * 3] = acc[0] * inv;
                nxt[i * 3 + 1] = acc[1] * inv;
                nxt[i * 3 + 2] = acc[2] * inv;
                nlum[i] = acc_l * inv;
            }
        }
        cur.swap(nxt);
        lum.swap(nlum);
        for (int i = 0; i < n; ++i) var[i] *= 0.5f;
    }

    Image out = color;
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            float a = std::max(albedo.data[i * 3 + c], 1e-2f);
            out.data[i * 3 + c] = std::max(cur[i * 3 + c] * a, 0.f);
        }
    }
    return out;
}

}  // namespace pt
