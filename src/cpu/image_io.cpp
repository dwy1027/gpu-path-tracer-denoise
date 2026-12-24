#include "pt/image_io.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

namespace pt {

bool write_pfm(const std::string& path, const Image& img) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "PF\n" << img.width << " " << img.height << "\n-1.0\n";
    // PFM stores rows bottom-to-top.
    for (int y = img.height - 1; y >= 0; --y) {
        for (int x = 0; x < img.width; ++x) {
            const float* p = &img.data[(y * img.width + x) * 3];
            out.write(reinterpret_cast<const char*>(p), sizeof(float) * 3);
        }
    }
    return true;
}

bool read_pfm(const std::string& path, Image& img) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string magic;
    in >> magic;
    if (magic != "PF" && magic != "Pf") return false;
    int w = 0, h = 0;
    float scale = 0.f;
    in >> w >> h >> scale;
    in.get();  // newline
    img.width = w;
    img.height = h;
    img.channels = (magic == "PF") ? 3 : 1;
    img.data.assign((size_t)w * h * img.channels, 0.f);
    for (int y = h - 1; y >= 0; --y) {
        in.read(reinterpret_cast<char*>(&img.data[(size_t)y * w * img.channels]),
                sizeof(float) * w * img.channels);
    }
    return (bool)in;
}

static float reinhard(float x) { return x / (1.f + x); }

static float linear_to_srgb(float x) {
    x = saturate(x);
    return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
}

float auto_exposure(const Image& img) {
    std::vector<float> lums;
    lums.reserve((size_t)img.width * img.height);
    for (int i = 0; i < img.width * img.height; ++i) {
        Vec3 c(img.data[i * 3], img.data[i * 3 + 1], img.data[i * 3 + 2]);
        lums.push_back(luminance(c));
    }
    if (lums.empty()) return 1.f;
    size_t k = (size_t)(0.90 * (lums.size() - 1));
    std::nth_element(lums.begin(), lums.begin() + k, lums.end());
    float p = std::max(lums[k], 1e-4f);
    // Choose exposure so the 90th percentile maps to ~0.6 after Reinhard.
    return 1.5f / p;
}

Image tonemap_reinhard(const Image& img, float exposure) {
    Image out = img;
    for (size_t i = 0; i < out.data.size(); ++i) out.data[i] = reinhard(out.data[i] * exposure);
    return out;
}

bool write_png_tonemap(const std::string& path, const Image& img, float exposure) {
    std::vector<unsigned char> px((size_t)img.width * img.height * 3);
    for (int i = 0; i < img.width * img.height; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = linear_to_srgb(reinhard(img.data[i * 3 + c] * exposure));
            px[i * 3 + c] = (unsigned char)(clampf(v, 0.f, 1.f) * 255.f + 0.5f);
        }
    }
    return stbi_write_png(path.c_str(), img.width, img.height, 3, px.data(), img.width * 3) != 0;
}

bool write_png_ldr(const std::string& path, const Image& img, bool encode_normal) {
    std::vector<unsigned char> px((size_t)img.width * img.height * 3);
    for (int i = 0; i < img.width * img.height; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = img.data[i * 3 + c];
            if (encode_normal) v = 0.5f * (v + 1.f);
            v = linear_to_srgb(saturate(v));
            px[i * 3 + c] = (unsigned char)(clampf(v, 0.f, 1.f) * 255.f + 0.5f);
        }
    }
    return stbi_write_png(path.c_str(), img.width, img.height, 3, px.data(), img.width * 3) != 0;
}

}  // namespace pt
