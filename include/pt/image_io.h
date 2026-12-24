#pragma once

#include "pt/math.h"

#include <string>
#include <vector>

namespace pt {

struct Image {
    int width = 0;
    int height = 0;
    int channels = 3;
    std::vector<float> data;  // HWC
};

bool write_pfm(const std::string& path, const Image& img);
bool read_pfm(const std::string& path, Image& img);
bool write_png_tonemap(const std::string& path, const Image& img, float exposure);
bool write_png_ldr(const std::string& path, const Image& img, bool encode_normal);
Image tonemap_reinhard(const Image& img, float exposure);
float auto_exposure(const Image& img);

}  // namespace pt
