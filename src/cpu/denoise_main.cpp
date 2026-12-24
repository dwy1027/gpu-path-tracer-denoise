#include "pt/denoise.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#ifdef PT_HAS_CUDA
#include <cuda_runtime.h>
#endif

int main(int argc, char** argv) {
    std::string input, out, method = "atrous", device = "cpu";
    int warmup = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--input") input = next();
        else if (a == "--out") out = next();
        else if (a == "--method") method = next();
        else if (a == "--device") device = next();
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--help") {
            std::cerr << "pt_denoise --input prefix --out prefix --method atrous|bilateral --device cpu|cuda\n";
            return 0;
        }
    }
    if (input.empty() || out.empty()) {
        std::cerr << "missing --input or --out\n";
        return 1;
    }

    pt::Image color, albedo, normal, depth;
    if (!pt::load_aov_prefix(input, color, albedo, normal, depth)) {
        std::cerr << "failed to read AOVs for " << input << "\n";
        return 1;
    }
    pt::DenoiseParams params;
    pt::Image result;
    double seconds = 0.0;

    if (device == "cuda") {
#ifdef PT_HAS_CUDA
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            std::cerr << "no CUDA device available\n";
            return 2;
        }
        for (int i = 0; i < warmup; ++i) {
            if (method == "bilateral") pt::denoise_bilateral_cuda(color, albedo, normal, depth, params, nullptr);
            else pt::denoise_atrous_cuda(color, albedo, normal, depth, params, nullptr);
        }
        if (method == "bilateral") result = pt::denoise_bilateral_cuda(color, albedo, normal, depth, params, &seconds);
        else result = pt::denoise_atrous_cuda(color, albedo, normal, depth, params, &seconds);
#else
        std::cerr << "this binary was built without CUDA\n";
        return 2;
#endif
    } else {
        auto t0 = std::chrono::steady_clock::now();
        if (method == "bilateral") result = pt::denoise_bilateral_cpu(color, albedo, normal, depth, params);
        else result = pt::denoise_atrous_cpu(color, albedo, normal, depth, params);
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    std::filesystem::path out_path(out);
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
    if (!pt::write_pfm(out + ".pfm", result)) {
        std::cerr << "failed to write " << out << ".pfm\n";
        return 1;
    }
    float exp = pt::auto_exposure(result);
    pt::write_png_tonemap(out + ".png", result, exp);
    std::cout << "denoise_seconds=" << seconds << "\n";
    return 0;
}
