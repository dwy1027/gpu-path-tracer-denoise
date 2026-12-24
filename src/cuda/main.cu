#include "pt/host_scene.h"
#include "pt/renderer.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

void usage() {
    std::cerr << "pt_cuda --scene cornell|spheres|studio|random --width W --height H --spp N --out prefix\n"
              << "        [--max-depth D] [--exposure E] [--no-nee] [--no-mis] [--seed-offset K]\n"
              << "        [--eye X Y Z] [--variant-seed S]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string scene_name = "cornell";
    std::string obj_path, gltf_path, out = "output/cuda";
    int width = 128, height = 128, spp = 16, max_depth = 8, sample_offset = 0;
    float exposure = 0.f;
    bool nee = true, mis = true;
    bool cam_override = false;
    float eye_x = 0.f, eye_y = 0.f, eye_z = 0.f;
    int variant_seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--scene") scene_name = next();
        else if (a == "--obj") obj_path = next();
        else if (a == "--gltf") gltf_path = next();
        else if (a == "--width") width = std::stoi(next());
        else if (a == "--height") height = std::stoi(next());
        else if (a == "--spp") spp = std::stoi(next());
        else if (a == "--max-depth") max_depth = std::stoi(next());
        else if (a == "--out") out = next();
        else if (a == "--exposure") exposure = std::stof(next());
        else if (a == "--seed-offset") sample_offset = std::stoi(next());
        else if (a == "--no-nee") nee = false;
        else if (a == "--no-mis") mis = false;
        else if (a == "--eye") {
            eye_x = std::stof(next());
            eye_y = std::stof(next());
            eye_z = std::stof(next());
            cam_override = true;
        }
        else if (a == "--variant-seed") variant_seed = std::stoi(next());
        else if (a == "--help") {
            usage();
            return 0;
        }
    }

    int device_count = 0;
    cudaError_t e = cudaGetDeviceCount(&device_count);
    if (e != cudaSuccess || device_count <= 0) {
        std::cerr << "no CUDA device available\n";
        return 2;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "cuda_device=" << prop.name << " sm=" << prop.major << prop.minor << "\n";

    try {
        pt::HostScene scene = pt::make_builtin_scene(scene_name, width, height, variant_seed);
        if (cam_override) pt::set_scene_camera(scene, pt::Vec3(eye_x, eye_y, eye_z), width, height);
        if (!obj_path.empty() || !gltf_path.empty()) {
            pt::MeshData mesh;
            std::string err;
            bool ok = !obj_path.empty() ? pt::load_obj(obj_path, mesh, err) : pt::load_gltf(gltf_path, mesh, err);
            if (!ok) {
                std::cerr << err << "\n";
                return 1;
            }
            int mat = (int)scene.materials.size();
            scene.materials.push_back(pt::make_lambert(pt::Vec3(0.7f, 0.7f, 0.72f)));
            pt::add_mesh(scene, mesh, mat, pt::Vec3(0.f), 1.f);
            pt::finalize_scene(scene);
        }

        pt::RenderParams params;
        params.spp = spp;
        params.max_depth = max_depth;
        params.rr_start = 3;
        params.sample_offset = sample_offset;
        params.frame = 0;
        params.nee = nee;
        params.mis = mis;

        std::cout << "scene=" << scene.name << " tris=" << scene.triangles.size() << " res=" << width << "x"
                  << height << " spp=" << spp << "\n";
        pt::RenderOutput result = pt::render_cuda(scene, params);
        std::filesystem::path out_path(out);
        if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
        if (!pt::write_render_outputs(out, result, exposure)) {
            std::cerr << "failed to write outputs\n";
            return 1;
        }
        std::cout << "render_seconds=" << result.seconds << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
