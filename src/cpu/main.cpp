#include "pt/host_scene.h"
#include "pt/renderer.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

namespace {

void usage() {
    std::cerr
        << "pt_cpu --scene cornell|spheres|studio [--obj path] [--gltf path]\n"
        << "       --width W --height H --spp N --max-depth D --out prefix\n"
        << "       [--threads T] [--exposure E] [--no-nee] [--no-mis] [--seed-offset K]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string scene_name = "cornell";
    std::string obj_path;
    std::string gltf_path;
    std::string out = "output/render";
    int width = 128;
    int height = 128;
    int spp = 16;
    int max_depth = 8;
    int threads = 0;
    int sample_offset = 0;
    float exposure = 0.f;
    bool nee = true;
    bool mis = true;
    bool cam_override = false;
    float eye_x = 0.f, eye_y = 0.f, eye_z = 0.f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--scene") scene_name = next();
        else if (a == "--obj") obj_path = next();
        else if (a == "--gltf") gltf_path = next();
        else if (a == "--width") width = std::stoi(next());
        else if (a == "--height") height = std::stoi(next());
        else if (a == "--spp") spp = std::stoi(next());
        else if (a == "--max-depth") max_depth = std::stoi(next());
        else if (a == "--out") out = next();
        else if (a == "--threads") threads = std::stoi(next());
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
        else if (a == "--help") {
            usage();
            return 0;
        } else {
            std::cerr << "unknown arg: " << a << "\n";
            usage();
            return 1;
        }
    }

    try {
        pt::HostScene scene = pt::make_builtin_scene(scene_name, width, height);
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
        if (cam_override) {
            pt::Vec3 target(0.f, scene.name == "cornell" ? 1.f : 0.45f, 0.f);
            float dist = pt::length(pt::Vec3(eye_x, eye_y, eye_z) - target);
            scene.camera = pt::make_camera(pt::Vec3(eye_x, eye_y, eye_z), target, pt::Vec3(0.f, 1.f, 0.f),
                                           scene.name == "cornell" ? 38.f : 40.f, width, height, 0.f, dist);
        }

        pt::RenderParams params;
        params.spp = spp;
        params.max_depth = max_depth;
        params.rr_start = 3;
        params.sample_offset = sample_offset;
        params.frame = 0;
        params.nee = nee;
        params.mis = mis;

        if (threads <= 0) threads = (int)std::thread::hardware_concurrency();
        std::cout << "scene=" << scene.name << " tris=" << scene.triangles.size()
                  << " nodes=" << scene.nodes.size() << " lights=" << scene.lights.size()
                  << " res=" << width << "x" << height << " spp=" << spp << " threads=" << threads << "\n";

        pt::RenderOutput result = pt::render_cpu(scene, params, threads);
        std::filesystem::path out_path(out);
        if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
        if (!pt::write_render_outputs(out, result, exposure)) {
            std::cerr << "failed to write outputs with prefix " << out << "\n";
            return 1;
        }
        std::cout << "render_seconds=" << result.seconds << "\n";
        std::cout << "wrote " << out << ".pfm/.png and AOVs\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
