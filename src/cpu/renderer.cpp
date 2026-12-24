#include "pt/renderer.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pt {

RenderOutput render_cpu(const HostScene& scene, const RenderParams& params, int threads) {
    RenderOutput out;
    const int w = scene.camera.width;
    const int h = scene.camera.height;
    out.beauty.width = out.albedo.width = out.normal.width = out.depth.width = w;
    out.beauty.height = out.albedo.height = out.normal.height = out.depth.height = h;
    out.beauty.channels = out.albedo.channels = out.normal.channels = 3;
    out.depth.channels = 3;
    out.beauty.data.assign((size_t)w * h * 3, 0.f);
    out.albedo.data.assign((size_t)w * h * 3, 0.f);
    out.normal.data.assign((size_t)w * h * 3, 0.f);
    out.depth.data.assign((size_t)w * h * 3, 0.f);

    TraceScene ts = scene.trace_scene();
    auto t0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif

#pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            Vec3 rad(0.f), alb(0.f), nrm(0.f);
            float dep = 0.f;
            for (int s = 0; s < params.spp; ++s) {
                PathResult pr = trace_path(ts, scene.camera, x, y, s, params);
                rad += pr.radiance;
                alb += pr.albedo;
                nrm += pr.normal;
                dep += pr.depth;
            }
            float inv = 1.f / (float)params.spp;
            int i = (y * w + x) * 3;
            out.beauty.data[i] = rad.x * inv;
            out.beauty.data[i + 1] = rad.y * inv;
            out.beauty.data[i + 2] = rad.z * inv;
            out.albedo.data[i] = alb.x * inv;
            out.albedo.data[i + 1] = alb.y * inv;
            out.albedo.data[i + 2] = alb.z * inv;
            Vec3 n = normalize(nrm);
            out.normal.data[i] = n.x;
            out.normal.data[i + 1] = n.y;
            out.normal.data[i + 2] = n.z;
            float d = dep * inv;
            out.depth.data[i] = out.depth.data[i + 1] = out.depth.data[i + 2] = d;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    out.seconds = std::chrono::duration<double>(t1 - t0).count();
    return out;
}

bool write_render_outputs(const std::string& prefix, const RenderOutput& out, float exposure) {
    bool ok = true;
    ok = write_pfm(prefix + ".pfm", out.beauty) && ok;
    ok = write_pfm(prefix + "_albedo.pfm", out.albedo) && ok;
    ok = write_pfm(prefix + "_normal.pfm", out.normal) && ok;
    ok = write_pfm(prefix + "_depth.pfm", out.depth) && ok;
    float exp = exposure > 0.f ? exposure : auto_exposure(out.beauty);
    ok = write_png_tonemap(prefix + ".png", out.beauty, exp) && ok;
    ok = write_png_ldr(prefix + "_albedo.png", out.albedo, false) && ok;
    ok = write_png_ldr(prefix + "_normal.png", out.normal, true) && ok;
    Image depth_vis = out.depth;
    float dmax = 1e-4f;
    for (float v : depth_vis.data) dmax = std::max(dmax, v);
    for (float& v : depth_vis.data) v = 1.f - saturate(v / dmax);
    ok = write_png_ldr(prefix + "_depth.png", depth_vis, false) && ok;
    return ok;
}

}  // namespace pt
