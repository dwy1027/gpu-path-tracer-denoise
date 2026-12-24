#include "pt/renderer.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>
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

__global__ void render_kernel(SceneView geom, const Material* materials, const Light* lights, int light_count,
                              float light_area_sum, EnvLight env, Camera cam, RenderParams params, int spp,
                              float* beauty, float* albedo, float* normal, float* depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cam.width || y >= cam.height) return;

    TraceScene sc;
    sc.geom = geom;
    sc.materials = materials;
    sc.lights = lights;
    sc.light_count = light_count;
    sc.light_area_sum = light_area_sum;
    sc.env = env;

    Vec3 rad(0.f), alb(0.f), nrm(0.f);
    float dep = 0.f;
    for (int s = 0; s < spp; ++s) {
        PathResult pr = trace_path(sc, cam, x, y, s, params);
        rad += pr.radiance;
        alb += pr.albedo;
        nrm += pr.normal;
        dep += pr.depth;
    }
    float inv = 1.f / (float)spp;
    int i = (y * cam.width + x) * 3;
    beauty[i] = rad.x * inv;
    beauty[i + 1] = rad.y * inv;
    beauty[i + 2] = rad.z * inv;
    albedo[i] = alb.x * inv;
    albedo[i + 1] = alb.y * inv;
    albedo[i + 2] = alb.z * inv;
    Vec3 n = normalize(nrm);
    normal[i] = n.x;
    normal[i + 1] = n.y;
    normal[i + 2] = n.z;
    float d = dep * inv;
    depth[i] = depth[i + 1] = depth[i + 2] = d;
}

template <typename T>
T* upload(const std::vector<T>& host) {
    T* dev = nullptr;
    CUDA_CHECK(cudaMalloc(&dev, sizeof(T) * host.size()));
    CUDA_CHECK(cudaMemcpy(dev, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice));
    return dev;
}

}  // namespace

RenderOutput render_cuda(const HostScene& scene, const RenderParams& params) {
    RenderOutput out;
    const int w = scene.camera.width;
    const int h = scene.camera.height;
    const int n = w * h * 3;
    out.beauty.width = out.albedo.width = out.normal.width = out.depth.width = w;
    out.beauty.height = out.albedo.height = out.normal.height = out.depth.height = h;
    out.beauty.channels = out.albedo.channels = out.normal.channels = out.depth.channels = 3;
    out.beauty.data.assign(n, 0.f);
    out.albedo.data.assign(n, 0.f);
    out.normal.data.assign(n, 0.f);
    out.depth.data.assign(n, 0.f);

    CompactBVHNode* d_nodes = upload(scene.nodes);
    int* d_prim = upload(scene.prim_ids);
    Triangle* d_tris = upload(scene.triangles);
    Material* d_mats = upload(scene.materials);
    Light* d_lights = nullptr;
    if (!scene.lights.empty()) d_lights = upload(scene.lights);

    float* d_env = nullptr;
    EnvLight env = scene.env.desc;
    if (!scene.env.pixels.empty()) {
        CUDA_CHECK(cudaMalloc(&d_env, sizeof(float) * scene.env.pixels.size()));
        CUDA_CHECK(cudaMemcpy(d_env, scene.env.pixels.data(), sizeof(float) * scene.env.pixels.size(),
                              cudaMemcpyHostToDevice));
        env.pixels = d_env;
    } else {
        env.pixels = nullptr;
    }

    float *d_beauty = nullptr, *d_albedo = nullptr, *d_normal = nullptr, *d_depth = nullptr;
    CUDA_CHECK(cudaMalloc(&d_beauty, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_albedo, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_normal, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_depth, sizeof(float) * n));

    SceneView geom;
    geom.nodes = d_nodes;
    geom.node_count = (int)scene.nodes.size();
    geom.prim_ids = d_prim;
    geom.triangles = d_tris;
    geom.triangle_count = (int)scene.triangles.size();

    dim3 block(8, 8);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    render_kernel<<<grid, block>>>(geom, d_mats, d_lights, (int)scene.lights.size(), scene.light_area_sum, env,
                                   scene.camera, params, params.spp, d_beauty, d_albedo, d_normal, d_depth);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    out.seconds = std::chrono::duration<double>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(out.beauty.data.data(), d_beauty, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.albedo.data.data(), d_albedo, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.normal.data.data(), d_normal, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.depth.data.data(), d_depth, sizeof(float) * n, cudaMemcpyDeviceToHost));

    cudaFree(d_nodes);
    cudaFree(d_prim);
    cudaFree(d_tris);
    cudaFree(d_mats);
    if (d_lights) cudaFree(d_lights);
    if (d_env) cudaFree(d_env);
    cudaFree(d_beauty);
    cudaFree(d_albedo);
    cudaFree(d_normal);
    cudaFree(d_depth);
    return out;
}

}  // namespace pt
