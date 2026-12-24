#include "pt/bsdf.h"
#include "pt/bvh.h"
#include "pt/camera.h"
#include "pt/denoise.h"
#include "pt/host_scene.h"
#include "pt/image_io.h"
#include "pt/integrator.h"
#include "pt/math.h"
#include "pt/rng.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

static int g_fails = 0;
static int g_checks = 0;

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        ++g_checks;                                                                          \
        if (!(cond)) {                                                                       \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #cond << "\n";     \
            ++g_fails;                                                                       \
        }                                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                \
    do {                                                                                     \
        ++g_checks;                                                                          \
        if (std::fabs((a) - (b)) > (eps)) {                                                  \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << (a) << " vs " << (b) \
                      << "\n";                                                               \
            ++g_fails;                                                                       \
        }                                                                                    \
    } while (0)

static void test_math() {
    using namespace pt;
    Vec3 a(1, 2, 3), b(4, 5, 6);
    CHECK_NEAR(dot(a, b), 32.f, 1e-6f);
    Vec3 c = cross(Vec3(1, 0, 0), Vec3(0, 1, 0));
    CHECK_NEAR(c.z, 1.f, 1e-6f);
    Vec3 n = normalize(Vec3(0, 3, 4));
    CHECK_NEAR(length(n), 1.f, 1e-6f);
    Vec3 t, bb;
    orthonormal_basis(Vec3(0, 1, 0), t, bb);
    CHECK_NEAR(dot(t, Vec3(0, 1, 0)), 0.f, 1e-5f);
    CHECK_NEAR(length(t), 1.f, 1e-5f);
    CHECK_NEAR(power_heuristic(1.f, 1.f), 0.5f, 1e-6f);
}

static void test_rng() {
    using namespace pt;
    Rng a = make_pixel_rng(3, 7, 1, 0);
    Rng b = make_pixel_rng(3, 7, 1, 0);
    Rng c = make_pixel_rng(3, 7, 2, 0);
    CHECK(a.next_u32() == b.next_u32());
    CHECK(make_pixel_rng(3, 7, 1, 0).next_u32() != c.next_u32());
    float u = a.next();
    CHECK(u >= 0.f && u < 1.f);
}

static void test_triangle_and_bvh() {
    using namespace pt;
    HostScene s;
    s.materials.push_back(make_lambert(Vec3(0.5f)));
    add_triangle(s, Vec3(-1, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), 0);
    add_triangle(s, Vec3(-1, 0, -1), Vec3(1, 0, -1), Vec3(0, 1, -1), 0);
    finalize_scene(s);
    CHECK(s.nodes.size() >= 1);
    CHECK(s.prim_ids.size() == 2);

    Ray ray(Vec3(0, 0.3f, 1), Vec3(0, 0, -1));
    Hit hit;
    bool found = bvh_intersect(s.view(), ray, hit, false);
    CHECK(found);
    CHECK(hit.tri_id == 0);
    CHECK(hit.t > 0.9f && hit.t < 1.1f);

    Ray miss(Vec3(0, 5, 1), Vec3(0, 0, -1));
    CHECK(!bvh_intersect(s.view(), miss, hit, false));
}

static void test_materials() {
    using namespace pt;
    Material lam = make_lambert(Vec3(0.8f, 0.2f, 0.2f));
    Vec3 ns(0, 1, 0);
    Vec3 wo = normalize(Vec3(0, 1, 0.2f));
    Vec3 wi = normalize(Vec3(0.1f, 1, 0));
    Vec3 f = eval_bsdf(lam, ns, wo, wi);
    CHECK(f.x > 0.f);
    CHECK_NEAR(bsdf_pdf(lam, ns, wo, wi) > 0.f ? 1.f : 0.f, 1.f, 0.f);

    Rng rng = make_pixel_rng(0, 0, 0, 0);
    BSDFSample s = sample_bsdf(lam, ns, ns, wo, rng);
    CHECK(s.pdf > 0.f);
    CHECK(s.wi.y > 0.f);

    Material glass{};
    glass.type = MAT_DIELECTRIC;
    glass.ior = 1.5f;
    glass.roughness = 0.f;
    glass.base_color = Vec3(1.f);
    BSDFSample g = sample_bsdf(glass, ns, ns, wo, rng);
    CHECK(g.pdf > 0.f);
    CHECK(length(g.wi) > 0.5f);

    CHECK(dielectric_fresnel(1.f, 1.f, 1.5f) > 0.03f);
    CHECK(dielectric_fresnel(1.f, 1.f, 1.5f) < 0.05f);
}

static void test_cornell_bvh() {
    using namespace pt;
    HostScene s = make_cornell_box(16, 16);
    CHECK(s.triangles.size() > 10);
    CHECK(s.lights.size() >= 2);
    CHECK(s.nodes.size() >= 1);
    Rng rng = make_pixel_rng(8, 8, 0, 0);
    Ray ray = camera_ray(s.camera, 8, 8, rng);
    Hit hit;
    CHECK(bvh_intersect(s.view(), ray, hit, false));
}

static void test_trace_determinism() {
    using namespace pt;
    HostScene s = make_cornell_box(8, 8);
    RenderParams p;
    p.spp = 1;
    p.max_depth = 4;
    p.rr_start = 3;
    p.sample_offset = 0;
    p.frame = 0;
    p.nee = true;
    p.mis = true;
    TraceScene ts = s.trace_scene();
    PathResult a = trace_path(ts, s.camera, 4, 4, 0, p);
    PathResult b = trace_path(ts, s.camera, 4, 4, 0, p);
    CHECK_NEAR(a.radiance.x, b.radiance.x, 0.f);
    CHECK_NEAR(a.radiance.y, b.radiance.y, 0.f);
    CHECK(is_finite3(a.radiance));
}

static void test_obj_gltf() {
    using namespace pt;
    MeshData mesh;
    std::string err;
    bool obj_ok = load_obj("scenes/meshes/cube.obj", mesh, err);
    if (!obj_ok) {
        std::cerr << err << "\n";
    }
    CHECK(obj_ok);
    CHECK(mesh.indices.size() >= 36);

    MeshData gmesh;
    bool gltf_ok = load_gltf("scenes/meshes/triangle.gltf", gmesh, err);
    if (!gltf_ok) std::cerr << err << "\n";
    CHECK(gltf_ok);
    CHECK(gmesh.indices.size() == 3);
}

static void test_pfm_roundtrip() {
    using namespace pt;
    Image img;
    img.width = 2;
    img.height = 2;
    img.channels = 3;
    img.data = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 1.1f, 1.2f};
    CHECK(write_pfm("/tmp/pt_test.pfm", img));
    Image rd;
    CHECK(read_pfm("/tmp/pt_test.pfm", rd));
    CHECK(rd.width == 2 && rd.height == 2);
    CHECK_NEAR(rd.data[0], 0.1f, 1e-6f);
    CHECK_NEAR(rd.data[11], 1.2f, 1e-6f);
}

static void test_random_scene_and_variant() {
    using namespace pt;
    HostScene a = make_builtin_scene("random", 16, 16, 11);
    HostScene b = make_builtin_scene("random", 16, 16, 11);
    HostScene c = make_builtin_scene("cornell", 16, 16, 5);
    CHECK(a.triangles.size() > 10);
    CHECK(a.triangles.size() == b.triangles.size());
    CHECK(c.lights.size() >= 2);
}

static void test_cpu_denoise() {
    using namespace pt;
    Image color, albedo, normal, depth;
    color.width = albedo.width = normal.width = depth.width = 8;
    color.height = albedo.height = normal.height = depth.height = 8;
    color.channels = albedo.channels = normal.channels = depth.channels = 3;
    color.data.assign(8 * 8 * 3, 0.4f);
    albedo.data.assign(8 * 8 * 3, 0.5f);
    normal.data.assign(8 * 8 * 3, 0.f);
    depth.data.assign(8 * 8 * 3, 1.f);
    for (int i = 0; i < 64; ++i) normal.data[i * 3 + 2] = 1.f;
    color.data[0] = 1.5f;
    DenoiseParams p;
    Image b = denoise_bilateral_cpu(color, albedo, normal, depth, p);
    Image a = denoise_atrous_cpu(color, albedo, normal, depth, p);
    CHECK(b.data.size() == color.data.size());
    CHECK(a.data.size() == color.data.size());
    CHECK(std::isfinite(b.data[0]));
    CHECK(std::isfinite(a.data[0]));
}

int main() {
    test_math();
    test_rng();
    test_triangle_and_bvh();
    test_materials();
    test_cornell_bvh();
    test_trace_determinism();
    test_obj_gltf();
    test_pfm_roundtrip();
    test_random_scene_and_variant();
    test_cpu_denoise();
    std::cout << "checks=" << g_checks << " fails=" << g_fails << "\n";
    return g_fails ? 1 : 0;
}
