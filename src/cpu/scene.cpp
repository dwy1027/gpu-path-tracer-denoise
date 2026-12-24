#include "pt/host_scene.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace pt {

void add_triangle(HostScene& scene, const Vec3& a, const Vec3& b, const Vec3& c, int material_id) {
    Triangle t;
    t.v0 = a;
    t.v1 = b;
    t.v2 = c;
    Vec3 e1 = b - a;
    Vec3 e2 = c - a;
    Vec3 n = cross(e1, e2);
    t.area = 0.5f * length(n);
    t.geo_n = t.area > 0.f ? n / (2.f * t.area) : Vec3(0.f, 1.f, 0.f);
    t.n0 = t.n1 = t.n2 = t.geo_n;
    t.material_id = material_id;
    t.light_id = -1;
    scene.triangles.push_back(t);
}

void add_quad(HostScene& scene, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, int material_id) {
    add_triangle(scene, a, b, c, material_id);
    add_triangle(scene, a, c, d, material_id);
}

void add_mesh(HostScene& scene, const MeshData& mesh, int material_id, const Vec3& translate, float scale) {
    const bool has_n = mesh.normals.size() == mesh.positions.size();
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        int i0 = mesh.indices[i];
        int i1 = mesh.indices[i + 1];
        int i2 = mesh.indices[i + 2];
        Vec3 a = mesh.positions[i0] * scale + translate;
        Vec3 b = mesh.positions[i1] * scale + translate;
        Vec3 c = mesh.positions[i2] * scale + translate;
        add_triangle(scene, a, b, c, material_id);
        if (has_n) {
            Triangle& t = scene.triangles.back();
            t.n0 = normalize(mesh.normals[i0]);
            t.n1 = normalize(mesh.normals[i1]);
            t.n2 = normalize(mesh.normals[i2]);
        }
    }
}

static void add_uv_sphere(HostScene& scene, const Vec3& center, float radius, int material_id, int stacks,
                          int slices) {
    MeshData mesh;
    for (int i = 0; i <= stacks; ++i) {
        float v = (float)i / (float)stacks;
        float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            float u = (float)j / (float)slices;
            float theta = u * 2.f * kPi;
            Vec3 n(sinf(phi) * cosf(theta), cosf(phi), sinf(phi) * sinf(theta));
            mesh.positions.push_back(center + n * radius);
            mesh.normals.push_back(n);
        }
    }
    int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            int a = i * stride + j;
            int b = a + stride;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }
    add_mesh(scene, mesh, material_id, Vec3(0.f), 1.f);
}

void finalize_scene(HostScene& scene) {
    scene.lights.clear();
    scene.light_area_sum = 0.f;
    for (int i = 0; i < (int)scene.triangles.size(); ++i) {
        Triangle& t = scene.triangles[i];
        const Material& m = scene.materials[t.material_id];
        if (m.type == MAT_EMISSIVE || max_component(m.emission) > 0.f) {
            t.light_id = (int)scene.lights.size();
            Light L;
            L.tri_id = i;
            L.emission = m.emission;
            L.area = t.area;
            scene.lights.push_back(L);
            scene.light_area_sum += t.area;
        } else {
            t.light_id = -1;
        }
    }
    build_bvh_sah(scene);
}

static Material emissive(const Vec3& e) {
    Material m{};
    m.type = MAT_EMISSIVE;
    m.emission = e;
    m.base_color = Vec3(0.f);
    m.roughness = 1.f;
    m.ior = 1.f;
    m.specular = 0.f;
    return m;
}

static Material disney(const Vec3& c, float metallic, float roughness) {
    Material m{};
    m.type = MAT_DISNEY;
    m.base_color = c;
    m.metallic = metallic;
    m.roughness = roughness;
    m.ior = 1.5f;
    m.specular = 0.5f;
    return m;
}

static Material dielectric(float ior, float roughness) {
    Material m{};
    m.type = MAT_DIELECTRIC;
    m.base_color = Vec3(1.f);
    m.ior = ior;
    m.roughness = roughness;
    m.transmission = 1.f;
    m.specular = 0.5f;
    return m;
}

static Material ggx(const Vec3& c, float roughness) {
    Material m{};
    m.type = MAT_GGX;
    m.base_color = c;
    m.metallic = 1.f;
    m.roughness = roughness;
    m.ior = 1.5f;
    m.specular = 0.5f;
    return m;
}

HostScene make_cornell_box(int width, int height) {
    HostScene s;
    s.name = "cornell";
    // Materials: 0 white, 1 red, 2 green, 3 light, 4 metal, 5 glass
    s.materials.push_back(make_lambert(Vec3(0.73f, 0.73f, 0.73f)));
    s.materials.push_back(make_lambert(Vec3(0.65f, 0.05f, 0.05f)));
    s.materials.push_back(make_lambert(Vec3(0.12f, 0.45f, 0.15f)));
    s.materials.push_back(emissive(Vec3(17.f, 12.f, 4.f)));
    s.materials.push_back(ggx(Vec3(0.95f, 0.93f, 0.88f), 0.08f));
    s.materials.push_back(dielectric(1.5f, 0.0f));

    const float x0 = -1.f, x1 = 1.f, y0 = 0.f, y1 = 2.f, z0 = -1.f, z1 = 1.f;
    // floor, ceiling, back, left, right. Camera looks from +z toward -z? 
    // Use classic: camera at z positive looking toward origin, box z in [0, 2]? 
    // Simpler coordinates: x left-right, y up, z depth with camera at +z.
    add_quad(s, Vec3(x0, y0, z1), Vec3(x1, y0, z1), Vec3(x1, y0, z0), Vec3(x0, y0, z0), 0);  // floor
    add_quad(s, Vec3(x0, y1, z0), Vec3(x1, y1, z0), Vec3(x1, y1, z1), Vec3(x0, y1, z1), 0);  // ceiling
    add_quad(s, Vec3(x0, y0, z0), Vec3(x1, y0, z0), Vec3(x1, y1, z0), Vec3(x0, y1, z0), 0);  // back
    add_quad(s, Vec3(x0, y0, z1), Vec3(x0, y0, z0), Vec3(x0, y1, z0), Vec3(x0, y1, z1), 1);  // left red
    add_quad(s, Vec3(x1, y0, z0), Vec3(x1, y0, z1), Vec3(x1, y1, z1), Vec3(x1, y1, z0), 2);  // right green

    // Ceiling light
    add_quad(s, Vec3(-0.35f, y1 - 0.001f, -0.35f), Vec3(0.35f, y1 - 0.001f, -0.35f),
             Vec3(0.35f, y1 - 0.001f, 0.35f), Vec3(-0.35f, y1 - 0.001f, 0.35f), 3);

    add_uv_sphere(s, Vec3(-0.40f, 0.35f, -0.25f), 0.35f, 5, 16, 24);
    add_uv_sphere(s, Vec3(0.42f, 0.32f, 0.20f), 0.32f, 4, 16, 24);

    s.env.desc.mode = 0;
    s.env.desc.color = Vec3(0.f);
    s.env.desc.intensity = 0.f;
    s.env.desc.sun_dir = Vec3(0.f, 1.f, 0.f);
    s.env.desc.sun_color = Vec3(0.f);
    s.env.desc.sun_cos = 0.999f;
    s.env.desc.pixels = nullptr;
    s.env.desc.width = s.env.desc.height = 0;

    s.camera = make_camera(Vec3(0.f, 1.f, 3.4f), Vec3(0.f, 1.f, 0.f), Vec3(0.f, 1.f, 0.f), 38.f, width, height,
                           0.f, 3.4f);
    finalize_scene(s);
    return s;
}

HostScene make_spheres_scene(int width, int height) {
    HostScene s;
    s.name = "spheres";
    s.materials.push_back(make_lambert(Vec3(0.55f, 0.55f, 0.58f)));  // ground
    s.materials.push_back(disney(Vec3(0.8f, 0.2f, 0.15f), 0.f, 0.4f));
    s.materials.push_back(ggx(Vec3(0.95f, 0.8f, 0.4f), 0.15f));
    s.materials.push_back(dielectric(1.5f, 0.0f));
    s.materials.push_back(disney(Vec3(0.2f, 0.35f, 0.8f), 0.85f, 0.25f));
    s.materials.push_back(emissive(Vec3(8.f, 7.5f, 6.5f)));

    add_quad(s, Vec3(-8.f, 0.f, 8.f), Vec3(8.f, 0.f, 8.f), Vec3(8.f, 0.f, -8.f), Vec3(-8.f, 0.f, -8.f), 0);
    add_uv_sphere(s, Vec3(-1.1f, 0.5f, 0.1f), 0.5f, 1, 18, 28);
    add_uv_sphere(s, Vec3(0.0f, 0.5f, -0.2f), 0.5f, 2, 18, 28);
    add_uv_sphere(s, Vec3(1.1f, 0.5f, 0.15f), 0.5f, 3, 18, 28);
    add_uv_sphere(s, Vec3(0.15f, 0.35f, 0.85f), 0.35f, 4, 16, 24);
    // Small area light above
    add_quad(s, Vec3(-0.6f, 3.2f, -0.6f), Vec3(0.6f, 3.2f, -0.6f), Vec3(0.6f, 3.2f, 0.6f), Vec3(-0.6f, 3.2f, 0.6f),
             5);

    s.env.desc.mode = 1;
    s.env.desc.color = Vec3(0.6f);
    s.env.desc.intensity = 0.85f;
    s.env.desc.sun_dir = normalize(Vec3(0.4f, 0.8f, 0.3f));
    s.env.desc.sun_color = Vec3(12.f, 10.f, 8.f);
    s.env.desc.sun_cos = 0.9992f;
    s.env.desc.pixels = nullptr;
    s.env.desc.width = s.env.desc.height = 0;

    s.camera = make_camera(Vec3(0.f, 1.3f, 4.2f), Vec3(0.f, 0.45f, 0.f), Vec3(0.f, 1.f, 0.f), 40.f, width, height,
                           0.f, 4.2f);
    finalize_scene(s);
    return s;
}

HostScene make_studio_scene(int width, int height) {
    HostScene s;
    s.name = "studio";
    s.materials.push_back(make_lambert(Vec3(0.62f, 0.62f, 0.64f)));
    s.materials.push_back(disney(Vec3(0.9f, 0.55f, 0.2f), 0.1f, 0.35f));
    s.materials.push_back(ggx(Vec3(0.9f, 0.9f, 0.95f), 0.05f));
    s.materials.push_back(dielectric(1.33f, 0.02f));
    s.materials.push_back(make_lambert(Vec3(0.15f, 0.45f, 0.25f)));
    s.materials.push_back(emissive(Vec3(14.f, 13.f, 11.f)));

    add_quad(s, Vec3(-4.f, 0.f, 4.f), Vec3(4.f, 0.f, 4.f), Vec3(4.f, 0.f, -4.f), Vec3(-4.f, 0.f, -4.f), 0);
    add_quad(s, Vec3(-4.f, 0.f, -2.2f), Vec3(4.f, 0.f, -2.2f), Vec3(4.f, 3.f, -2.2f), Vec3(-4.f, 3.f, -2.2f), 0);

    // Box
    auto box = [&](const Vec3& mn, const Vec3& mx, int mat) {
        add_quad(s, Vec3(mn.x, mn.y, mx.z), Vec3(mx.x, mn.y, mx.z), Vec3(mx.x, mx.y, mx.z), Vec3(mn.x, mx.y, mx.z),
                 mat);
        add_quad(s, Vec3(mx.x, mn.y, mn.z), Vec3(mn.x, mn.y, mn.z), Vec3(mn.x, mx.y, mn.z), Vec3(mx.x, mx.y, mn.z),
                 mat);
        add_quad(s, Vec3(mn.x, mn.y, mn.z), Vec3(mn.x, mn.y, mx.z), Vec3(mn.x, mx.y, mx.z), Vec3(mn.x, mx.y, mn.z),
                 mat);
        add_quad(s, Vec3(mx.x, mn.y, mx.z), Vec3(mx.x, mn.y, mn.z), Vec3(mx.x, mx.y, mn.z), Vec3(mx.x, mx.y, mx.z),
                 mat);
        add_quad(s, Vec3(mn.x, mx.y, mx.z), Vec3(mx.x, mx.y, mx.z), Vec3(mx.x, mx.y, mn.z), Vec3(mn.x, mx.y, mn.z),
                 mat);
        add_quad(s, Vec3(mn.x, mn.y, mn.z), Vec3(mx.x, mn.y, mn.z), Vec3(mx.x, mn.y, mx.z), Vec3(mn.x, mn.y, mx.z),
                 mat);
    };
    box(Vec3(-0.85f, 0.f, -0.55f), Vec3(-0.25f, 0.9f, 0.05f), 1);
    add_uv_sphere(s, Vec3(0.45f, 0.4f, -0.15f), 0.4f, 2, 18, 28);
    add_uv_sphere(s, Vec3(0.05f, 0.28f, 0.55f), 0.28f, 3, 16, 24);
    add_uv_sphere(s, Vec3(-0.15f, 0.22f, 0.85f), 0.22f, 4, 14, 20);
    add_quad(s, Vec3(-0.8f, 2.6f, -0.4f), Vec3(0.8f, 2.6f, -0.4f), Vec3(0.8f, 2.6f, 0.5f), Vec3(-0.8f, 2.6f, 0.5f),
             5);

    s.env.desc.mode = 1;
    s.env.desc.intensity = 0.35f;
    s.env.desc.sun_dir = normalize(Vec3(-0.3f, 0.9f, 0.2f));
    s.env.desc.sun_color = Vec3(6.f, 5.5f, 4.5f);
    s.env.desc.sun_cos = 0.999f;
    s.env.desc.pixels = nullptr;
    s.env.desc.width = s.env.desc.height = 0;

    s.camera = make_camera(Vec3(0.2f, 1.15f, 3.6f), Vec3(0.f, 0.45f, 0.f), Vec3(0.f, 1.f, 0.f), 38.f, width,
                           height, 0.f, 3.6f);
    finalize_scene(s);
    return s;
}

static float hash01(int seed, int salt) {
    uint32_t x = (uint32_t)seed * 747796405u + (uint32_t)salt * 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return (x >> 8) * (1.f / 16777216.f);
}

void apply_scene_variant(HostScene& scene, int variant_seed) {
    if (variant_seed == 0) return;
    for (int i = 0; i < (int)scene.materials.size(); ++i) {
        Material& m = scene.materials[i];
        float a = 0.75f + 0.5f * hash01(variant_seed, 10 + i);
        float b = 0.75f + 0.5f * hash01(variant_seed, 40 + i);
        float c = 0.75f + 0.5f * hash01(variant_seed, 70 + i);
        if (m.type == MAT_EMISSIVE) {
            float s = 0.6f + 0.9f * hash01(variant_seed, 100 + i);
            m.emission = m.emission * s;
        } else {
            m.base_color.x = saturate(m.base_color.x * a);
            m.base_color.y = saturate(m.base_color.y * b);
            m.base_color.z = saturate(m.base_color.z * c);
            if (m.type == MAT_GGX || m.type == MAT_DISNEY) {
                m.roughness = clampf(m.roughness * (0.6f + 0.8f * hash01(variant_seed, 130 + i)), 0.02f, 1.f);
                if (m.type == MAT_DISNEY) {
                    m.metallic = saturate(m.metallic + (hash01(variant_seed, 160 + i) - 0.5f) * 0.4f);
                }
            }
        }
    }
    scene.env.desc.intensity *= 0.7f + 0.7f * hash01(variant_seed, 200);
    scene.env.desc.sun_dir = normalize(scene.env.desc.sun_dir +
                                       Vec3(hash01(variant_seed, 201) - 0.5f, 0.f, hash01(variant_seed, 202) - 0.5f));
    finalize_scene(scene);
}

void set_scene_camera(HostScene& scene, const Vec3& eye, int width, int height) {
    Vec3 target(0.f, scene.name == "cornell" ? 1.f : 0.45f, 0.f);
    float dist = length(eye - target);
    float fov = scene.name == "cornell" ? 38.f : 40.f;
    scene.camera = make_camera(eye, target, Vec3(0.f, 1.f, 0.f), fov, width, height, 0.f, dist);
}

HostScene make_random_scene(int width, int height, int seed) {
    HostScene s;
    s.name = "random";
    s.materials.push_back(make_lambert(Vec3(0.55f, 0.55f, 0.58f)));
    s.materials.push_back(disney(Vec3(0.7f, 0.25f, 0.2f), 0.1f, 0.4f));
    s.materials.push_back(ggx(Vec3(0.9f, 0.85f, 0.7f), 0.12f));
    s.materials.push_back(dielectric(1.5f, 0.0f));
    s.materials.push_back(disney(Vec3(0.2f, 0.4f, 0.75f), 0.7f, 0.3f));
    s.materials.push_back(emissive(Vec3(10.f, 9.f, 8.f)));

    add_quad(s, Vec3(-6.f, 0.f, 6.f), Vec3(6.f, 0.f, 6.f), Vec3(6.f, 0.f, -6.f), Vec3(-6.f, 0.f, -6.f), 0);
    int n_spheres = 3 + (int)(hash01(seed, 1) * 3.f);
    for (int i = 0; i < n_spheres; ++i) {
        float x = -1.6f + 3.2f * hash01(seed, 10 + i);
        float z = -1.2f + 2.4f * hash01(seed, 20 + i);
        float r = 0.25f + 0.35f * hash01(seed, 30 + i);
        int mat = 1 + (i % 4);
        add_uv_sphere(s, Vec3(x, r, z), r, mat, 14, 20);
    }
    float lx = 0.4f + 0.5f * hash01(seed, 50);
    add_quad(s, Vec3(-lx, 3.0f, -lx), Vec3(lx, 3.0f, -lx), Vec3(lx, 3.0f, lx), Vec3(-lx, 3.0f, lx), 5);

    s.env.desc.mode = 1;
    s.env.desc.intensity = 0.4f + 0.6f * hash01(seed, 60);
    s.env.desc.sun_dir = normalize(Vec3(hash01(seed, 61) - 0.5f, 0.7f, hash01(seed, 62) - 0.5f));
    s.env.desc.sun_color = Vec3(8.f, 7.f, 6.f);
    s.env.desc.sun_cos = 0.999f;
    s.env.desc.pixels = nullptr;
    s.env.desc.width = s.env.desc.height = 0;

    float eye_x = -0.4f + 0.8f * hash01(seed, 70);
    float eye_y = 1.1f + 0.4f * hash01(seed, 71);
    float eye_z = 3.6f + 0.8f * hash01(seed, 72);
    s.camera = make_camera(Vec3(eye_x, eye_y, eye_z), Vec3(0.f, 0.45f, 0.f), Vec3(0.f, 1.f, 0.f), 40.f, width,
                           height, 0.f, 4.0f);
    finalize_scene(s);
    apply_scene_variant(s, seed == 0 ? 1 : seed);
    return s;
}

HostScene make_builtin_scene(const std::string& name, int width, int height, int variant_seed) {
    HostScene scene;
    if (name == "cornell") scene = make_cornell_box(width, height);
    else if (name == "spheres") scene = make_spheres_scene(width, height);
    else if (name == "studio") scene = make_studio_scene(width, height);
    else if (name == "random") return make_random_scene(width, height, variant_seed == 0 ? 1 : variant_seed);
    else throw std::runtime_error("unknown scene: " + name);
    apply_scene_variant(scene, variant_seed);
    return scene;
}

}  // namespace pt
