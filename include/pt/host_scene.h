#pragma once

#include "pt/bsdf.h"
#include "pt/bvh.h"
#include "pt/camera.h"
#include "pt/env.h"
#include "pt/integrator.h"

#include <string>
#include <vector>

namespace pt {

struct HostEnv {
    EnvLight desc;
    std::vector<float> pixels;
};

struct HostScene {
    std::vector<Triangle> triangles;
    std::vector<Material> materials;
    std::vector<Light> lights;
    std::vector<CompactBVHNode> nodes;
    std::vector<int> prim_ids;
    HostEnv env;
    Camera camera;
    std::string name;
    float light_area_sum = 0.f;

    SceneView view() const {
        SceneView v;
        v.nodes = nodes.data();
        v.node_count = (int)nodes.size();
        v.prim_ids = prim_ids.data();
        v.triangles = triangles.data();
        v.triangle_count = (int)triangles.size();
        return v;
    }

    TraceScene trace_scene() const {
        TraceScene s;
        s.geom = view();
        s.materials = materials.data();
        s.lights = lights.data();
        s.light_count = (int)lights.size();
        s.light_area_sum = light_area_sum;
        s.env = env.desc;
        if (!env.pixels.empty()) s.env.pixels = env.pixels.data();
        return s;
    }
};

struct MeshData {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<int> indices;  // triples
};

void add_triangle(HostScene& scene, const Vec3& a, const Vec3& b, const Vec3& c, int material_id);
void add_quad(HostScene& scene, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, int material_id);
void add_mesh(HostScene& scene, const MeshData& mesh, int material_id, const Vec3& translate, float scale);
void finalize_scene(HostScene& scene);
void build_bvh_sah(HostScene& scene);

bool load_obj(const std::string& path, MeshData& mesh, std::string& err);
bool load_gltf(const std::string& path, MeshData& mesh, std::string& err);

HostScene make_cornell_box(int width, int height);
HostScene make_spheres_scene(int width, int height);
HostScene make_studio_scene(int width, int height);
HostScene make_random_scene(int width, int height, int seed);
HostScene make_builtin_scene(const std::string& name, int width, int height, int variant_seed = 0);
void apply_scene_variant(HostScene& scene, int variant_seed);
void set_scene_camera(HostScene& scene, const Vec3& eye, int width, int height);

}  // namespace pt
