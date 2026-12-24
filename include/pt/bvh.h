#pragma once

#include "pt/math.h"

#include <cstdint>

namespace pt {

// Compact 32-byte BVH node for cache-friendly traversal (CPU and CUDA).
// Interior: nprims == 0, left/right are child indices.
// Leaf: nprims > 0, left is the first primitive index in prim_ids.
struct BVHNode {
    float bmin[3];
    float bmax[3];
    int left;
    int nprims;  // 0 = interior; >0 = leaf primitive count. right child = left+1 for interior if packed,
                 // but we store right in a parallel array-free way: for interior, prim offset unused
                 // and we store right child in an extra field to keep 32 bytes... 6 floats + 2 ints = 32.
                 // So we pack: leaf uses left as prim start; interior uses left as left child and we
                 // recover right as left+1 only if we emit children consecutively.
                 // We emit left then right consecutively, so right = left + 1 is NOT always true
                 // because left subtree may contain many nodes.
                 // Keep right child by encoding: for interior, nprims=0 and we store right in... we only have 2 ints.
                 // Solution: interior left = left child index; right child is always left+1 if we build
                 // with a linear layout where left child is the next node (index+1) and right is stored in left.
                 // Standard compact layout:
                 //   interior: left = left child, nprims = 0, right child stored by making left the index
                 //   of left child and right child index = left+1? No.
                 // Better 32-byte layout used widely:
                 //   float min[3], max[3], int leftFirst, int count
                 //   if count==0: leftFirst is left child; right child is leftFirst+1 (children allocated pairwise)
};

// Pairwise allocation: interior node i has children at `left` and `left+1`.
struct CompactBVHNode {
    float minx, miny, minz;
    float maxx, maxy, maxz;
    int left_or_prim;  // interior: left child index; leaf: first prim_ids index
    int count;         // 0 interior, >0 leaf count
};

static_assert(sizeof(CompactBVHNode) == 32, "BVH node must be 32 bytes");

struct Triangle {
    Vec3 v0, v1, v2;
    Vec3 n0, n1, n2;
    Vec3 geo_n;
    int material_id;
    int light_id;  // -1 if not emissive
    float area;
};

struct Hit {
    float t;
    float u, v;
    int tri_id;
    Vec3 p;
    Vec3 ng;
    Vec3 ns;
    bool front_face;
};

PT_HD PT_INLINE bool triangle_hit(const Triangle& tri, const Ray& ray, float tmin, float tmax, Hit& hit) {
    // Möller–Trumbore
    Vec3 e1 = tri.v1 - tri.v0;
    Vec3 e2 = tri.v2 - tri.v0;
    Vec3 pvec = cross(ray.d, e2);
    float det = dot(e1, pvec);
    if (absf(det) < 1e-10f) return false;
    float inv_det = 1.f / det;
    Vec3 tvec = ray.o - tri.v0;
    float u = dot(tvec, pvec) * inv_det;
    if (u < 0.f || u > 1.f) return false;
    Vec3 qvec = cross(tvec, e1);
    float v = dot(ray.d, qvec) * inv_det;
    if (v < 0.f || u + v > 1.f) return false;
    float t = dot(e2, qvec) * inv_det;
    if (t < tmin || t > tmax) return false;
    hit.t = t;
    hit.u = u;
    hit.v = v;
    hit.p = ray.at(t);
    hit.ng = tri.geo_n;
    float w = 1.f - u - v;
    Vec3 ns = tri.n0 * w + tri.n1 * u + tri.n2 * v;
    if (length2(ns) < 1e-12f) ns = tri.geo_n;
    hit.ns = normalize(ns);
    hit.front_face = dot(ray.d, hit.ng) < 0.f;
    if (!hit.front_face) {
        hit.ng = -hit.ng;
        hit.ns = -hit.ns;
    }
    // Keep shading normal in the same hemisphere as the geometric normal.
    if (dot(hit.ns, hit.ng) < 0.f) hit.ns = -hit.ns;
    return true;
}

struct SceneView {
    const CompactBVHNode* nodes;
    int node_count;
    const int* prim_ids;
    const Triangle* triangles;
    int triangle_count;
};

PT_HD PT_INLINE bool bvh_intersect(const SceneView& scene, const Ray& ray, Hit& hit, bool any_hit) {
    if (scene.node_count <= 0) return false;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    bool found = false;
    float tmax = ray.tmax;
    hit.t = tmax;
    hit.tri_id = -1;

    while (sp > 0) {
        int ni = stack[--sp];
        const CompactBVHNode& node = scene.nodes[ni];
        AABB box(Vec3(node.minx, node.miny, node.minz), Vec3(node.maxx, node.maxy, node.maxz));
        if (!aabb_hit(box, ray, ray.tmin, tmax)) continue;

        if (node.count > 0) {
            for (int i = 0; i < node.count; ++i) {
                int tid = scene.prim_ids[node.left_or_prim + i];
                Hit tmp;
                if (triangle_hit(scene.triangles[tid], ray, ray.tmin, tmax, tmp)) {
                    tmp.tri_id = tid;
                    found = true;
                    tmax = tmp.t;
                    hit = tmp;
                    if (any_hit) return true;
                }
            }
        } else {
            int left = node.left_or_prim;
            int right = left + 1;
            // Visit nearer child last so it is popped first (stack).
            const CompactBVHNode& L = scene.nodes[left];
            const CompactBVHNode& R = scene.nodes[right];
            AABB lb(Vec3(L.minx, L.miny, L.minz), Vec3(L.maxx, L.maxy, L.maxz));
            AABB rb(Vec3(R.minx, R.miny, R.minz), Vec3(R.maxx, R.maxy, R.maxz));
            Vec3 lc = lb.centroid();
            Vec3 rc = rb.centroid();
            float dl = length2(lc - ray.o);
            float dr = length2(rc - ray.o);
            if (dl < dr) {
                if (sp < 63) stack[sp++] = right;
                if (sp < 63) stack[sp++] = left;
            } else {
                if (sp < 63) stack[sp++] = left;
                if (sp < 63) stack[sp++] = right;
            }
        }
    }
    return found;
}

PT_HD PT_INLINE bool occluded(const SceneView& scene, const Vec3& p, const Vec3& n, const Vec3& target) {
    Vec3 d = target - p;
    float dist = length(d);
    if (dist < 1e-6f) return false;
    Ray ray(p + n * 1e-4f, d / dist);
    ray.tmin = 1e-4f;
    ray.tmax = dist - 1e-4f;
    Hit hit;
    return bvh_intersect(scene, ray, hit, true);
}

}  // namespace pt
