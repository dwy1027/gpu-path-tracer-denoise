#pragma once

#include "pt/bsdf.h"
#include "pt/bvh.h"
#include "pt/camera.h"
#include "pt/env.h"
#include "pt/rng.h"

namespace pt {

struct Light {
    int tri_id;
    Vec3 emission;
    float area;
};

struct RenderParams {
    int spp;
    int max_depth;
    int rr_start;
    int sample_offset;
    int frame;
    bool nee;
    bool mis;
};

struct PathResult {
    Vec3 radiance;
    Vec3 albedo;
    Vec3 normal;
    float depth;
};

struct TraceScene {
    SceneView geom;
    const Material* materials;
    const Light* lights;
    int light_count;
    float light_area_sum;
    EnvLight env;
};

PT_HD PT_INLINE Vec3 sample_triangle(const Triangle& tri, float u1, float u2, float& pdf, Vec3& n) {
    float su = sqrtf(u1);
    float b0 = 1.f - su;
    float b1 = u2 * su;
    float b2 = 1.f - b0 - b1;
    Vec3 p = tri.v0 * b0 + tri.v1 * b1 + tri.v2 * b2;
    n = tri.geo_n;
    pdf = tri.area > 0.f ? 1.f / tri.area : 0.f;
    return p;
}

PT_HD PT_INLINE int sample_light_index(const TraceScene& sc, float u) {
    if (sc.light_count <= 0) return -1;
    // Uniform over lights (area-weighted via prefix could be added; uniform is unbiased with 1/n).
    int i = mini(sc.light_count - 1, (int)(u * sc.light_count));
    return i;
}

PT_HD PT_INLINE PathResult trace_path(const TraceScene& sc, const Camera& cam, int x, int y, int sample,
                                     const RenderParams& params) {
    PathResult out{};
    out.radiance = Vec3(0.f);
    out.albedo = Vec3(0.f);
    out.normal = Vec3(0.f);
    out.depth = 0.f;

    Rng rng = make_pixel_rng(x, y, sample + params.sample_offset, params.frame);
    Ray ray = camera_ray(cam, x, y, rng);

    Vec3 throughput(1.f);
    Vec3 L(0.f);
    bool last_specular = true;
    float bsdf_pdf_prev = 0.f;
    Vec3 prev_p(0.f);
    Vec3 prev_n(0.f, 1.f, 0.f);

    for (int depth = 0; depth < params.max_depth; ++depth) {
        Hit hit;
        bool found = bvh_intersect(sc.geom, ray, hit, false);
        if (!found) {
            Vec3 env_l = sky_radiance(sc.env, ray.d);
            float w = 1.f;
            if (params.mis && params.nee && !last_specular && depth > 0) {
                float pdf_e = env_pdf(sc.env, ray.d);
                w = power_heuristic(bsdf_pdf_prev, pdf_e);
            }
            L += throughput * env_l * w;
            if (depth == 0) {
                out.albedo = Vec3(0.f);
                out.normal = -ray.d;
                out.depth = 0.f;
            }
            break;
        }

        const Triangle& tri = sc.geom.triangles[hit.tri_id];
        const Material& mat = sc.materials[tri.material_id];
        Vec3 wo = -ray.d;

        if (depth == 0) {
            out.albedo = albedo_of(mat);
            out.normal = hit.ns;
            out.depth = hit.t;
        }

        // Emission from hit
        if (mat.type == MAT_EMISSIVE || max_component(mat.emission) > 0.f) {
            Vec3 emit = mat.emission;
            bool front = hit.front_face;
            if (front || mat.type == MAT_EMISSIVE) {
                float w = 1.f;
                if (params.mis && params.nee && !last_specular && depth > 0 && tri.light_id >= 0) {
                    float dist2 = hit.t * hit.t;
                    float cos_l = absf(dot(tri.geo_n, -ray.d));
                    float pdf_light = 0.f;
                    if (cos_l > 1e-6f && tri.area > 0.f && sc.light_count > 0) {
                        pdf_light = (dist2 / (cos_l * tri.area)) / (float)sc.light_count;
                    }
                    w = power_heuristic(bsdf_pdf_prev, pdf_light);
                }
                if (front) L += throughput * emit * w;
            }
            // Emissive surfaces terminate the path (area lights).
            if (mat.type == MAT_EMISSIVE) break;
        }

        if (is_black(throughput)) break;

        // Next-event estimation: area lights
        if (params.nee && sc.light_count > 0 && !is_delta_material(mat)) {
            int li = sample_light_index(sc, rng.next());
            const Light& light = sc.lights[li];
            const Triangle& ltri = sc.geom.triangles[light.tri_id];
            float pdf_a = 0.f;
            Vec3 ln;
            Vec3 lp = sample_triangle(ltri, rng.next(), rng.next(), pdf_a, ln);
            Vec3 to_l = lp - hit.p;
            float dist2 = length2(to_l);
            float dist = sqrtf(dist2);
            Vec3 wi = to_l / dist;
            float cos_s = dot(hit.ns, wi);
            float cos_l = absf(dot(ltri.geo_n, -wi));
            if (cos_s > 1e-5f && cos_l > 1e-5f && pdf_a > 0.f) {
                if (!occluded(sc.geom, hit.p, hit.ng, lp)) {
                    float pdf_light = (dist2 / (cos_l * ltri.area)) * (1.f / (float)sc.light_count);
                    // convert area pdf: pdf_solid = pdf_a * dist2 / cos_l, times 1/n
                    Vec3 f = eval_bsdf(mat, hit.ns, wo, wi);
                    float pdf_bsdf = bsdf_pdf(mat, hit.ns, wo, wi);
                    float w = 1.f;
                    if (params.mis) w = power_heuristic(pdf_light, pdf_bsdf);
                    L += throughput * f * light.emission * (cos_s * w / maxf(pdf_light, 1e-12f));
                }
            }
        }

        // Next-event estimation: environment
        if (params.nee && sc.env.intensity > 0.f && !is_delta_material(mat)) {
            Vec3 wi;
            float pdf_e = 0.f;
            Vec3 env_l = sample_env(sc.env, rng, wi, pdf_e);
            float cos_s = dot(hit.ns, wi);
            if (cos_s > 1e-5f && pdf_e > 0.f && max_component(env_l) > 0.f) {
                Vec3 far = hit.p + wi * 1e4f;
                if (!occluded(sc.geom, hit.p, hit.ng, far)) {
                    Vec3 f = eval_bsdf(mat, hit.ns, wo, wi);
                    float pdf_bsdf = bsdf_pdf(mat, hit.ns, wo, wi);
                    float w = params.mis ? power_heuristic(pdf_e, pdf_bsdf) : 1.f;
                    L += throughput * f * env_l * (cos_s * w / pdf_e);
                }
            }
        }

        BSDFSample bs = sample_bsdf(mat, hit.ns, hit.ng, wo, rng);
        if (bs.pdf <= 0.f || is_black(bs.f)) break;

        float cos_i = absf(dot(bs.wi, hit.ns));
        if (bs.transmitted) cos_i = absf(dot(bs.wi, hit.ng));
        throughput *= bs.f * (cos_i / bs.pdf);
        if (!is_finite3(throughput)) break;

        last_specular = bs.specular;
        bsdf_pdf_prev = bs.specular ? 0.f : bs.pdf;
        prev_p = hit.p;
        prev_n = hit.ng;

        Vec3 origin = hit.p + (bs.transmitted ? -hit.ng : hit.ng) * 1e-4f;
        ray = Ray(origin, normalize(bs.wi));
        ray.tmin = 1e-4f;
        ray.tmax = kInf;

        if (depth + 1 >= params.rr_start) {
            float q = saturate(max_component(throughput));
            q = maxf(q, 0.05f);
            if (rng.next() > q) break;
            throughput /= q;
        }
    }

    (void)prev_p;
    (void)prev_n;
    if (!is_finite3(L)) L = Vec3(0.f);
    // Firefly clamp for stability at low spp (applied equally on CPU and CUDA).
    float lum = luminance(L);
    if (lum > 50.f) L *= 50.f / lum;
    out.radiance = L;
    return out;
}

}  // namespace pt
