#pragma once

#include "pt/math.h"
#include "pt/rng.h"

namespace pt {

enum MaterialType : int {
    MAT_LAMBERT = 0,
    MAT_GGX = 1,
    MAT_DIELECTRIC = 2,
    MAT_DISNEY = 3,
    MAT_EMISSIVE = 4
};

struct Material {
    int type;
    Vec3 base_color;
    Vec3 emission;
    float metallic;
    float roughness;
    float ior;
    float transmission;
    float specular;
};

PT_HD PT_INLINE Material make_lambert(const Vec3& c) {
    Material m{};
    m.type = MAT_LAMBERT;
    m.base_color = c;
    m.roughness = 1.f;
    m.ior = 1.5f;
    m.specular = 0.5f;
    return m;
}

PT_HD PT_INLINE Vec3 reflect_dir(const Vec3& wo, const Vec3& n) {
    return normalize(n * (2.f * dot(wo, n)) - wo);
}

PT_HD PT_INLINE float schlick_fresnel_f(float cos_theta, float f0) {
    float m = saturate(1.f - cos_theta);
    float m2 = m * m;
    return f0 + (1.f - f0) * m2 * m2 * m;
}

PT_HD PT_INLINE Vec3 schlick_fresnel(float cos_theta, const Vec3& f0) {
    float m = saturate(1.f - cos_theta);
    float m2 = m * m;
    float f = m2 * m2 * m;
    return f0 + (Vec3(1.f) - f0) * f;
}

PT_HD PT_INLINE float dielectric_fresnel(float cos_i, float eta_i, float eta_t) {
    cos_i = clampf(cos_i, -1.f, 1.f);
    bool entering = cos_i > 0.f;
    if (!entering) {
        float tmp = eta_i;
        eta_i = eta_t;
        eta_t = tmp;
        cos_i = absf(cos_i);
    }
    float sin_i = sqrtf(maxf(0.f, 1.f - cos_i * cos_i));
    float sin_t = eta_i / eta_t * sin_i;
    if (sin_t >= 1.f) return 1.f;
    float cos_t = sqrtf(maxf(0.f, 1.f - sin_t * sin_t));
    float r_par = ((eta_t * cos_i) - (eta_i * cos_t)) / ((eta_t * cos_i) + (eta_i * cos_t));
    float r_perp = ((eta_i * cos_i) - (eta_t * cos_t)) / ((eta_i * cos_i) + (eta_t * cos_t));
    return 0.5f * (r_par * r_par + r_perp * r_perp);
}

PT_HD PT_INLINE float ggx_d(float n_dot_h, float alpha) {
    float a2 = alpha * alpha;
    float d = n_dot_h * n_dot_h * (a2 - 1.f) + 1.f;
    return a2 / (kPi * d * d + 1e-12f);
}

PT_HD PT_INLINE float ggx_g1(float n_dot_v, float alpha) {
    float a2 = alpha * alpha;
    float n2 = n_dot_v * n_dot_v;
    return 2.f * absf(n_dot_v) / (absf(n_dot_v) + sqrtf(a2 + (1.f - a2) * n2) + 1e-8f);
}

PT_HD PT_INLINE float ggx_g(float n_dot_v, float n_dot_l, float alpha) {
    return ggx_g1(n_dot_v, alpha) * ggx_g1(n_dot_l, alpha);
}

PT_HD PT_INLINE float roughness_to_alpha(float roughness) {
    float r = maxf(roughness, 0.02f);
    return r * r;
}

PT_HD PT_INLINE Vec3 sample_ggx_vndf(const Vec3& wo, float alpha, float u1, float u2) {
    Vec3 vh = normalize(Vec3(alpha * wo.x, alpha * wo.y, wo.z));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    Vec3 t1 = lensq > 0.f ? Vec3(-vh.y, vh.x, 0.f) / sqrtf(lensq) : Vec3(1.f, 0.f, 0.f);
    Vec3 t2 = cross(vh, t1);
    float r = sqrtf(u1);
    float phi = 2.f * kPi * u2;
    float t1r = r * cosf(phi);
    float t2r = r * sinf(phi);
    float s = 0.5f * (1.f + vh.z);
    t2r = (1.f - s) * sqrtf(maxf(0.f, 1.f - t1r * t1r)) + s * t2r;
    Vec3 nh = t1 * t1r + t2 * t2r + vh * sqrtf(maxf(0.f, 1.f - t1r * t1r - t2r * t2r));
    return normalize(Vec3(alpha * nh.x, alpha * nh.y, maxf(0.f, nh.z)));
}

PT_HD PT_INLINE float ggx_vndf_pdf(const Vec3& wo, const Vec3& h, float alpha) {
    float n_dot_v = maxf(wo.z, 1e-6f);
    float d = ggx_d(maxf(h.z, 0.f), alpha);
    float g1 = ggx_g1(n_dot_v, alpha);
    float v_dot_h = maxf(dot(wo, h), 0.f);
    return d * g1 * v_dot_h / n_dot_v;
}

struct BSDFSample {
    Vec3 wi;
    Vec3 f;
    float pdf;
    bool specular;
    bool transmitted;
};

PT_HD PT_INLINE bool is_delta_material(const Material& m) {
    if (m.type == MAT_DIELECTRIC && m.roughness < 0.03f) return true;
    if ((m.type == MAT_GGX || (m.type == MAT_DISNEY && m.metallic > 0.99f)) && m.roughness < 0.03f)
        return true;
    return false;
}

PT_HD PT_INLINE Vec3 disney_f0(const Material& m) {
    Vec3 dielectric = Vec3(0.08f * m.specular);
    return lerp(dielectric, m.base_color, m.metallic);
}

PT_HD PT_INLINE Vec3 eval_bsdf(const Material& m, const Vec3& ns, const Vec3& wo_w, const Vec3& wi_w) {
    Vec3 t, b;
    orthonormal_basis(ns, t, b);
    Vec3 wo = world_to_local(wo_w, ns, t, b);
    Vec3 wi = world_to_local(wi_w, ns, t, b);
    if (wo.z <= 0.f) return Vec3(0.f);
    if (m.type == MAT_EMISSIVE) return Vec3(0.f);

    if (m.type == MAT_LAMBERT) {
        if (wi.z <= 0.f) return Vec3(0.f);
        return m.base_color * kInvPi;
    }

    if (m.type == MAT_DIELECTRIC) {
        if (wi.z <= 0.f) return Vec3(0.f);
        float alpha = roughness_to_alpha(m.roughness);
        Vec3 h = normalize(wo + wi);
        float n_dot_v = maxf(wo.z, 1e-6f);
        float n_dot_l = maxf(wi.z, 1e-6f);
        float d = ggx_d(maxf(h.z, 0.f), alpha);
        float g = ggx_g(n_dot_v, n_dot_l, alpha);
        float f = dielectric_fresnel(dot(wo, h), 1.f, m.ior);
        return Vec3(d * g * f / (4.f * n_dot_v * n_dot_l));
    }

    float alpha = roughness_to_alpha(m.roughness);
    Vec3 f0 = (m.type == MAT_GGX) ? m.base_color : disney_f0(m);
    float metallic = (m.type == MAT_GGX) ? 1.f : m.metallic;

    Vec3 result(0.f);
    if (wi.z > 0.f) {
        Vec3 h = normalize(wo + wi);
        float n_dot_v = maxf(wo.z, 1e-6f);
        float n_dot_l = maxf(wi.z, 1e-6f);
        float v_dot_h = maxf(dot(wo, h), 0.f);
        float d = ggx_d(maxf(h.z, 0.f), alpha);
        float g = ggx_g(n_dot_v, n_dot_l, alpha);
        Vec3 f = schlick_fresnel(v_dot_h, f0);
        Vec3 spec = f * (d * g / (4.f * n_dot_v * n_dot_l));
        Vec3 diff = m.base_color * kInvPi * (1.f - metallic);
        result = diff * (Vec3(1.f) - f) + spec;
    }
    return result;
}

PT_HD PT_INLINE float bsdf_pdf(const Material& m, const Vec3& ns, const Vec3& wo_w, const Vec3& wi_w) {
    if (is_delta_material(m)) return 0.f;
    Vec3 t, b;
    orthonormal_basis(ns, t, b);
    Vec3 wo = world_to_local(wo_w, ns, t, b);
    Vec3 wi = world_to_local(wi_w, ns, t, b);
    if (wo.z <= 0.f) return 0.f;

    if (m.type == MAT_LAMBERT) return cosine_hemisphere_pdf(wi.z);

    if (m.type == MAT_DIELECTRIC) {
        if (wi.z <= 0.f) return 0.f;
        float alpha = roughness_to_alpha(m.roughness);
        Vec3 h = normalize(wo + wi);
        float pdf_h = ggx_vndf_pdf(wo, h, alpha);
        float v_dot_h = maxf(dot(wo, h), 1e-6f);
        float f = dielectric_fresnel(dot(wo, h), 1.f, m.ior);
        return f * pdf_h / (4.f * v_dot_h);
    }

    float metallic = (m.type == MAT_GGX) ? 1.f : m.metallic;
    float spec_prob = (m.type == MAT_GGX) ? 1.f : clampf(0.5f + 0.5f * metallic, 0.1f, 0.95f);
    float pdf = 0.f;
    if (wi.z > 0.f) {
        float alpha = roughness_to_alpha(m.roughness);
        Vec3 h = normalize(wo + wi);
        float pdf_h = ggx_vndf_pdf(wo, h, alpha);
        float v_dot_h = maxf(dot(wo, h), 1e-6f);
        float pdf_spec = pdf_h / (4.f * v_dot_h);
        float pdf_diff = cosine_hemisphere_pdf(wi.z);
        pdf = spec_prob * pdf_spec + (1.f - spec_prob) * pdf_diff;
    }
    return pdf;
}

PT_HD PT_INLINE bool refract_dir(const Vec3& wo, const Vec3& n, float eta, Vec3& wt) {
    // wo points away from the surface (toward the viewer). Incident direction is -wo.
    float cos_theta_i = dot(n, wo);
    float sin2_theta_i = maxf(0.f, 1.f - cos_theta_i * cos_theta_i);
    float sin2_theta_t = eta * eta * sin2_theta_i;
    if (sin2_theta_t >= 1.f) return false;
    float cos_theta_t = sqrtf(1.f - sin2_theta_t);
    wt = -wo * eta + n * (eta * cos_theta_i - cos_theta_t);
    wt = normalize(wt);
    return true;
}

PT_HD PT_INLINE BSDFSample sample_bsdf(const Material& m, const Vec3& ns_in, const Vec3& ng_in,
                                      const Vec3& wo_w, Rng& rng) {
    BSDFSample s{};
    s.pdf = 0.f;
    s.f = Vec3(0.f);
    s.specular = false;
    s.transmitted = false;
    if (m.type == MAT_EMISSIVE) return s;

    Vec3 ns = ns_in;
    Vec3 ng = ng_in;
    if (dot(wo_w, ns) < 0.f) ns = -ns;
    if (dot(wo_w, ng) < 0.f) ng = -ng;

    Vec3 t, b;
    orthonormal_basis(ns, t, b);
    Vec3 wo = world_to_local(wo_w, ns, t, b);
    wo.z = maxf(wo.z, 1e-4f);

    if (m.type == MAT_LAMBERT) {
        Vec3 wi = sample_cosine_hemisphere(rng.next(), rng.next());
        s.wi = local_to_world(wi, ns, t, b);
        s.f = m.base_color * kInvPi;
        s.pdf = cosine_hemisphere_pdf(wi.z);
        return s;
    }

    if (m.type == MAT_DIELECTRIC) {
        bool entering = dot(wo_w, ng_in) > 0.f;
        Vec3 n = entering ? ns_in : -ns_in;
        if (dot(n, wo_w) < 0.f) n = -n;
        float eta_i = entering ? 1.f : m.ior;
        float eta_t = entering ? m.ior : 1.f;
        float cos_i = saturate(dot(wo_w, n));
        float f = dielectric_fresnel(cos_i, eta_i, eta_t);
        bool smooth = m.roughness < 0.03f;

        if (rng.next() < f) {
            if (smooth) {
                s.wi = reflect_dir(wo_w, n);
                s.specular = true;
                s.f = Vec3(f) / maxf(absf(dot(s.wi, n)), 1e-4f);
                s.pdf = f;
                return s;
            }
            orthonormal_basis(n, t, b);
            Vec3 wo_l = world_to_local(wo_w, n, t, b);
            wo_l.z = maxf(wo_l.z, 1e-4f);
            float alpha = roughness_to_alpha(m.roughness);
            Vec3 h = sample_ggx_vndf(wo_l, alpha, rng.next(), rng.next());
            Vec3 wi_l = normalize(h * (2.f * dot(wo_l, h)) - wo_l);
            if (wi_l.z <= 0.f) return s;
            s.wi = local_to_world(wi_l, n, t, b);
            s.f = eval_bsdf(m, n, wo_w, s.wi);
            s.pdf = maxf(bsdf_pdf(m, n, wo_w, s.wi), 1e-8f);
            return s;
        }

        Vec3 wt;
        float eta = eta_i / eta_t;
        if (!refract_dir(wo_w, n, eta, wt)) {
            s.wi = reflect_dir(wo_w, n);
            s.specular = true;
            s.f = Vec3(1.f) / maxf(absf(dot(s.wi, n)), 1e-4f);
            s.pdf = 1.f;
            return s;
        }
        s.wi = wt;
        s.transmitted = true;
        s.specular = smooth;
        float scale = (eta_i * eta_i) / (eta_t * eta_t);
        s.f = Vec3((1.f - f) * scale) / maxf(absf(dot(s.wi, n)), 1e-4f);
        s.pdf = 1.f - f;
        return s;
    }

    float metallic = (m.type == MAT_GGX) ? 1.f : m.metallic;
    float spec_prob = (m.type == MAT_GGX) ? 1.f : clampf(0.5f + 0.5f * metallic, 0.1f, 0.95f);
    bool smooth = m.roughness < 0.03f && metallic > 0.5f;

    if (smooth) {
        s.wi = reflect_dir(wo_w, ns);
        Vec3 f0 = (m.type == MAT_GGX) ? m.base_color : disney_f0(m);
        float cos_o = maxf(dot(wo_w, ns), 1e-4f);
        s.f = schlick_fresnel(cos_o, f0) / cos_o;
        s.pdf = 1.f;
        s.specular = true;
        return s;
    }

    Vec3 wi_l;
    if (rng.next() < spec_prob) {
        float alpha = roughness_to_alpha(m.roughness);
        Vec3 h = sample_ggx_vndf(wo, alpha, rng.next(), rng.next());
        wi_l = normalize(h * (2.f * dot(wo, h)) - wo);
        if (wi_l.z <= 0.f) return s;
    } else {
        wi_l = sample_cosine_hemisphere(rng.next(), rng.next());
    }
    s.wi = local_to_world(wi_l, ns, t, b);
    s.f = eval_bsdf(m, ns, wo_w, s.wi);
    s.pdf = bsdf_pdf(m, ns, wo_w, s.wi);
    return s;
}

PT_HD PT_INLINE Vec3 albedo_of(const Material& m) {
    if (m.type == MAT_EMISSIVE) return Vec3(0.f);
    if (m.type == MAT_DIELECTRIC) return Vec3(1.f);
    return m.base_color;
}

}  // namespace pt
