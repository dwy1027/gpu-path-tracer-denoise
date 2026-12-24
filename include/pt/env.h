#pragma once

#include "pt/math.h"
#include "pt/rng.h"

namespace pt {

struct EnvLight {
    int mode;  // 0 = constant, 1 = sky, 2 = latlong (CPU-baked RGB)
    Vec3 color;
    Vec3 sun_dir;
    Vec3 sun_color;
    float sun_cos;  // cosine of sun angular radius
    const float* pixels;  // width * height * 3, linear RGB
    int width;
    int height;
    float intensity;
};

PT_HD PT_INLINE Vec3 sky_radiance(const EnvLight& env, const Vec3& dir) {
    Vec3 d = normalize(dir);
    if (env.mode == 0) return env.color * env.intensity;

    if (env.mode == 2 && env.pixels && env.width > 0 && env.height > 0) {
        float u = atan2f(d.z, d.x) * kInv2Pi + 0.5f;
        float v = acosf(clampf(d.y, -1.f, 1.f)) * kInvPi;
        u = u - floorf(u);
        int x = mini(env.width - 1, maxi(0, (int)(u * env.width)));
        int y = mini(env.height - 1, maxi(0, (int)(v * env.height)));
        int idx = (y * env.width + x) * 3;
        return Vec3(env.pixels[idx], env.pixels[idx + 1], env.pixels[idx + 2]) * env.intensity;
    }

    float t = saturate(0.5f * (d.y + 1.f));
    Vec3 zenith(0.15f, 0.28f, 0.65f);
    Vec3 horizon(0.70f, 0.78f, 0.90f);
    Vec3 ground(0.18f, 0.16f, 0.14f);
    Vec3 col = d.y >= 0.f ? lerp(horizon, zenith, powf(t, 0.6f)) : lerp(horizon, ground, saturate(-d.y * 2.f));
    float sun = dot(d, normalize(env.sun_dir));
    if (sun > env.sun_cos) col += env.sun_color;
    return col * env.intensity;
}

PT_HD PT_INLINE float env_pdf(const EnvLight& env, const Vec3& dir) {
    (void)env;
    (void)dir;
    return kInv4Pi;  // uniform sphere sampling
}

PT_HD PT_INLINE Vec3 sample_env(const EnvLight& env, Rng& rng, Vec3& wi, float& pdf) {
    wi = sample_uniform_sphere(rng.next(), rng.next());
    pdf = kInv4Pi;
    return sky_radiance(env, wi);
}

}  // namespace pt
