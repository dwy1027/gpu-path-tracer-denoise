#pragma once

#include "pt/math.h"
#include "pt/rng.h"

namespace pt {

struct Camera {
    Vec3 origin;
    Vec3 lower_left;
    Vec3 horizontal;
    Vec3 vertical;
    Vec3 u, v, w;
    float lens_radius;
    int width;
    int height;
};

PT_HD PT_INLINE Camera make_camera(const Vec3& lookfrom, const Vec3& lookat, const Vec3& vup, float vfov_deg,
                                  int width, int height, float aperture, float focus_dist) {
    Camera c;
    c.width = width;
    c.height = height;
    c.lens_radius = aperture * 0.5f;
    float theta = vfov_deg * kPi / 180.f;
    float h = tanf(theta * 0.5f);
    float aspect = (float)width / (float)height;
    float viewport_h = 2.f * h;
    float viewport_w = aspect * viewport_h;
    c.w = normalize(lookfrom - lookat);
    c.u = normalize(cross(vup, c.w));
    c.v = cross(c.w, c.u);
    c.origin = lookfrom;
    c.horizontal = c.u * (viewport_w * focus_dist);
    c.vertical = c.v * (viewport_h * focus_dist);
    c.lower_left = c.origin - c.horizontal * 0.5f - c.vertical * 0.5f - c.w * focus_dist;
    return c;
}

PT_HD PT_INLINE Vec3 sample_disk(Rng& rng) {
    while (true) {
        Vec3 p(rng.next() * 2.f - 1.f, rng.next() * 2.f - 1.f, 0.f);
        if (length2(p) < 1.f) return p;
    }
}

PT_HD PT_INLINE Ray camera_ray(const Camera& cam, int x, int y, Rng& rng) {
    float jx = rng.next();
    float jy = rng.next();
    float s = (x + jx) / (float)cam.width;
    float t = (y + jy) / (float)cam.height;
    // Image y grows downward.
    t = 1.f - t;
    Vec3 target = cam.lower_left + cam.horizontal * s + cam.vertical * t;
    Vec3 origin = cam.origin;
    if (cam.lens_radius > 0.f) {
        Vec3 rd = sample_disk(rng) * cam.lens_radius;
        origin = cam.origin + cam.u * rd.x + cam.v * rd.y;
    }
    Ray r(origin, normalize(target - origin));
    r.tmin = 1e-4f;
    r.tmax = kInf;
    return r;
}

}  // namespace pt
