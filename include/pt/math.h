#pragma once

#include "pt/hd.h"

#include <cmath>
#include <cstdint>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace pt {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 0.31830988618379067154f;
constexpr float kInv2Pi = 0.15915494309189533577f;
constexpr float kInv4Pi = 0.07957747154594766788f;
constexpr float kEps = 1e-6f;
constexpr float kInf = 1e30f;

PT_HD PT_INLINE float minf(float a, float b) { return a < b ? a : b; }
PT_HD PT_INLINE float maxf(float a, float b) { return a > b ? a : b; }
PT_HD PT_INLINE float clampf(float x, float a, float b) { return minf(maxf(x, a), b); }
PT_HD PT_INLINE float saturate(float x) { return clampf(x, 0.f, 1.f); }
PT_HD PT_INLINE float lerp(float a, float b, float t) { return a + (b - a) * t; }
PT_HD PT_INLINE float sqr(float x) { return x * x; }
PT_HD PT_INLINE int mini(int a, int b) { return a < b ? a : b; }
PT_HD PT_INLINE int maxi(int a, int b) { return a > b ? a : b; }

PT_HD PT_INLINE float absf(float x) { return x < 0.f ? -x : x; }

struct Vec2 {
    float x, y;
    PT_HD PT_INLINE Vec2() : x(0), y(0) {}
    PT_HD PT_INLINE Vec2(float v) : x(v), y(v) {}
    PT_HD PT_INLINE Vec2(float x_, float y_) : x(x_), y(y_) {}
};

struct Vec3 {
    float x, y, z;
    PT_HD PT_INLINE Vec3() : x(0), y(0), z(0) {}
    PT_HD PT_INLINE Vec3(float v) : x(v), y(v), z(v) {}
    PT_HD PT_INLINE Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    PT_HD PT_INLINE Vec3 operator-() const { return Vec3(-x, -y, -z); }
    PT_HD PT_INLINE Vec3 operator+(const Vec3& o) const { return Vec3(x + o.x, y + o.y, z + o.z); }
    PT_HD PT_INLINE Vec3 operator-(const Vec3& o) const { return Vec3(x - o.x, y - o.y, z - o.z); }
    PT_HD PT_INLINE Vec3 operator*(const Vec3& o) const { return Vec3(x * o.x, y * o.y, z * o.z); }
    PT_HD PT_INLINE Vec3 operator/(const Vec3& o) const { return Vec3(x / o.x, y / o.y, z / o.z); }
    PT_HD PT_INLINE Vec3 operator*(float s) const { return Vec3(x * s, y * s, z * s); }
    PT_HD PT_INLINE Vec3 operator/(float s) const { return Vec3(x / s, y / s, z / s); }
    PT_HD PT_INLINE Vec3& operator+=(const Vec3& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    PT_HD PT_INLINE Vec3& operator*=(float s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    PT_HD PT_INLINE Vec3& operator/=(float s) {
        x /= s;
        y /= s;
        z /= s;
        return *this;
    }
    PT_HD PT_INLINE Vec3& operator*=(const Vec3& o) {
        x *= o.x;
        y *= o.y;
        z *= o.z;
        return *this;
    }
    PT_HD PT_INLINE float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

PT_HD PT_INLINE Vec3 operator*(float s, const Vec3& v) { return v * s; }
PT_HD PT_INLINE float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
PT_HD PT_INLINE Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
PT_HD PT_INLINE float length2(const Vec3& v) { return dot(v, v); }
PT_HD PT_INLINE float length(const Vec3& v) { return sqrtf(length2(v)); }
PT_HD PT_INLINE Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return l > 0.f ? v / l : Vec3(0.f);
}
PT_HD PT_INLINE Vec3 minv(const Vec3& a, const Vec3& b) {
    return Vec3(minf(a.x, b.x), minf(a.y, b.y), minf(a.z, b.z));
}
PT_HD PT_INLINE Vec3 maxv(const Vec3& a, const Vec3& b) {
    return Vec3(maxf(a.x, b.x), maxf(a.y, b.y), maxf(a.z, b.z));
}
PT_HD PT_INLINE Vec3 absv(const Vec3& v) { return Vec3(absf(v.x), absf(v.y), absf(v.z)); }
PT_HD PT_INLINE float max_component(const Vec3& v) { return maxf(v.x, maxf(v.y, v.z)); }
PT_HD PT_INLINE float luminance(const Vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
PT_HD PT_INLINE bool is_black(const Vec3& c) { return c.x <= 0.f && c.y <= 0.f && c.z <= 0.f; }
PT_HD PT_INLINE bool finitef(float x) { return x == x && x <= kInf && x >= -kInf; }
PT_HD PT_INLINE bool is_finite3(const Vec3& c) {
    return finitef(c.x) && finitef(c.y) && finitef(c.z);
}
PT_HD PT_INLINE Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }
PT_HD PT_INLINE Vec3 faceforward(const Vec3& n, const Vec3& v) { return dot(n, v) < 0.f ? -n : n; }

PT_HD PT_INLINE void orthonormal_basis(const Vec3& n, Vec3& t, Vec3& b) {
    // Duff et al. 2017, "Building an Orthonormal Basis, Revisited"
    float sign = n.z >= 0.f ? 1.f : -1.f;
    float a = -1.f / (sign + n.z);
    float d = n.x * n.y * a;
    t = Vec3(1.f + sign * n.x * n.x * a, sign * d, -sign * n.x);
    b = Vec3(d, sign + n.y * n.y * a, -n.y);
}

PT_HD PT_INLINE Vec3 local_to_world(const Vec3& v, const Vec3& n, const Vec3& t, const Vec3& b) {
    return t * v.x + b * v.y + n * v.z;
}
PT_HD PT_INLINE Vec3 world_to_local(const Vec3& v, const Vec3& n, const Vec3& t, const Vec3& b) {
    return Vec3(dot(v, t), dot(v, b), dot(v, n));
}

PT_HD PT_INLINE float cosine_hemisphere_pdf(float cos_theta) {
    return cos_theta > 0.f ? cos_theta * kInvPi : 0.f;
}

PT_HD PT_INLINE Vec3 sample_cosine_hemisphere(float u1, float u2) {
    float r = sqrtf(u1);
    float phi = 2.f * kPi * u2;
    float x = r * cosf(phi);
    float y = r * sinf(phi);
    float z = sqrtf(maxf(0.f, 1.f - u1));
    return Vec3(x, y, z);
}

PT_HD PT_INLINE Vec3 sample_uniform_sphere(float u1, float u2) {
    float z = 1.f - 2.f * u1;
    float r = sqrtf(maxf(0.f, 1.f - z * z));
    float phi = 2.f * kPi * u2;
    return Vec3(r * cosf(phi), r * sinf(phi), z);
}

PT_HD PT_INLINE float power_heuristic(float pdf_a, float pdf_b) {
    float a2 = pdf_a * pdf_a;
    float b2 = pdf_b * pdf_b;
    float d = a2 + b2;
    return d > 0.f ? a2 / d : 0.f;
}

PT_HD PT_INLINE float balance_heuristic(float pdf_a, float pdf_b) {
    float d = pdf_a + pdf_b;
    return d > 0.f ? pdf_a / d : 0.f;
}

struct Ray {
    Vec3 o;
    Vec3 d;
    float tmin;
    float tmax;
    PT_HD PT_INLINE Ray() : tmin(1e-4f), tmax(kInf) {}
    PT_HD PT_INLINE Ray(const Vec3& o_, const Vec3& d_) : o(o_), d(d_), tmin(1e-4f), tmax(kInf) {}
    PT_HD PT_INLINE Vec3 at(float t) const { return o + d * t; }
};

struct AABB {
    Vec3 bmin;
    Vec3 bmax;
    PT_HD PT_INLINE AABB() : bmin(kInf), bmax(-kInf) {}
    PT_HD PT_INLINE AABB(const Vec3& mn, const Vec3& mx) : bmin(mn), bmax(mx) {}
    PT_HD PT_INLINE void expand(const Vec3& p) {
        bmin = minv(bmin, p);
        bmax = maxv(bmax, p);
    }
    PT_HD PT_INLINE void expand(const AABB& o) {
        bmin = minv(bmin, o.bmin);
        bmax = maxv(bmax, o.bmax);
    }
    PT_HD PT_INLINE Vec3 centroid() const { return (bmin + bmax) * 0.5f; }
    PT_HD PT_INLINE Vec3 extent() const { return bmax - bmin; }
    PT_HD PT_INLINE float surface_area() const {
        Vec3 e = extent();
        return 2.f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
    PT_HD PT_INLINE int max_axis() const {
        Vec3 e = extent();
        if (e.x > e.y && e.x > e.z) return 0;
        return e.y > e.z ? 1 : 2;
    }
};

// Slab test. Returns true on hit; tmin/tmax updated to the overlap interval.
PT_HD PT_INLINE bool aabb_hit(const AABB& box, const Ray& ray, float tmin, float tmax) {
    for (int i = 0; i < 3; ++i) {
        float inv = 1.f / (absf(ray.d[i]) > 1e-12f ? ray.d[i] : (ray.d[i] < 0.f ? -1e-12f : 1e-12f));
        float t0 = (box.bmin[i] - ray.o[i]) * inv;
        float t1 = (box.bmax[i] - ray.o[i]) * inv;
        if (inv < 0.f) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        tmin = t0 > tmin ? t0 : tmin;
        tmax = t1 < tmax ? t1 : tmax;
        if (tmax < tmin) return false;
    }
    return true;
}

}  // namespace pt
