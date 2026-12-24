#pragma once

#include "pt/hd.h"
#include "pt/math.h"

#include <cstdint>

namespace pt {

// PCG32 (O'Neill). Same algorithm on CPU and CUDA.
struct Rng {
    uint64_t state;
    uint64_t inc;

    PT_HD PT_INLINE Rng() : state(0x853c49e6748fea9bULL), inc(0xda3e39cb94b95bdbULL) {}

    PT_HD PT_INLINE void seed(uint64_t initstate, uint64_t initseq) {
        state = 0U;
        inc = (initseq << 1u) | 1u;
        next_u32();
        state += initstate;
        next_u32();
    }

    PT_HD PT_INLINE uint32_t next_u32() {
        uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((~rot + 1u) & 31u));
    }

    // Uniform in [0, 1).
    PT_HD PT_INLINE float next() {
        return (next_u32() >> 8) * (1.f / 16777216.f);
    }
};

PT_HD PT_INLINE Rng make_pixel_rng(int x, int y, int sample, int frame) {
    Rng rng;
    uint64_t s = (uint64_t)(uint32_t)x * 0x9e3779b97f4a7c15ULL;
    s ^= (uint64_t)(uint32_t)y * 0xbf58476d1ce4e5b9ULL;
    s ^= (uint64_t)(uint32_t)sample * 0x94d049bb133111ebULL;
    s ^= (uint64_t)(uint32_t)frame * 0x2545f4914f6cdd1dULL;
    rng.seed(s, 0xda3e39cb94b95bdbULL ^ s);
    return rng;
}

}  // namespace pt
