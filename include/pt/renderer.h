#pragma once

#include "pt/host_scene.h"
#include "pt/image_io.h"

#include <string>

namespace pt {

struct RenderOutput {
    Image beauty;
    Image albedo;
    Image normal;
    Image depth;
    double seconds = 0.0;
};

RenderOutput render_cpu(const HostScene& scene, const RenderParams& params, int threads);

#ifdef PT_HAS_CUDA
RenderOutput render_cuda(const HostScene& scene, const RenderParams& params);
#endif

bool write_render_outputs(const std::string& prefix, const RenderOutput& out, float exposure);

}  // namespace pt
