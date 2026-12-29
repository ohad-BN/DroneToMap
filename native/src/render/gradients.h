#pragma once

#include "render/renderer.h"

namespace d2m {

// d_geometry [count, kGeometry], d_colour [count, kColour]; d_pose [6]: rotation about, then translation of,
// the camera frame (T' = exp(delta) T).
void write_gradients(const Renderer& renderer, const SplatParams& splats, const Camera& cam, int sh_degree,
                     float* d_geometry, float* d_colour, float* d_pose);

}  // namespace d2m
