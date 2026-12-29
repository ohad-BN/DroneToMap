#pragma once

#include "render/renderer.h"

#include <cstdint>

namespace d2m {

struct UpdateSettings {
    float lr_mean, lr_quaternion, lr_scale, lr_opacity, lr_sh0, lr_sh_rest;
    float opacity_reg;     // weight of mean(opacity)
    float scale_reg;       // weight of mean(scale)
    float big_scale_reg;   // weight of mean(relu(scale - 0.25))
    float aniso_reg;       // weight of mean(relu(largest / smallest scale - 10))
    float noise;           // position noise, in units of the covariance; 0 to disable
    uint32_t seed;
    int step;              // 1 for the first update
    int sh_degree;
    bool visible_only;     // leave splats outside the view alone: no momentum, regularisers or noise
    bool track_support;    // count this view towards the splats it draws
    float support_pixels;  // blending weight that makes a view count
    bool total_error;      // score a splat by all the error under it, not by the mean per pixel
};

// Splat parameters with their Adam state, in device memory. Rows [0, count) are live.
struct SplatStore {
    explicit SplatStore(int capacity);

    int capacity;
    int count = 0;
    DeviceBuffer<float> geometry, geometry_m, geometry_v;  // [capacity, kGeometry]
    DeviceBuffer<float> colour, colour_m, colour_v;        // [capacity, kColour]
    DeviceBuffer<int> colour_step;                         // update each colour row was last brought up to
    DeviceBuffer<float> score;                             // densification score since the last refinement
    DeviceBuffer<float> score_weight;
    DeviceBuffer<uint16_t> support;                        // views counted by track_support
    DeviceBuffer<float> support_peak;

    SplatParams params() const { return {geometry.get(), colour.get(), count}; }
    size_t memory_bytes() const;
};

// Backpropagates the rasterizer's sums to the splats and applies one Adam step.
//
// Geometry and opacity are updated for every splat: Adam's momentum keeps moving splats that are out of view,
// and the regularisers act on all of them. Colour is 80% of the memory traffic but cannot affect which splats
// are visible, so an unseen splat's colour is left alone and its missed momentum steps, a geometric series, are
// added in one go when it is next drawn (or by flush_colour).
void update_splats(const Renderer& renderer, SplatStore& splats, const Camera& cam, const UpdateSettings& settings,
                   bool with_error, float* d_pose);

void flush_colour(SplatStore& splats, const UpdateSettings& settings);

}  // namespace d2m
