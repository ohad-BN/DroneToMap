#pragma once

#include "core/buffer.h"
#include "render/splat_math.cuh"

#include <cstdint>

namespace d2m {

constexpr int kTileSize = 16;

struct SplatParams {
    const float* geometry;  // [count, kGeometry]
    const float* colour;    // [count, kColour]
    int count;
};

// Renders splats and differentiates the image. All per-splat work after culling runs on the visible
// splats in depth order ("rank"), so the rasterizer's reads stay close together in memory.
class Renderer {
public:
    // rgb [height, width, 3], alpha [height, width]. active_tiles: optional [tiles] uint8, zero to skip.
    void render(const SplatParams& splats, const Camera& cam, int sh_degree, const uint8_t* active_tiles,
                float* rgb, float* alpha);

    // d_rgb: dL/d(rgb); d_alpha: optional dL/d(alpha); error: optional [height, width] map that is averaged
    // over each splat's footprint into error_sums(). Uses the last render(), whose outputs must be unchanged.
    void backward(const float* rgb, const float* alpha, const float* d_rgb, const float* d_alpha, const float* error);

    int visible() const { return visible_; }
    int64_t intersections() const { return intersections_; }
    const int* ids() const { return ids_.get(); }            // [visible] rank -> splat
    const int* ranks() const { return ranks_.get(); }        // [count] splat -> rank, or -1
    const float4* colours() const { return colour_.get(); }  // [visible]
    const RasterSums* sums() const { return sums_.get(); }   // [visible]
    const float2* error_sums() const { return error_sums_.get(); }  // [visible] (sum w error, sum w)
    size_t memory_bytes() const;

private:
    void bin(const Camera& cam, const uint8_t* active_tiles);

    DeviceBuffer<float4> dense0_, dense1_;  // centre, opacity, depth | inverse covariance, sigma cutoff
    DeviceBuffer<int> ranks_, ids_, ids_alt_;
    DeviceBuffer<uint32_t> depth_keys_, depth_keys_alt_;
    DeviceBuffer<float4> splat0_, splat1_, colour_;
    DeviceBuffer<int> tile_offsets_;
    DeviceBuffer<int> bin_offsets_;
    DeviceBuffer<uint16_t> tile_keys_, tile_keys_alt_;
    DeviceBuffer<int> tile_ranks_, tile_ranks_alt_;
    DeviceBuffer<char> temp_;
    DeviceBuffer<int> counters_;
    DeviceBuffer<RasterSums> sums_;
    DeviceBuffer<float2> error_sums_;
    int* tile_ranks_sorted_ = nullptr;
    int visible_ = 0;
    int64_t intersections_ = 0;
    int width_ = 0, height_ = 0;
};

}  // namespace d2m
