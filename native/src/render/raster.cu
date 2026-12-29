// Front-to-back alpha blending of the tile lists, and its gradient.
//
// Both passes walk each pixel's splats from near to far and stop at the same place. The gradient needs the
// colour behind a splat, which is the finished pixel minus everything blended so far, so no per-pixel record
// of the forward pass is required and the transmittance never has to be recovered by division.
#include "render/renderer.h"

namespace d2m {
namespace {

constexpr int kTileThreads = kTileSize * kTileSize;
constexpr int kLanes = 32;
constexpr int kWarps = kTileThreads / kLanes;
constexpr int kForwardBatch = 256;
constexpr int kBackwardBatch = 64;

// Each warp owns an 8 x 4 patch, so its lanes agree more often on which splats matter.
__device__ int2 tile_pixel(int thread) {
    const int warp = thread / kLanes, lane = thread % kLanes;
    return make_int2((warp & 1) * 8 + (lane & 7), (warp >> 1) * 4 + (lane >> 3));
}

__global__ void raster_forward(
    const float4* splat0, const float4* splat1, const float4* colour, const int* offsets, const int* ranks,
    int width, int height, float* rgb, float* alpha) {
    __shared__ float4 geo0[kForwardBatch];
    __shared__ float3 geo1[kForwardBatch];
    __shared__ float3 col[kForwardBatch];
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int2 local = tile_pixel(threadIdx.x);
    const int px = blockIdx.x * kTileSize + local.x, py = blockIdx.y * kTileSize + local.y;
    const bool inside = px < width && py < height;
    const float cx = px + 0.5f, cy = py + 0.5f;
    const int begin = offsets[tile], end = offsets[tile + 1];

    float t = 1.0f, r = 0.0f, g = 0.0f, b = 0.0f;
    bool done = !inside;
    for (int start = begin; start < end; start += kForwardBatch) {
        if (start != begin && __syncthreads_and(done)) break;
        const int mine = start + threadIdx.x;
        if (mine < end) {
            const int k = ranks[mine];
            const float4 s1 = splat1[k], c = colour[k];
            geo0[threadIdx.x] = splat0[k];
            geo1[threadIdx.x] = make_float3(s1.x, s1.y, s1.z);
            col[threadIdx.x] = make_float3(c.x, c.y, c.z);
        }
        __syncthreads();
        const int n = min(kForwardBatch, end - start);
        for (int i = 0; i < n && !done; ++i) {
            const float4 s0 = geo0[i];
            const float3 s1 = geo1[i];
            const float dx = s0.x - cx, dy = s0.y - cy;
            const float sigma = 0.5f * (s1.x * dx * dx + s1.z * dy * dy) + s1.y * dx * dy;
            const float a = fminf(s0.z * __expf(-sigma), kMaxAlpha);
            if (a < kMinAlpha) continue;
            const float next = t * (1.0f - a);
            if (next <= kMinTransmittance) {
                done = true;
                break;
            }
            const float w = a * t;
            const float3 c = col[i];
            r += w * c.x;
            g += w * c.y;
            b += w * c.z;
            t = next;
        }
        __syncthreads();
    }
    if (inside) {
        const size_t p = static_cast<size_t>(py) * width + px;
        rgb[3 * p] = r;
        rgb[3 * p + 1] = g;
        rgb[3 * p + 2] = b;
        alpha[p] = 1.0f - t;
    }
}

__device__ float warp_sum(float v) {
    for (int shift = 16; shift > 0; shift >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, shift);
    return v;
}

// Sums eight values over the warp. Partners swap halves of what they hold, so three exchanges leave each
// lane with one value over eight lanes; two more finish it. Returns value number sum_slot(lane).
__device__ float warp_sum8(const float v[8], int lane) {
    float a[4], b[2];
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
    for (int k = 0; k < 4; ++k) {
        const float got = __shfl_xor_sync(0xFFFFFFFFu, h16 ? v[k] : v[k + 4], 16);
        a[k] = (h16 ? v[k + 4] : v[k]) + got;
    }
    for (int k = 0; k < 2; ++k) {
        const float got = __shfl_xor_sync(0xFFFFFFFFu, h8 ? a[k] : a[k + 2], 8);
        b[k] = (h8 ? a[k + 2] : a[k]) + got;
    }
    const float got = __shfl_xor_sync(0xFFFFFFFFu, h4 ? b[0] : b[1], 4);
    float c = (h4 ? b[1] : b[0]) + got;
    c += __shfl_xor_sync(0xFFFFFFFFu, c, 2);
    c += __shfl_xor_sync(0xFFFFFFFFu, c, 1);
    return c;
}

__device__ int sum_slot(int lane) { return ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1); }

template <bool kWithError>
__global__ void raster_backward(
    const float4* splat0, const float4* splat1, const float4* colour, const int* offsets, const int* ranks,
    int width, int height, const float* rgb, const float* alpha, const float* d_rgb, const float* d_alpha,
    const float* error, RasterSums* out, float2* out_error) {
    constexpr int kSums = kRasterSums + (kWithError ? 2 : 0);
    __shared__ float4 geo0[kBackwardBatch];
    __shared__ float3 geo1[kBackwardBatch];
    __shared__ float3 col[kBackwardBatch];
    __shared__ int rank[kBackwardBatch];
    __shared__ float partial[kBackwardBatch][kWarps][kSums];
    __shared__ uint8_t touched[kBackwardBatch][kWarps];

    const int tid = threadIdx.x;
    const int warp = tid / kLanes, lane = tid % kLanes;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int2 local = tile_pixel(tid);
    const int px = blockIdx.x * kTileSize + local.x, py = blockIdx.y * kTileSize + local.y;
    const bool inside = px < width && py < height;
    const float cx = px + 0.5f, cy = py + 0.5f;
    const int begin = offsets[tile], end = offsets[tile + 1];
    if (begin == end) return;

    float t = 1.0f, t_final = 1.0f, va = 0.0f, e = 0.0f;
    float rest_r = 0.0f, rest_g = 0.0f, rest_b = 0.0f, vr = 0.0f, vg = 0.0f, vb = 0.0f;
    bool done = !inside;
    if (inside) {
        const size_t p = static_cast<size_t>(py) * width + px;
        rest_r = rgb[3 * p];
        rest_g = rgb[3 * p + 1];
        rest_b = rgb[3 * p + 2];
        vr = d_rgb[3 * p];
        vg = d_rgb[3 * p + 1];
        vb = d_rgb[3 * p + 2];
        t_final = 1.0f - alpha[p];
        va = d_alpha != nullptr ? d_alpha[p] : 0.0f;
        if (kWithError) e = error[p];
    }

    for (int start = begin; start < end; start += kBackwardBatch) {
        if (start != begin && __syncthreads_and(done)) break;
        const int n = min(kBackwardBatch, end - start);
        if (tid < n) {
            const int k = ranks[start + tid];
            const float4 s1 = splat1[k], c = colour[k];
            rank[tid] = k;
            geo0[tid] = splat0[k];
            geo1[tid] = make_float3(s1.x, s1.y, s1.z);
            col[tid] = make_float3(c.x, c.y, c.z);
        }
        __syncthreads();
        for (int i = 0; i < n; ++i) {
            float g = 0.0f, w = 0.0f, dx = 0.0f, dy = 0.0f;
            if (!done) {
                const float4 s0 = geo0[i];
                const float3 s1 = geo1[i];
                dx = s0.x - cx;
                dy = s0.y - cy;
                const float sigma = 0.5f * (s1.x * dx * dx + s1.z * dy * dy) + s1.y * dx * dy;
                const float a = fminf(s0.z * __expf(-sigma), kMaxAlpha);
                if (a >= kMinAlpha) {
                    const float keep = 1.0f - a;
                    const float next = t * keep;
                    if (next <= kMinTransmittance) {
                        done = true;
                    } else {
                        const float3 c = col[i];
                        w = a * t;
                        rest_r -= w * c.x;
                        rest_g -= w * c.y;
                        rest_b -= w * c.z;
                        const float inv = 1.0f / keep;
                        const float v_alpha = vr * (t * c.x - rest_r * inv) + vg * (t * c.y - rest_g * inv) +
                                              vb * (t * c.z - rest_b * inv) + va * t_final * inv;
                        g = -a * v_alpha;
                        t = next;
                    }
                }
            }
            const bool any = __any_sync(0xFFFFFFFFu, w > 0.0f);
            if (lane == 0) touched[i][warp] = any;
            if (!any) continue;
            const float gx = g * dx, gy = g * dy;
            const float v[8] = {g, gx, gy, gx * dx, gx * dy, gy * dy, w * vr, w * vg};
            const float sum = warp_sum8(v, lane), blue = warp_sum(w * vb);
            if ((lane & 3) == 0) partial[i][warp][sum_slot(lane)] = sum;
            if (lane == 0) partial[i][warp][8] = blue;
            if (kWithError) {
                const float we = warp_sum(w * e), ww = warp_sum(w);
                if (lane == 0) {
                    partial[i][warp][kRasterSums] = we;
                    partial[i][warp][kRasterSums + 1] = ww;
                }
            }
        }
        __syncthreads();
        if (tid < n) {
            float total[kSums] = {};
            bool any = false;
            for (int j = 0; j < kWarps; ++j) {
                if (!touched[tid][j]) continue;
                any = true;
                for (int k = 0; k < kSums; ++k) total[k] += partial[tid][j][k];
            }
            if (any) {
                float* dst = reinterpret_cast<float*>(out + rank[tid]);
                for (int k = 0; k < kRasterSums; ++k) atomicAdd(dst + k, total[k]);
                if (kWithError) {
                    atomicAdd(&out_error[rank[tid]].x, total[kRasterSums]);
                    atomicAdd(&out_error[rank[tid]].y, total[kRasterSums + 1]);
                }
            }
        }
        __syncthreads();
    }
}

dim3 tile_grid(int width, int height) {
    return dim3((width + kTileSize - 1) / kTileSize, (height + kTileSize - 1) / kTileSize);
}

}  // namespace

namespace detail {
void rasterize(const Camera& cam, const float4* splat0, const float4* splat1, const float4* colour,
               const int* tile_offsets, const int* tile_ranks, float* rgb, float* alpha) {
    raster_forward<<<tile_grid(cam.width, cam.height), kTileThreads>>>(
        splat0, splat1, colour, tile_offsets, tile_ranks, cam.width, cam.height, rgb, alpha);
    check_launch("raster_forward");
}
}  // namespace detail

void Renderer::backward(const float* rgb, const float* alpha, const float* d_rgb, const float* d_alpha, const float* error) {
    if (static_cast<size_t>(visible_) > sums_.size()) sums_.reserve(visible_ + visible_ / 4);
    sums_.fill_bytes(0, visible_);
    if (error != nullptr) {
        if (static_cast<size_t>(visible_) > error_sums_.size()) error_sums_.reserve(visible_ + visible_ / 4);
        error_sums_.fill_bytes(0, visible_);
    }
    if (intersections_ == 0) return;
    const dim3 grid = tile_grid(width_, height_);
    if (error != nullptr) {
        raster_backward<true><<<grid, kTileThreads>>>(
            splat0_.get(), splat1_.get(), colour_.get(), tile_offsets_.get(), tile_ranks_sorted_, width_, height_,
            rgb, alpha, d_rgb, d_alpha, error, sums_.get(), error_sums_.get());
    } else {
        raster_backward<false><<<grid, kTileThreads>>>(
            splat0_.get(), splat1_.get(), colour_.get(), tile_offsets_.get(), tile_ranks_sorted_, width_, height_,
            rgb, alpha, d_rgb, d_alpha, nullptr, sums_.get(), nullptr);
    }
    check_launch("raster_backward");
}

}  // namespace d2m
