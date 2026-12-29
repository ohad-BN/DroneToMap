// L1 + SSIM loss and its gradient (SSIM: Wang et al., 2004).
//
// With G the Gaussian blur, SSIM depends on pred x only through mu_x = G x, G x^2 and G xy.
// Backpropagation is therefore dL/dx = G^T a + 2x G^T b + y G^T c, where a, b, c are the loss
// derivatives with respect to those three moments. G is symmetric (zero padding keeps G^T = G)
// and separable, which gives four passes: blur the moments horizontally, finish them vertically
// and evaluate a, b, c, then blur a, b, c horizontally and vertically.
#include "core/cuda.h"
#include "core/error.h"
#include "d2m/native.h"

namespace {

constexpr int kRadius = 5;
constexpr int kMoments = 5;  // x, y, x^2, y^2, xy
constexpr int kAdjoints = 3;  // a, b, c
constexpr int kTile = 16;
constexpr int kTileThreads = kTile * kTile;

// exp(-i^2 / (2 * 1.5^2)), normalised to sum to 1 over i = -5..5.
__constant__ float kGauss[2 * kRadius + 1] = {
    0.00102838008f, 0.00759875814f, 0.0360007721f, 0.10936069f, 0.213005538f, 0.266011725f,
    0.213005538f,   0.10936069f,    0.0360007721f, 0.00759875814f, 0.00102838008f};

__device__ float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }

int blocks_for(int n, int block) { return (n + block - 1) / block; }

// planes: [3 * kMoments, height, width]
__global__ void blur_moments_x(const float* pred, const float* target, int width, int height, float* planes) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;
    float m[3][kMoments] = {};
    for (int d = -kRadius; d <= kRadius; ++d) {
        const int qx = px + d;
        if (qx < 0 || qx >= width) continue;
        const float w = kGauss[d + kRadius];
        const size_t q = 3 * (static_cast<size_t>(py) * width + qx);
        for (int c = 0; c < 3; ++c) {
            const float x = clamp01(pred[q + c]);
            const float y = clamp01(target[q + c]);
            m[c][0] += w * x;
            m[c][1] += w * y;
            m[c][2] += w * x * x;
            m[c][3] += w * y * y;
            m[c][4] += w * x * y;
        }
    }
    const size_t area = static_cast<size_t>(width) * height;
    const size_t p = static_cast<size_t>(py) * width + px;
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k < kMoments; ++k) planes[(c * kMoments + k) * area + p] = m[c][k];
    }
}

// adjoints: [3 * kAdjoints, height, width]; tile_sums: {|x - y|, SSIM} summed per tile.
__global__ void evaluate_ssim(
    const float* pred, const float* target, const uint8_t* mask, const float* planes,
    int width, int height, float ssim_scale, float* adjoints, float2* tile_sums) {
    __shared__ float2 partial[kTileThreads];
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    const int slot = threadIdx.y * kTile + threadIdx.x;
    float l1 = 0.0f, ssim = 0.0f;

    if (px < width && py < height) {
        const size_t area = static_cast<size_t>(width) * height;
        const size_t p = static_cast<size_t>(py) * width + px;
        const bool valid = mask == nullptr || mask[p] != 0;
        for (int c = 0; c < 3; ++c) {
            float a = 0.0f, b = 0.0f, g = 0.0f;
            if (valid) {
                float m[kMoments] = {};
                for (int d = -kRadius; d <= kRadius; ++d) {
                    const int qy = py + d;
                    if (qy < 0 || qy >= height) continue;
                    const float w = kGauss[d + kRadius];
                    const size_t q = static_cast<size_t>(qy) * width + px;
                    for (int k = 0; k < kMoments; ++k) m[k] += w * planes[(c * kMoments + k) * area + q];
                }
                constexpr float c1 = 0.01f * 0.01f, c2 = 0.03f * 0.03f;
                const float mx = m[0], my = m[1];
                const float lum_num = 2.0f * mx * my + c1;
                const float con_num = 2.0f * (m[4] - mx * my) + c2;
                const float lum_den = mx * mx + my * my + c1;
                const float con_den = (m[2] - mx * mx) + (m[3] - my * my) + c2;
                const float inv = 1.0f / (lum_den * con_den + 1e-12f);
                const float s = lum_num * con_num * inv;
                ssim += s;
                l1 += fabsf(pred[3 * p + c] - target[3 * p + c]);
                a = 2.0f * inv * (my * (con_num - lum_num) + mx * s * (lum_den - con_den)) * ssim_scale;
                b = -s * lum_den * inv * ssim_scale;
                g = 2.0f * lum_num * inv * ssim_scale;
            }
            adjoints[(c * kAdjoints + 0) * area + p] = a;
            adjoints[(c * kAdjoints + 1) * area + p] = b;
            adjoints[(c * kAdjoints + 2) * area + p] = g;
        }
    }

    partial[slot] = make_float2(l1, ssim);
    for (int half = kTileThreads / 2; half > 0; half /= 2) {
        __syncthreads();
        if (slot < half) {
            partial[slot].x += partial[slot + half].x;
            partial[slot].y += partial[slot + half].y;
        }
    }
    if (slot == 0) tile_sums[blockIdx.y * gridDim.x + blockIdx.x] = partial[0];
}

__global__ void blur_adjoints_x(const float* adjoints, int width, int height, float* planes) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;
    const size_t area = static_cast<size_t>(width) * height;
    const size_t row = static_cast<size_t>(py) * width;
    for (int k = 0; k < 3 * kAdjoints; ++k) {
        float sum = 0.0f;
        for (int d = -kRadius; d <= kRadius; ++d) {
            const int qx = px + d;
            if (qx >= 0 && qx < width) sum += kGauss[d + kRadius] * adjoints[k * area + row + qx];
        }
        planes[k * area + row + px] = sum;
    }
}

__global__ void gather_gradient(
    const float* pred, const float* target, const uint8_t* mask, const float* planes,
    int width, int height, float l1_scale, float* out_grad) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;
    const size_t area = static_cast<size_t>(width) * height;
    const size_t p = static_cast<size_t>(py) * width + px;
    const bool valid = mask == nullptr || mask[p] != 0;
    for (int c = 0; c < 3; ++c) {
        float t[kAdjoints] = {};
        for (int d = -kRadius; d <= kRadius; ++d) {
            const int qy = py + d;
            if (qy < 0 || qy >= height) continue;
            const float w = kGauss[d + kRadius];
            const size_t q = static_cast<size_t>(qy) * width + px;
            for (int k = 0; k < kAdjoints; ++k) t[k] += w * planes[(c * kAdjoints + k) * area + q];
        }
        const float raw = pred[3 * p + c];
        const float y = target[3 * p + c];
        // The clamp in front of SSIM passes gradient only inside [0, 1].
        float grad = raw >= 0.0f && raw <= 1.0f ? t[0] + 2.0f * raw * t[1] + clamp01(y) * t[2] : 0.0f;
        if (valid) grad += l1_scale * static_cast<float>((raw > y) - (raw < y));
        out_grad[3 * p + c] = grad;
    }
}

__global__ void finish_values(const float2* tile_sums, int count, float inv_samples, float lambda_ssim, float* out) {
    __shared__ float2 partial[kTileThreads];
    const int slot = threadIdx.x;
    float2 sum = make_float2(0.0f, 0.0f);
    for (int i = slot; i < count; i += kTileThreads) {
        sum.x += tile_sums[i].x;
        sum.y += tile_sums[i].y;
    }
    partial[slot] = sum;
    for (int half = kTileThreads / 2; half > 0; half /= 2) {
        __syncthreads();
        if (slot < half) {
            partial[slot].x += partial[slot + half].x;
            partial[slot].y += partial[slot + half].y;
        }
    }
    if (slot == 0) {
        const float l1 = partial[0].x * inv_samples;
        const float ssim = partial[0].y * inv_samples;
        out[0] = (1.0f - lambda_ssim) * l1 + lambda_ssim * (1.0f - ssim);
        out[1] = l1;
        out[2] = ssim;
    }
}

}  // namespace

uint64_t d2m_photometric_loss_scratch_bytes(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0) return 0;
    const uint64_t area = static_cast<uint64_t>(width) * height;
    const uint64_t tiles = static_cast<uint64_t>(blocks_for(width, kTile)) * blocks_for(height, kTile);
    return area * 3 * (kMoments + kAdjoints) * sizeof(float) + tiles * sizeof(float2);
}

int d2m_photometric_loss(
    const float* pred, const float* target, const uint8_t* mask, int64_t valid_pixels,
    int32_t width, int32_t height, float lambda_ssim,
    void* scratch, float* out_grad, float* out_values) {
    return d2m::guarded([&] {
        d2m::require(pred && target && scratch && out_grad && out_values, "null device pointer");
        d2m::require(width > 0 && height > 0, "image size must be positive");
        d2m::require(mask == nullptr || valid_pixels >= 0, "valid_pixels must not be negative");

        const size_t area = static_cast<size_t>(width) * height;
        const double samples = 3.0 * static_cast<double>(mask == nullptr ? static_cast<int64_t>(area) : valid_pixels);
        const float inv_samples = static_cast<float>(1.0 / (samples > 1.0 ? samples : 1.0));

        float* planes = static_cast<float*>(scratch);
        float* adjoints = planes + area * 3 * kMoments;
        auto* tile_sums = reinterpret_cast<float2*>(adjoints + area * 3 * kAdjoints);

        const dim3 tile(kTile, kTile);
        const dim3 tiles(blocks_for(width, kTile), blocks_for(height, kTile));
        blur_moments_x<<<tiles, tile>>>(pred, target, width, height, planes);
        d2m::check_launch("blur_moments_x");
        evaluate_ssim<<<tiles, tile>>>(
            pred, target, mask, planes, width, height, -lambda_ssim * inv_samples, adjoints, tile_sums);
        d2m::check_launch("evaluate_ssim");
        blur_adjoints_x<<<tiles, tile>>>(adjoints, width, height, planes);
        d2m::check_launch("blur_adjoints_x");
        gather_gradient<<<tiles, tile>>>(
            pred, target, mask, planes, width, height, (1.0f - lambda_ssim) * inv_samples, out_grad);
        d2m::check_launch("gather_gradient");
        finish_values<<<1, kTileThreads>>>(
            tile_sums, static_cast<int>(tiles.x * tiles.y), inv_samples, lambda_ssim, out_values);
        d2m::check_launch("finish_values");
    });
}
