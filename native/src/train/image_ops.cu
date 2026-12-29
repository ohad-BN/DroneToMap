#include "train/image_ops.h"

#include "core/buffer.h"

namespace d2m {
namespace {

constexpr int kThreads = 256;
struct Exposure {
    float v[12];
};
int blocks(size_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

__global__ void unpack(const uint8_t* image, size_t samples, float* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < samples) out[i] = image[i] * (1.0f / 255.0f);
}

__global__ void expose(const float* rgb, Exposure e, const uint8_t* mask, const float* target, int pixels, float* out) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels) return;
    const float* x = rgb + 3 * static_cast<size_t>(p);
    const bool valid = mask == nullptr || mask[p] != 0;
    for (int i = 0; i < 3; ++i) {
        out[3 * static_cast<size_t>(p) + i] =
            valid ? e.v[3 * i] * x[0] + e.v[3 * i + 1] * x[1] + e.v[3 * i + 2] * x[2] + e.v[9 + i] : target[3 * static_cast<size_t>(p) + i];
    }
}

__global__ void expose_backward(const float* rgb, Exposure e, const uint8_t* mask, int pixels, float* d, float* d_exposure) {
    __shared__ float sums[kThreads / 32][12];
    float acc[12] = {};
    // A block covers a run of pixels rather than one per thread, to keep the number of atomics small.
    constexpr int kRun = 16;
    for (int r = 0; r < kRun; ++r) {
        const int p = (blockIdx.x * kRun + r) * blockDim.x + threadIdx.x;
        if (p >= pixels) continue;
        const float* x = rgb + 3 * static_cast<size_t>(p);
        float* g = d + 3 * static_cast<size_t>(p);
        if (mask != nullptr && mask[p] == 0) {
            g[0] = g[1] = g[2] = 0.0f;
            continue;
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) acc[3 * i + j] += g[i] * x[j];
            acc[9 + i] += g[i];
        }
        float out[3];
        for (int j = 0; j < 3; ++j) out[j] = e.v[j] * g[0] + e.v[3 + j] * g[1] + e.v[6 + j] * g[2];
        g[0] = out[0];
        g[1] = out[1];
        g[2] = out[2];
    }
    for (int k = 0; k < 12; ++k) {
        for (int shift = 16; shift > 0; shift >>= 1) acc[k] += __shfl_xor_sync(0xFFFFFFFFu, acc[k], shift);
        if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32][k] = acc[k];
    }
    __syncthreads();
    if (threadIdx.x < 12) {
        float total = 0.0f;
        for (int w = 0; w < kThreads / 32; ++w) total += sums[w][threadIdx.x];
        atomicAdd(d_exposure + threadIdx.x, total);
    }
}

__global__ void difference(const float* a, const float* b, int pixels, float* error) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels) return;
    const size_t i = 3 * static_cast<size_t>(p);
    error[p] = (fabsf(a[i] - b[i]) + fabsf(a[i + 1] - b[i + 1]) + fabsf(a[i + 2] - b[i + 2])) * (1.0f / 3.0f);
}

__global__ void halve(const uint8_t* image, int width, int height, uint8_t* out) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x, w = width / 2;
    if (p >= w * (height / 2)) return;
    const size_t a = 3 * (static_cast<size_t>(p / w) * 2 * width + 2 * (p % w)), b = a + 3 * static_cast<size_t>(width);
    for (int c = 0; c < 3; ++c) {
        out[3 * static_cast<size_t>(p) + c] = static_cast<uint8_t>((image[a + c] + image[a + 3 + c] + image[b + c] + image[b + 3 + c] + 2) / 4);
    }
}

__global__ void tiles(const uint8_t* mask, int width, int height, uint8_t* active, int* valid) {
    int n = 0;
    for (int y = blockIdx.y * 16 + threadIdx.y; y < min(height, static_cast<int>(blockIdx.y + 1) * 16); y += blockDim.y) {
        const int x = blockIdx.x * 16 + threadIdx.x;
        if (x < width) n += mask[static_cast<size_t>(y) * width + x] != 0;
    }
    const bool any = __syncthreads_or(n);
    if (n) atomicAdd(valid, n);
    if (threadIdx.x == 0 && threadIdx.y == 0) active[blockIdx.y * gridDim.x + blockIdx.x] = any;
}

}  // namespace

void unpack_image(const uint8_t* image, size_t pixels, float* target) {
    unpack<<<blocks(3 * pixels), kThreads>>>(image, 3 * pixels, target);
    check_launch("unpack");
}

void apply_exposure(const float* rgb, const float exposure[12], const uint8_t* mask, const float* target,
                    int width, int height, float* out) {
    Exposure e;
    for (int i = 0; i < 12; ++i) e.v[i] = exposure[i];
    expose<<<blocks(static_cast<size_t>(width) * height), kThreads>>>(rgb, e, mask, target, width * height, out);
    check_launch("expose");
}

void apply_exposure_backward(const float* rgb, const float exposure[12], const uint8_t* mask, int width, int height,
                             float* d_out, float* d_exposure) {
    Exposure e;
    for (int i = 0; i < 12; ++i) e.v[i] = exposure[i];
    check_cuda(cudaMemsetAsync(d_exposure, 0, 12 * sizeof(float)), "cudaMemset");
    const int pixels = width * height;
    expose_backward<<<(pixels + 16 * kThreads - 1) / (16 * kThreads), kThreads>>>(rgb, e, mask, pixels, d_out, d_exposure);
    check_launch("expose_backward");
}

void error_map(const float* out, const float* target, size_t pixels, float* error) {
    difference<<<blocks(pixels), kThreads>>>(out, target, static_cast<int>(pixels), error);
    check_launch("difference");
}

void halve_image(const uint8_t* image, int width, int height, uint8_t* out) {
    halve<<<blocks(static_cast<size_t>(width / 2) * (height / 2)), kThreads>>>(image, width, height, out);
    check_launch("halve");
}

int64_t find_active_tiles(const uint8_t* mask, int width, int height, uint8_t* active) {
    DeviceBuffer<int> valid(1);
    valid.fill_bytes(0, 1);
    tiles<<<dim3((width + 15) / 16, (height + 15) / 16), dim3(16, 16)>>>(mask, width, height, active, valid.get());
    check_launch("tiles");
    int out = 0;
    check_cuda(cudaMemcpy(&out, valid.get(), sizeof(int), cudaMemcpyDeviceToHost), "read valid pixels");
    return out;
}

}  // namespace d2m
