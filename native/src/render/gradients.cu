// Per-splat gradients from the rasterizer's sums, for tests and for callers that bring their own optimizer.
#include "render/renderer.h"
#include "render/gradients.h"

namespace d2m {
namespace {

constexpr int kThreads = 256;

__global__ void splat_gradients(
    const float* geometry, int count, const float4* rgb, Camera cam, int degree, const int* ranks,
    const RasterSums* sums, float* d_geometry, float* d_colour, float* d_pose) {
    __shared__ float pose_sum[kThreads][6];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float pose[6] = {};
    if (i < count) {
        float g[kGeometry] = {}, sh[kColour] = {};
        const int r = ranks[i];
        if (r >= 0) {
            const float* s = geometry + static_cast<size_t>(i) * kGeometry;
            Projection p;
            project_splat(cam, s, p);
            project_splat_backward(cam, p, sigmoid(s[10]), sums[r], g, pose);
            float d[3], b[16];
            view_direction(cam, s, d);
            sh_basis(degree, d[0], d[1], d[2], b);
            const float value[3] = {rgb[r].x, rgb[r].y, rgb[r].z};
            for (int k = 0; k < sh_count(degree); ++k) {
                for (int j = 0; j < 3; ++j) sh[3 * k + j] = value[j] > 0.0f ? b[k] * sums[r].rgb[j] : 0.0f;
            }
        }
        for (int k = 0; k < kGeometry; ++k) d_geometry[static_cast<size_t>(i) * kGeometry + k] = g[k];
        for (int k = 0; k < kColour; ++k) d_colour[static_cast<size_t>(i) * kColour + k] = sh[k];
    }
    for (int k = 0; k < 6; ++k) pose_sum[threadIdx.x][k] = pose[k];
    for (int half = kThreads / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half) {
            for (int k = 0; k < 6; ++k) pose_sum[threadIdx.x][k] += pose_sum[threadIdx.x + half][k];
        }
    }
    __syncthreads();
    if (threadIdx.x < 6) atomicAdd(d_pose + threadIdx.x, pose_sum[0][threadIdx.x]);
}

}  // namespace

void write_gradients(const Renderer& r, const SplatParams& s, const Camera& cam, int sh_degree,
                     float* d_geometry, float* d_colour, float* d_pose) {
    check_cuda(cudaMemsetAsync(d_pose, 0, 6 * sizeof(float)), "cudaMemset");
    splat_gradients<<<(s.count + kThreads - 1) / kThreads, kThreads>>>(
        s.geometry, s.count, r.colours(), cam, sh_degree, r.ranks(), r.sums(), d_geometry, d_colour, d_pose);
    check_launch("splat_gradients");
}

}  // namespace d2m
