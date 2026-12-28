// Clean-room CUDA C++ hot-path kernels for DroneToMap V2 (M2.5).
// 100% original implementation — zero GPLv3 code copied.
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <tuple>

namespace {

// =============================================================================
// Kernel 1: Fused ENU Cubemap Skybox + Horizon Mask + Alpha + 3D Bilagrid
// =============================================================================

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ void dir_to_cubemap(
    float dx, float dy, float dz,
    int& face, float& u, float& v) {
    const float norm = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-16f);
    dx *= norm; dy *= norm; dz *= norm;
    const float ax = fabsf(dx);
    const float ay = fabsf(dy);
    const float az = fabsf(dz);
    if (ax >= ay && ax >= az) {
        const float inv = 1.0f / fmaxf(ax, 1e-8f);
        if (dx >= 0.0f) { face = 0; u = -dy * inv; v = -dz * inv; }
        else            { face = 1; u =  dy * inv; v = -dz * inv; }
    } else if (ay >= az) {
        const float inv = 1.0f / fmaxf(ay, 1e-8f);
        if (dy >= 0.0f) { face = 2; u =  dx * inv; v = -dz * inv; }
        else            { face = 3; u = -dx * inv; v = -dz * inv; }
    } else {
        const float inv = 1.0f / fmaxf(az, 1e-8f);
        if (dz >= 0.0f) { face = 4; u =  dx * inv; v =  dy * inv; }
        else            { face = 5; u =  dx * inv; v = -dy * inv; }
    }
}

__device__ __forceinline__ float horizon_weight(float dz_norm, bool mask, float low_z, float high_z) {
    if (!mask) return 1.0f;
    const float span = fmaxf(high_z - low_z, 1e-4f);
    const float t = clampf((dz_norm - low_z) / span, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float3 sample_sky_bilinear(
    const float* __restrict__ faces, // [6, 3, S, S]
    int S, int face, float u, float v) {
    const float px = (clampf(u, -1.0f, 1.0f) * 0.5f + 0.5f) * static_cast<float>(S) - 0.5f;
    const float py = (clampf(v, -1.0f, 1.0f) * 0.5f + 0.5f) * static_cast<float>(S) - 0.5f;
    const int x0 = max(0, min(S - 1, static_cast<int>(floorf(px))));
    const int y0 = max(0, min(S - 1, static_cast<int>(floorf(py))));
    const int x1 = min(S - 1, x0 + 1);
    const int y1 = min(S - 1, y0 + 1);
    const float fx = clampf(px - static_cast<float>(x0), 0.0f, 1.0f);
    const float fy = clampf(py - static_cast<float>(y0), 0.0f, 1.0f);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;
    const int plane = S * S;
    const int fbase = face * 3 * plane;
    float out[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float* p = faces + fbase + c * plane;
        out[c] = w00 * p[y0 * S + x0] + w10 * p[y0 * S + x1]
               + w01 * p[y1 * S + x0] + w11 * p[y1 * S + x1];
    }
    return make_float3(out[0], out[1], out[2]);
}

__device__ __forceinline__ void sample_sky_bilinear_bwd(
    float* __restrict__ g_faces,
    int S, int face, float u, float v, float3 g_sky) {
    const float px = (clampf(u, -1.0f, 1.0f) * 0.5f + 0.5f) * static_cast<float>(S) - 0.5f;
    const float py = (clampf(v, -1.0f, 1.0f) * 0.5f + 0.5f) * static_cast<float>(S) - 0.5f;
    const int x0 = max(0, min(S - 1, static_cast<int>(floorf(px))));
    const int y0 = max(0, min(S - 1, static_cast<int>(floorf(py))));
    const int x1 = min(S - 1, x0 + 1);
    const int y1 = min(S - 1, y0 + 1);
    const float fx = clampf(px - static_cast<float>(x0), 0.0f, 1.0f);
    const float fy = clampf(py - static_cast<float>(y0), 0.0f, 1.0f);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;
    const int plane = S * S;
    const int fbase = face * 3 * plane;
    const float gs[3] = {g_sky.x, g_sky.y, g_sky.z};
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float* p = g_faces + fbase + c * plane;
        const float gc = gs[c];
        atomicAdd(&p[y0 * S + x0], w00 * gc);
        atomicAdd(&p[y0 * S + x1], w10 * gc);
        atomicAdd(&p[y1 * S + x0], w01 * gc);
        atomicAdd(&p[y1 * S + x1], w11 * gc);
    }
}

__global__ void fused_sky_bilagrid_fwd_kernel(
    const float* __restrict__ pred_rgb,   // [H, W, 3]
    const float* __restrict__ alpha,      // [H, W]
    const float* __restrict__ rays_cam,   // [H, W, 3]
    const float* __restrict__ R_w2c,      // [3, 3]
    const float* __restrict__ sky_faces,  // [6, 3, S, S]
    const float* __restrict__ bilagrid,   // [12, D, Hg, Wg]
    float* __restrict__ out_rgb,          // [H, W, 3]
    int H, int W, int S,
    int D, int Hg, int Wg,
    bool use_bg, bool hmask, float h_low, float h_high) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = H * W;
    if (idx >= total) return;
    const int y = idx / W;
    const int x = idx - y * W;

    const int p3 = idx * 3;
    const float rc_x = rays_cam[p3 + 0];
    const float rc_y = rays_cam[p3 + 1];
    const float rc_z = rays_cam[p3 + 2];

    // dirs_w = rays_cam @ R_w2c
    const float dx = rc_x * R_w2c[0] + rc_y * R_w2c[3] + rc_z * R_w2c[6];
    const float dy = rc_x * R_w2c[1] + rc_y * R_w2c[4] + rc_z * R_w2c[7];
    const float dz = rc_x * R_w2c[2] + rc_y * R_w2c[5] + rc_z * R_w2c[8];
    const float inv_n = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-16f);
    const float dz_n = dz * inv_n;

    int face; float u, v;
    dir_to_cubemap(dx, dy, dz, face, u, v);
    const float3 sky = sample_sky_bilinear(sky_faces, S, face, u, v);
    const float hw = horizon_weight(dz_n, hmask, h_low, h_high);
    const float oma = 1.0f - alpha[idx];

    const float r = pred_rgb[p3 + 0] + oma * sky.x * hw;
    const float g = pred_rgb[p3 + 1] + oma * sky.y * hw;
    const float b = pred_rgb[p3 + 2] + oma * sky.z * hw;

    if (!use_bg) {
        out_rgb[p3 + 0] = r;
        out_rgb[p3 + 1] = g;
        out_rgb[p3 + 2] = b;
        return;
    }

    // Detached luminance guidance trilinear fetch from [12, D, Hg, Wg].
    const float lum = clampf(0.299f * r + 0.587f * g + 0.114f * b, 0.0f, 1.0f);
    const float gx_f = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W)) * static_cast<float>(Wg) - 0.5f;
    const float gy_f = ((static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * static_cast<float>(Hg) - 0.5f;
    const float gz_f = lum * static_cast<float>(D) - 0.5f;

    const int x0 = max(0, min(Wg - 1, static_cast<int>(floorf(gx_f))));
    const int y0 = max(0, min(Hg - 1, static_cast<int>(floorf(gy_f))));
    const int z0 = max(0, min(D  - 1, static_cast<int>(floorf(gz_f))));
    const int x1 = min(Wg - 1, x0 + 1);
    const int y1 = min(Hg - 1, y0 + 1);
    const int z1 = min(D  - 1, z0 + 1);
    const float fx = clampf(gx_f - static_cast<float>(x0), 0.0f, 1.0f);
    const float fy = clampf(gy_f - static_cast<float>(y0), 0.0f, 1.0f);
    const float fz = clampf(gz_f - static_cast<float>(z0), 0.0f, 1.0f);

    const float w000 = (1-fx)*(1-fy)*(1-fz), w100 = fx*(1-fy)*(1-fz);
    const float w010 = (1-fx)*fy*(1-fz),     w110 = fx*fy*(1-fz);
    const float w001 = (1-fx)*(1-fy)*fz,     w101 = fx*(1-fy)*fz;
    const float w011 = (1-fx)*fy*fz,         w111 = fx*fy*fz;

    const int stride_d = Hg * Wg;
    const int stride_c = D * stride_d;
    float coef[12];
    #pragma unroll
    for (int c = 0; c < 12; ++c) {
        const float* base = bilagrid + c * stride_c;
        coef[c] =
            w000 * base[z0 * stride_d + y0 * Wg + x0] + w100 * base[z0 * stride_d + y0 * Wg + x1] +
            w010 * base[z0 * stride_d + y1 * Wg + x0] + w110 * base[z0 * stride_d + y1 * Wg + x1] +
            w001 * base[z1 * stride_d + y0 * Wg + x0] + w101 * base[z1 * stride_d + y0 * Wg + x1] +
            w011 * base[z1 * stride_d + y1 * Wg + x0] + w111 * base[z1 * stride_d + y1 * Wg + x1];
    }
    out_rgb[p3 + 0] = coef[0] * r + coef[1] * g + coef[2]  * b + coef[3];
    out_rgb[p3 + 1] = coef[4] * r + coef[5] * g + coef[6]  * b + coef[7];
    out_rgb[p3 + 2] = coef[8] * r + coef[9] * g + coef[10] * b + coef[11];
}

__global__ void fused_sky_bilagrid_bwd_kernel(
    const float* __restrict__ grad_out,   // [H, W, 3]
    const float* __restrict__ pred_rgb,   // [H, W, 3]
    const float* __restrict__ alpha,      // [H, W]
    const float* __restrict__ rays_cam,   // [H, W, 3]
    const float* __restrict__ R_w2c,      // [3, 3]
    const float* __restrict__ sky_faces,  // [6, 3, S, S]
    const float* __restrict__ bilagrid,   // [12, D, Hg, Wg]
    float* __restrict__ g_pred,           // [H, W, 3]
    float* __restrict__ g_alpha,          // [H, W]
    float* __restrict__ g_sky_faces,      // [6, 3, S, S]
    float* __restrict__ g_bilagrid,       // [12, D, Hg, Wg]
    int H, int W, int S,
    int D, int Hg, int Wg,
    bool use_bg, bool hmask, float h_low, float h_high) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = H * W;
    if (idx >= total) return;
    const int y = idx / W;
    const int x = idx - y * W;
    const int p3 = idx * 3;

    const float rc_x = rays_cam[p3 + 0];
    const float rc_y = rays_cam[p3 + 1];
    const float rc_z = rays_cam[p3 + 2];
    const float dx = rc_x * R_w2c[0] + rc_y * R_w2c[3] + rc_z * R_w2c[6];
    const float dy = rc_x * R_w2c[1] + rc_y * R_w2c[4] + rc_z * R_w2c[7];
    const float dz = rc_x * R_w2c[2] + rc_y * R_w2c[5] + rc_z * R_w2c[8];
    const float inv_n = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-16f);
    const float dz_n = dz * inv_n;

    int face; float u, v;
    dir_to_cubemap(dx, dy, dz, face, u, v);
    const float3 sky = sample_sky_bilinear(sky_faces, S, face, u, v);
    const float hw = horizon_weight(dz_n, hmask, h_low, h_high);
    const float oma = 1.0f - alpha[idx];

    const float go0 = grad_out[p3 + 0];
    const float go1 = grad_out[p3 + 1];
    const float go2 = grad_out[p3 + 2];

    float gr = go0, gg = go1, gb = go2;
    if (use_bg) {
        const float r = pred_rgb[p3 + 0] + oma * sky.x * hw;
        const float g = pred_rgb[p3 + 1] + oma * sky.y * hw;
        const float b = pred_rgb[p3 + 2] + oma * sky.z * hw;
        const float lum = clampf(0.299f * r + 0.587f * g + 0.114f * b, 0.0f, 1.0f);
        const float gx_f = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W)) * static_cast<float>(Wg) - 0.5f;
        const float gy_f = ((static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * static_cast<float>(Hg) - 0.5f;
        const float gz_f = lum * static_cast<float>(D) - 0.5f;

        const int x0 = max(0, min(Wg - 1, static_cast<int>(floorf(gx_f))));
        const int y0 = max(0, min(Hg - 1, static_cast<int>(floorf(gy_f))));
        const int z0 = max(0, min(D  - 1, static_cast<int>(floorf(gz_f))));
        const int x1 = min(Wg - 1, x0 + 1);
        const int y1 = min(Hg - 1, y0 + 1);
        const int z1 = min(D  - 1, z0 + 1);
        const float fx = clampf(gx_f - static_cast<float>(x0), 0.0f, 1.0f);
        const float fy = clampf(gy_f - static_cast<float>(y0), 0.0f, 1.0f);
        const float fz = clampf(gz_f - static_cast<float>(z0), 0.0f, 1.0f);

        const float w[8] = {
            (1-fx)*(1-fy)*(1-fz), fx*(1-fy)*(1-fz),
            (1-fx)*fy*(1-fz),     fx*fy*(1-fz),
            (1-fx)*(1-fy)*fz,     fx*(1-fy)*fz,
            (1-fx)*fy*fz,         fx*fy*fz
        };
        const int stride_d = Hg * Wg;
        const int stride_c = D * stride_d;
        const int off[8] = {
            z0 * stride_d + y0 * Wg + x0, z0 * stride_d + y0 * Wg + x1,
            z0 * stride_d + y1 * Wg + x0, z0 * stride_d + y1 * Wg + x1,
            z1 * stride_d + y0 * Wg + x0, z1 * stride_d + y0 * Wg + x1,
            z1 * stride_d + y1 * Wg + x0, z1 * stride_d + y1 * Wg + x1
        };

        float coef[12];
        const float g_in[3] = {go0, go1, go2};
        const float rgb_in[4] = {r, g, b, 1.0f};
        #pragma unroll
        for (int c = 0; c < 12; ++c) {
            const float* base = bilagrid + c * stride_c;
            float val = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) val += w[k] * base[off[k]];
            coef[c] = val;

            const float gc = g_in[c / 4] * rgb_in[c % 4];
            float* gbase = g_bilagrid + c * stride_c;
            #pragma unroll
            for (int k = 0; k < 8; ++k) atomicAdd(&gbase[off[k]], w[k] * gc);
        }
        gr = go0 * coef[0] + go1 * coef[4] + go2 * coef[8];
        gg = go0 * coef[1] + go1 * coef[5] + go2 * coef[9];
        gb = go0 * coef[2] + go1 * coef[6] + go2 * coef[10];
    }

    g_pred[p3 + 0] = gr;
    g_pred[p3 + 1] = gg;
    g_pred[p3 + 2] = gb;
    g_alpha[idx] = -(gr * sky.x + gg * sky.y + gb * sky.z) * hw;
    const float3 g_sky = make_float3(gr * oma * hw, gg * oma * hw, gb * oma * hw);
    if (hw > 0.0f) {
        sample_sky_bilinear_bwd(g_sky_faces, S, face, u, v, g_sky);
    }
}

// =============================================================================
// Kernel 2: Visibility-Masked Adam (compatible with MCMCStrategy state dicts)
// =============================================================================

__global__ void masked_adam_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const bool* __restrict__ vis_mask,
    int64_t N, int64_t row_elems,
    float lr, float beta1, float beta2, float eps,
    float bc1_inv, float bc2_sqrt_inv) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = N * row_elems;
    if (idx >= total) return;
    const int64_t g = idx / row_elems;
    if (!vis_mask[g]) return;

    const float gr = grad[idx];
    const float m = beta1 * exp_avg[idx] + (1.0f - beta1) * gr;
    const float v = beta2 * exp_avg_sq[idx] + (1.0f - beta2) * (gr * gr);
    exp_avg[idx] = m;
    exp_avg_sq[idx] = v;
    const float denom = sqrtf(v) * bc2_sqrt_inv + eps;
    param[idx] -= (lr * bc1_inv) * (m / denom);
}

// =============================================================================
// Kernel 3: Fused 11x11 Separable-Gaussian SSIM (clean-room, zero intermediates)
// =============================================================================

__constant__ float c_g11[11] = {
    0.00102838f, 0.00759876f, 0.03600077f, 0.10936069f, 0.21300553f,
    0.26601171f,
    0.21300553f, 0.10936069f, 0.03600077f, 0.00759876f, 0.00102838f
};

__device__ __forceinline__ float load_pix(const float* img, int H, int W, int y, int x, int c) {
    if (y < 0 || y >= H || x < 0 || x >= W) return 0.0f;
    return img[(y * W + x) * 3 + c];
}

__global__ void fused_ssim_fwd_kernel(
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_map,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_ds1,
    float* __restrict__ dm_ds12,
    int H, int W) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (x >= W || y >= H) return;

    float mu1 = 0.0f, mu2 = 0.0f, xx = 0.0f, yy = 0.0f, xy = 0.0f;
    #pragma unroll
    for (int dy = -5; dy <= 5; ++dy) {
        const float wy = c_g11[dy + 5];
        #pragma unroll
        for (int dx = -5; dx <= 5; ++dx) {
            const float w = wy * c_g11[dx + 5];
            const float a = load_pix(img1, H, W, y + dy, x + dx, c);
            const float b = load_pix(img2, H, W, y + dy, x + dx, c);
            mu1 += w * a;
            mu2 += w * b;
            xx  += w * a * a;
            yy  += w * b * b;
            xy  += w * a * b;
        }
    }

    const float mu1_sq = mu1 * mu1;
    const float mu2_sq = mu2 * mu2;
    const float mu1_mu2 = mu1 * mu2;
    const float s1 = xx - mu1_sq;
    const float s2 = yy - mu2_sq;
    const float s12 = xy - mu1_mu2;

    const float C1 = 0.0001f;
    const float C2 = 0.0009f;
    const float A = 2.0f * mu1_mu2 + C1;
    const float B = 2.0f * s12 + C2;
    const float C = mu1_sq + mu2_sq + C1;
    const float D = s1 + s2 + C2;
    const float inv_CD = 1.0f / (C * D + 1e-12f);

    const int out_idx = (y * W + x) * 3 + c;
    ssim_map[out_idx] = (A * B) * inv_CD;

    dm_dmu1[out_idx] = (2.0f * mu2 * B * C - 2.0f * mu1 * A * B) * inv_CD / fmaxf(C, 1e-12f)
                     - 2.0f * mu2 * A * inv_CD
                     + 2.0f * mu1 * (A * B) * inv_CD / fmaxf(D, 1e-12f);
    dm_ds1[out_idx]  = -(A * B) * inv_CD / fmaxf(D, 1e-12f);
    dm_ds12[out_idx] = 2.0f * A * inv_CD;
}

__global__ void fused_ssim_bwd_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_ds1,
    const float* __restrict__ dm_ds12,
    float* __restrict__ grad_img1,
    int H, int W) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (x >= W || y >= H) return;

    const float p1 = img1[(y * W + x) * 3 + c];
    const float p2 = img2[(y * W + x) * 3 + c];
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -5; dy <= 5; ++dy) {
        const int ny = y + dy;
        if (ny < 0 || ny >= H) continue;
        const float wy = c_g11[dy + 5];
        #pragma unroll
        for (int dx = -5; dx <= 5; ++dx) {
            const int nx = x + dx;
            if (nx < 0 || nx >= W) continue;
            const float w = wy * c_g11[dx + 5];
            const int nidx = (ny * W + nx) * 3 + c;
            const float g = grad_out[nidx];
            acc += w * g * (dm_dmu1[nidx] + 2.0f * p1 * dm_ds1[nidx] + p2 * dm_ds12[nidx]);
        }
    }
    grad_img1[(y * W + x) * 3 + c] = acc;
}

} // namespace

// =============================================================================
// Host Launchers
// =============================================================================

torch::Tensor fused_sky_bilagrid_forward_cuda(
    const torch::Tensor& pred_rgb,
    const torch::Tensor& alpha,
    const torch::Tensor& rays_cam,
    const torch::Tensor& R_w2c,
    const torch::Tensor& sky_faces,
    const torch::Tensor& bilagrid,
    bool use_bilagrid,
    bool horizon_mask,
    float horizon_low_z,
    float horizon_high_z) {
    const int H = pred_rgb.size(0);
    const int W = pred_rgb.size(1);
    const int S = sky_faces.size(2);
    const int D = use_bilagrid ? bilagrid.size(1) : 1;
    const int Hg = use_bilagrid ? bilagrid.size(2) : 1;
    const int Wg = use_bilagrid ? bilagrid.size(3) : 1;
    auto out = torch::empty_like(pred_rgb);
    const int threads = 256;
    const int blocks = (H * W + threads - 1) / threads;
    fused_sky_bilagrid_fwd_kernel<<<blocks, threads>>>(
        pred_rgb.data_ptr<float>(),
        alpha.data_ptr<float>(),
        rays_cam.data_ptr<float>(),
        R_w2c.data_ptr<float>(),
        sky_faces.data_ptr<float>(),
        use_bilagrid ? bilagrid.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        H, W, S, D, Hg, Wg,
        use_bilagrid, horizon_mask, horizon_low_z, horizon_high_z);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_sky_bilagrid_backward_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& pred_rgb,
    const torch::Tensor& alpha,
    const torch::Tensor& rays_cam,
    const torch::Tensor& R_w2c,
    const torch::Tensor& sky_faces,
    const torch::Tensor& bilagrid,
    bool use_bilagrid,
    bool horizon_mask,
    float horizon_low_z,
    float horizon_high_z) {
    const int H = pred_rgb.size(0);
    const int W = pred_rgb.size(1);
    const int S = sky_faces.size(2);
    const int D = use_bilagrid ? bilagrid.size(1) : 1;
    const int Hg = use_bilagrid ? bilagrid.size(2) : 1;
    const int Wg = use_bilagrid ? bilagrid.size(3) : 1;
    auto g_pred = torch::empty_like(pred_rgb);
    auto g_alpha = torch::empty_like(alpha);
    auto g_sky = torch::zeros_like(sky_faces);
    auto g_bg = use_bilagrid ? torch::zeros_like(bilagrid) : torch::empty({0}, pred_rgb.options());
    const int threads = 256;
    const int blocks = (H * W + threads - 1) / threads;
    fused_sky_bilagrid_bwd_kernel<<<blocks, threads>>>(
        grad_out.data_ptr<float>(),
        pred_rgb.data_ptr<float>(),
        alpha.data_ptr<float>(),
        rays_cam.data_ptr<float>(),
        R_w2c.data_ptr<float>(),
        sky_faces.data_ptr<float>(),
        use_bilagrid ? bilagrid.data_ptr<float>() : nullptr,
        g_pred.data_ptr<float>(),
        g_alpha.data_ptr<float>(),
        g_sky.data_ptr<float>(),
        use_bilagrid ? g_bg.data_ptr<float>() : nullptr,
        H, W, S, D, Hg, Wg,
        use_bilagrid, horizon_mask, horizon_low_z, horizon_high_z);
    return std::make_tuple(g_pred, g_alpha, g_sky, g_bg);
}

void masked_adam_step_cuda(
    torch::Tensor& param,
    const torch::Tensor& grad,
    torch::Tensor& exp_avg,
    torch::Tensor& exp_avg_sq,
    const torch::Tensor& vis_mask,
    float lr,
    float beta1,
    float beta2,
    float eps,
    int64_t step_t) {
    const int64_t N = vis_mask.size(0);
    const int64_t total = param.numel();
    const int64_t row_elems = total / N;
    const float bc1_inv = 1.0f / (1.0f - powf(beta1, static_cast<float>(step_t)));
    const float bc2_sqrt_inv = 1.0f / sqrtf(1.0f - powf(beta2, static_cast<float>(step_t)));
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    masked_adam_kernel<<<blocks, threads>>>(
        param.data_ptr<float>(),
        grad.data_ptr<float>(),
        exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(),
        vis_mask.data_ptr<bool>(),
        N, row_elems, lr, beta1, beta2, eps, bc1_inv, bc2_sqrt_inv);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_ssim_forward_cuda(const torch::Tensor& img1, const torch::Tensor& img2) {
    const int H = img1.size(0);
    const int W = img1.size(1);
    auto ssim_map = torch::empty_like(img1);
    auto dm_dmu1 = torch::empty_like(img1);
    auto dm_ds1 = torch::empty_like(img1);
    auto dm_ds12 = torch::empty_like(img1);
    const dim3 block(16, 16, 1);
    const dim3 grid((W + 15) / 16, (H + 15) / 16, 3);
    fused_ssim_fwd_kernel<<<grid, block>>>(
        img1.data_ptr<float>(), img2.data_ptr<float>(),
        ssim_map.data_ptr<float>(), dm_dmu1.data_ptr<float>(),
        dm_ds1.data_ptr<float>(), dm_ds12.data_ptr<float>(),
        H, W);
    return std::make_tuple(ssim_map, dm_dmu1, dm_ds1, dm_ds12);
}

torch::Tensor fused_ssim_backward_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& img1,
    const torch::Tensor& img2,
    const torch::Tensor& dm_dmu1,
    const torch::Tensor& dm_ds1,
    const torch::Tensor& dm_ds12) {
    const int H = img1.size(0);
    const int W = img1.size(1);
    auto grad_img1 = torch::empty_like(img1);
    const dim3 block(16, 16, 1);
    const dim3 grid((W + 15) / 16, (H + 15) / 16, 3);
    fused_ssim_bwd_kernel<<<grid, block>>>(
        grad_out.data_ptr<float>(), img1.data_ptr<float>(), img2.data_ptr<float>(),
        dm_dmu1.data_ptr<float>(), dm_ds1.data_ptr<float>(), dm_ds12.data_ptr<float>(),
        grad_img1.data_ptr<float>(), H, W);
    return grad_img1;
}
