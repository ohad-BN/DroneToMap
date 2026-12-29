#include "train/optimizer.h"

namespace d2m {
namespace {

constexpr int kThreads = 256;
constexpr float kBeta1 = 0.9f, kBeta2 = 0.999f, kEps = 1e-15f;

struct Adam {
    float c1, c2;  // 1 / (1 - beta^t)
};

Adam adam_at(int step) {
    return {static_cast<float>(1.0 / (1.0 - pow(0.9, step))), static_cast<float>(1.0 / (1.0 - pow(0.999, step)))};
}

__device__ float adam_step(float& m, float& v, float g, float lr, const Adam& a) {
    m = kBeta1 * m + (1.0f - kBeta1) * g;
    v = kBeta2 * v + (1.0f - kBeta2) * g * g;
    return lr * m * a.c1 / (sqrtf(v * a.c2) + kEps);
}

// Movement and decay of `missed` consecutive steps with zero gradient. The k-th moves by
// m beta1^k / sqrt(v beta2^k), so the moves form a geometric series.
struct Coast {
    float move, m, v;
};

__device__ Coast coast(int missed) {
    const float ratio = 0.9f / 0.99949987493746f;  // beta1 / sqrt(beta2)
    const float rk = powf(ratio, static_cast<float>(missed));
    return {ratio * (1.0f - rk) / (1.0f - ratio), powf(kBeta1, static_cast<float>(missed)),
            powf(kBeta2, static_cast<float>(missed))};
}

__device__ void coast_colour(float* p, float* m, float* v, const Coast& c, const Adam& a, float lr0, float lr_rest) {
    for (int k = 0; k < kColour; ++k) {
        if (m[k] == 0.0f) {
            v[k] *= c.v;
            continue;
        }
        p[k] -= (k < 3 ? lr0 : lr_rest) * c.move * m[k] * a.c1 / (sqrtf(v[k] * a.c2) + kEps);
        m[k] *= c.m;
        v[k] *= c.v;
    }
}

__device__ uint3 pcg3d(uint3 v) {
    v.x = v.x * 1664525u + 1013904223u;
    v.y = v.y * 1664525u + 1013904223u;
    v.z = v.z * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.x ^= v.x >> 16;
    v.y ^= v.y >> 16;
    v.z ^= v.z >> 16;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

__device__ void normal3(uint32_t a, uint32_t b, uint32_t seed, float out[3]) {
    const uint3 u = pcg3d(make_uint3(a, b, seed)), w = pcg3d(make_uint3(a ^ 0x9E3779B9u, b, seed + 1u));
    const float scale = 2.3283064365386963e-10f;
    const float r0 = sqrtf(-2.0f * logf((u.x + 0.5f) * scale)), r1 = sqrtf(-2.0f * logf((w.x + 0.5f) * scale));
    sincospif(2.0f * u.y * scale, &out[0], &out[1]);
    out[0] *= r0;
    out[1] *= r0;
    out[2] = r1 * cospif(2.0f * w.y * scale);
}

struct StoreView {
    float *geometry, *geometry_m, *geometry_v, *colour, *colour_m, *colour_v;
    int* colour_step;
    float *score, *score_weight;
    uint16_t* support;
    float* support_peak;
    int count;
};

StoreView view_of(SplatStore& s) {
    return {s.geometry.get(), s.geometry_m.get(), s.geometry_v.get(), s.colour.get(), s.colour_m.get(), s.colour_v.get(),
            s.colour_step.get(), s.score.get(), s.score_weight.get(), s.support.get(), s.support_peak.get(), s.count};
}

__global__ void update(
    StoreView s, Camera cam, UpdateSettings u, Adam adam, const int* ranks, const RasterSums* sums,
    const float4* rgb, const float2* error_sums, float* d_pose) {
    __shared__ float pose_sum[kThreads][6];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float pose[6] = {};
    if (i < s.count && !(u.visible_only && ranks[i] < 0)) {
        const size_t row = static_cast<size_t>(i) * kGeometry;
        float* p = s.geometry + row;
        float* m = s.geometry_m + row;
        float* v = s.geometry_v + row;
        float g[kGeometry] = {};
        const float opacity = sigmoid(p[10]);
        const int r = ranks[i];
        if (r >= 0) {
            const RasterSums sum = sums[r];
            Projection proj;
            project_splat(cam, p, proj);
            project_splat_backward(cam, proj, opacity, sum, g, pose);

            // Colour, before the centre moves.
            float d[3], b[16];
            view_direction(cam, p, d);
            sh_basis(u.sh_degree, d[0], d[1], d[2], b);
            const size_t crow = static_cast<size_t>(i) * kColour;
            float* c = s.colour + crow;
            float* cm = s.colour_m + crow;
            float* cv = s.colour_v + crow;
            const int missed = u.step - 1 - s.colour_step[i];
            if (missed > 0) coast_colour(c, cm, cv, coast(missed), adam, u.lr_sh0, u.lr_sh_rest);
            s.colour_step[i] = u.step;
            const float value[3] = {rgb[r].x, rgb[r].y, rgb[r].z};
            const int n = sh_count(u.sh_degree);
            for (int k = 0; k < n; ++k) {
                for (int j = 0; j < 3; ++j) {
                    const float grad = value[j] > 0.0f ? b[k] * sum.rgb[j] : 0.0f;
                    c[3 * k + j] -= adam_step(cm[3 * k + j], cv[3 * k + j], grad, k == 0 ? u.lr_sh0 : u.lr_sh_rest, adam);
                }
            }
            if (error_sums != nullptr) {
                const float2 e = error_sums[r];
                if (e.y > 0.0f) {
                    s.score[i] += u.total_error ? e.x : e.x / e.y;
                    s.score_weight[i] += 1.0f;
                }
                if (u.track_support) {
                    s.support_peak[i] = fmaxf(s.support_peak[i], e.y);
                    if (e.y >= fmaxf(u.support_pixels, 0.1f * s.support_peak[i]) && s.support[i] < 65535) ++s.support[i];
                }
            }
        }

        const float inv_n = 1.0f / s.count;
        const float sc[3] = {splat_scale(p[7]), splat_scale(p[8]), splat_scale(p[9])};
        g[10] += u.opacity_reg * inv_n * opacity * (1.0f - opacity);
        for (int k = 0; k < 3; ++k) {
            const float w = u.scale_reg + (sc[k] > 0.25f ? u.big_scale_reg : 0.0f);
            g[7 + k] += w * inv_n * (1.0f / 3.0f) * sc[k];
        }
        if (u.aniso_reg > 0.0f) {
            int hi = 0, lo = 0;
            for (int k = 1; k < 3; ++k) {
                if (sc[k] > sc[hi]) hi = k;
                if (sc[k] < sc[lo]) lo = k;
            }
            const float ratio = sc[hi] / fmaxf(sc[lo], 1e-6f);
            if (ratio > 10.0f) {
                g[7 + hi] += u.aniso_reg * inv_n * ratio;
                if (sc[lo] > 1e-6f) g[7 + lo] -= u.aniso_reg * inv_n * ratio;
            }
        }

        const float lr[kGeometry] = {u.lr_mean,  u.lr_mean,  u.lr_mean,  u.lr_quaternion, u.lr_quaternion, u.lr_quaternion,
                                     u.lr_quaternion, u.lr_scale, u.lr_scale, u.lr_scale, u.lr_opacity};
        for (int k = 0; k < kGeometry; ++k) p[k] -= adam_step(m[k], v[k], g[k], lr[k], adam);

        // Langevin noise (3DGS as MCMC): only nearly transparent splats wander.
        if (u.noise > 0.0f) {
            const float o = sigmoid(p[10]);
            const float gate = 1.0f / (1.0f + expf(100.0f * (o - 0.005f)));
            if (gate > 1e-6f) {
                float z[3], q[4], rot[9], local[3] = {};
                normal3(static_cast<uint32_t>(i), static_cast<uint32_t>(u.step), u.seed, z);
                float norm = 0.0f;
                for (int k = 0; k < 4; ++k) norm += p[3 + k] * p[3 + k];
                norm = 1.0f / fmaxf(sqrtf(norm), 1e-8f);
                for (int k = 0; k < 4; ++k) q[k] = p[3 + k] * norm;
                quat_to_matrix(q, rot);
                for (int k = 0; k < 3; ++k) {
                    const float e = splat_scale(p[7 + k]);
                    local[k] = e * e * (rot[k] * z[0] + rot[3 + k] * z[1] + rot[6 + k] * z[2]);
                }
                for (int k = 0; k < 3; ++k) {
                    p[k] += u.noise * gate * (rot[3 * k] * local[0] + rot[3 * k + 1] * local[1] + rot[3 * k + 2] * local[2]);
                }
            }
        }
    }

    for (int k = 0; k < 6; ++k) pose_sum[threadIdx.x][k] = pose[k];
    for (int half = kThreads / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half) {
            for (int k = 0; k < 6; ++k) pose_sum[threadIdx.x][k] += pose_sum[threadIdx.x + half][k];
        }
    }
    __syncthreads();
    if (threadIdx.x < 6 && pose_sum[0][threadIdx.x] != 0.0f) atomicAdd(d_pose + threadIdx.x, pose_sum[0][threadIdx.x]);
}

__global__ void flush(StoreView s, UpdateSettings u, Adam adam) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.count) return;
    const int missed = u.step - s.colour_step[i];
    if (missed <= 0) return;
    const size_t row = static_cast<size_t>(i) * kColour;
    coast_colour(s.colour + row, s.colour_m + row, s.colour_v + row, coast(missed), adam, u.lr_sh0, u.lr_sh_rest);
    s.colour_step[i] = u.step;
}

int blocks(int n) { return (n + kThreads - 1) / kThreads; }

}  // namespace

SplatStore::SplatStore(int n)
    : capacity(n),
      geometry(size_t(n) * kGeometry), geometry_m(size_t(n) * kGeometry), geometry_v(size_t(n) * kGeometry),
      colour(size_t(n) * kColour), colour_m(size_t(n) * kColour), colour_v(size_t(n) * kColour),
      colour_step(n), score(n), score_weight(n), support(n), support_peak(n) {
    geometry_m.fill_bytes(0, geometry_m.size());
    geometry_v.fill_bytes(0, geometry_v.size());
    colour_m.fill_bytes(0, colour_m.size());
    colour_v.fill_bytes(0, colour_v.size());
    colour_step.fill_bytes(0, n);
    score.fill_bytes(0, n);
    score_weight.fill_bytes(0, n);
    support.fill_bytes(0, n);
    support_peak.fill_bytes(0, n);
}

size_t SplatStore::memory_bytes() const {
    return 3 * (geometry.bytes() + colour.bytes()) + colour_step.bytes() + score.bytes() + score_weight.bytes() +
           support.bytes() + support_peak.bytes();
}

void update_splats(const Renderer& renderer, SplatStore& splats, const Camera& cam, const UpdateSettings& u,
                   bool with_error, float* d_pose) {
    check_cuda(cudaMemsetAsync(d_pose, 0, 6 * sizeof(float)), "cudaMemset");
    update<<<blocks(splats.count), kThreads>>>(
        view_of(splats), cam, u, adam_at(u.step), renderer.ranks(), renderer.sums(), renderer.colours(),
        with_error ? renderer.error_sums() : nullptr, d_pose);
    check_launch("update");
}

void flush_colour(SplatStore& splats, const UpdateSettings& u) {
    flush<<<blocks(splats.count), kThreads>>>(view_of(splats), u, adam_at(u.step));
    check_launch("flush");
}

}  // namespace d2m
