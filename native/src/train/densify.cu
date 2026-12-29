#include "train/densify.h"

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace d2m {
namespace {

constexpr int kThreads = 256;
int blocks(int n) { return (n + kThreads - 1) / kThreads; }

__device__ float uniform(uint32_t i, uint32_t seed) {
    uint32_t x = i * 747796405u + seed * 2891336453u + 1u;
    x = ((x >> ((x >> 28) + 4u)) ^ x) * 277803737u;
    x = (x >> 22) ^ x;
    x = x * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28) + 4u)) ^ x) * 277803737u;
    x = (x >> 22) ^ x;
    return (x + 0.5f) * 2.3283064365386963e-10f;
}

__device__ float logit(float p) { return logf(p / (1.0f - p)); }

struct Rows {
    float *geometry, *geometry_m, *geometry_v, *colour, *colour_m, *colour_v;
    int* colour_step;
    float *score, *score_weight;
};

Rows rows_of(SplatStore& s) {
    return {s.geometry.get(), s.geometry_m.get(), s.geometry_v.get(), s.colour.get(), s.colour_m.get(), s.colour_v.get(),
            s.colour_step.get(), s.score.get(), s.score_weight.get()};
}

// Restarts Adam for splat `to`, a copy of splat `from`. Its momentum always starts at zero.
__device__ void restart(const Rows& r, int from, int to, bool inherit) {
    const size_t gt = static_cast<size_t>(to) * kGeometry, gf = static_cast<size_t>(from) * kGeometry;
    const size_t ct = static_cast<size_t>(to) * kColour, cf = static_cast<size_t>(from) * kColour;
    for (int k = 0; k < kGeometry; ++k) {
        r.geometry_m[gt + k] = 0.0f;
        r.geometry_v[gt + k] = inherit ? r.geometry_v[gf + k] : 0.0f;
    }
    for (int k = 0; k < kColour; ++k) {
        r.colour_m[ct + k] = 0.0f;
        r.colour_v[ct + k] = inherit ? r.colour_v[cf + k] : 0.0f;
    }
}

// flags: 1 for splats to recycle. weights: how much a splat wants to be a source.
__global__ void weigh(Rows r, int count, RefineSettings s, float* weights, uint8_t* flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float opacity = sigmoid(r.geometry[static_cast<size_t>(i) * kGeometry + 10]);
    const bool dead = !(opacity > s.min_opacity);
    flags[i] = dead;
    float w = opacity;
    if (s.use_score) {
        const float mean = r.score_weight[i] > 0.0f ? r.score[i] / r.score_weight[i] : 0.0f;
        w = powf(fmaxf(mean, 0.0f), s.score_power);
    }
    weights[i] = dead || !(w > 0.0f) ? 0.0f : w;
}

constexpr int kRelocated = 1 << 30;  // flag in `uses`: the source of a recycled splat, not only of new ones

__global__ void draw(const double* cdf, int count, int draws, uint32_t seed, int dead_count, int* picks, int* uses) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= draws) return;
    // Stratified, so the picks follow the weights closely.
    const double u = (j + static_cast<double>(uniform(j, seed))) / draws * cdf[count - 1];
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (cdf[mid] <= u) lo = mid + 1;
        else hi = mid;
    }
    picks[j] = lo;
    atomicAdd(uses + lo, 1);
    if (j < dead_count) atomicOr(uses + lo, kRelocated);
}

// Eq. 9 of "3D Gaussian Splatting as Markov Chain Monte Carlo": n stacked copies that render like one splat.
__global__ void stack_sources(Rows r, int count, const int* uses, float min_opacity, int state) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || uses[i] == 0) return;
    const int n = min((uses[i] & ~kRelocated) + 1, 32);
    float* p = r.geometry + static_cast<size_t>(i) * kGeometry;
    const float opacity = sigmoid(p[10]);
    const double o = 1.0 - pow(1.0 - static_cast<double>(opacity), 1.0 / n);
    double denominator = 0.0;
    for (int a = 1; a <= n; ++a) {
        double term = o;  // C(a - 1, k) (-1)^k o^(k + 1)
        for (int k = 0; k < a; ++k) {
            denominator += term / sqrt(static_cast<double>(k + 1));
            term *= -o * (a - 1 - k) / (k + 1);
        }
    }
    const float shrink = logf(static_cast<float>(opacity / denominator));
    for (int k = 0; k < 3; ++k) p[7 + k] += shrink;
    p[10] = logit(fminf(fmaxf(static_cast<float>(o), min_opacity), 1.0f - 1e-6f));
    if (state != 2 || (uses[i] & kRelocated)) restart(r, i, i, state == 1);
}

__device__ void copy_row(const Rows& r, int from, int to) {
    for (int k = 0; k < kGeometry; ++k) {
        r.geometry[static_cast<size_t>(to) * kGeometry + k] = r.geometry[static_cast<size_t>(from) * kGeometry + k];
    }
    for (int k = 0; k < kColour; ++k) {
        r.colour[static_cast<size_t>(to) * kColour + k] = r.colour[static_cast<size_t>(from) * kColour + k];
    }
    r.colour_step[to] = r.colour_step[from];
}

__global__ void copy_stacked(Rows r, const int* picks, const int* dead, int dead_count, int first_new, int draws, int state) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= draws) return;
    const int to = j < dead_count ? dead[j] : first_new + (j - dead_count);
    copy_row(r, picks[j], to);
    if (state != 2 || j >= dead_count) restart(r, picks[j], to, state == 1);
}

// Each pick is used once, so sources and destinations never overlap.
__global__ void split_long_axis(Rows r, const int* picks, const int* dead, int dead_count, int first_new, int draws, RefineSettings s) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= draws) return;
    const int from = picks[j];
    const int to = j < dead_count ? dead[j] : first_new + (j - dead_count);
    float* p = r.geometry + static_cast<size_t>(from) * kGeometry;
    int axis = 0;
    for (int k = 1; k < 3; ++k) {
        if (p[7 + k] > p[7 + axis]) axis = k;
    }
    float q[4], rot[9], norm = 0.0f;
    for (int k = 0; k < 4; ++k) norm += p[3 + k] * p[3 + k];
    norm = 1.0f / fmaxf(sqrtf(norm), 1e-8f);
    for (int k = 0; k < 4; ++k) q[k] = p[3 + k] * norm;
    quat_to_matrix(q, rot);
    const float reach = s.split_offset * splat_scale(p[7 + axis]);
    for (int k = 0; k < 3; ++k) p[7 + k] += logf(k == axis ? s.split_long : s.split_short);
    p[10] = logit(fminf(fmaxf(sigmoid(p[10]) * s.split_opacity, s.min_opacity * 1.01f), 1.0f - 1e-6f));
    copy_row(r, from, to);
    float* child = r.geometry + static_cast<size_t>(to) * kGeometry;
    for (int k = 0; k < 3; ++k) {
        p[k] += reach * rot[3 * k + axis];
        child[k] -= reach * rot[3 * k + axis];
    }
    restart(r, from, to, s.state == 1);
    restart(r, from, from, s.state == 1);
}

// Weighted sampling without replacement: the largest log(weight) + Gumbel noise win.
__global__ void gumbel_keys(int count, uint32_t seed, float* weights, int* index) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    index[i] = i;
    weights[i] = weights[i] > 0.0f ? logf(weights[i]) - logf(-logf(uniform(i, seed))) : -INFINITY;
}

__global__ void near_cameras(float* geometry, int count, const float* centres, int centre_count, float limit2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float* p = geometry + static_cast<size_t>(i) * kGeometry;
    for (int c = 0; c < centre_count; ++c) {
        const float dx = p[0] - centres[3 * c], dy = p[1] - centres[3 * c + 1], dz = p[2] - centres[3 * c + 2];
        if (dx * dx + dy * dy + dz * dz < limit2) {
            p[10] = -10.0f;
            return;
        }
    }
}

__global__ void mark_kept(const float* geometry, const uint16_t* support, int count, Densifier::PruneSettings s, uint8_t* flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float* p = geometry + static_cast<size_t>(i) * kGeometry;
    const float hi = fmaxf(p[7], fmaxf(p[8], p[9])), lo = fminf(p[7], fminf(p[8], p[9]));
    bool finite = true;
    for (int k = 0; k < kGeometry; ++k) finite = finite && isfinite(p[k]);
    flags[i] = finite && support[i] >= s.min_views && sigmoid(p[10]) >= s.min_opacity && hi - lo <= logf(s.max_anisotropy);
}

__global__ void pack(const float* geometry, const float* colour, const int* kept, int n, float* out_geometry, float* out_colour) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const size_t i = kept[j];
    for (int k = 0; k < kGeometry; ++k) out_geometry[static_cast<size_t>(j) * kGeometry + k] = geometry[i * kGeometry + k];
    for (int k = 0; k < kColour; ++k) out_colour[static_cast<size_t>(j) * kColour + k] = colour[i * kColour + k];
}

template <class F>
void with_temp(DeviceBuffer<char>& temp, const char* what, F&& call) {
    size_t bytes = 0;
    check_cuda(call(nullptr, bytes), what);
    temp.reserve(bytes > 0 ? bytes : 1);
    bytes = temp.size();
    check_cuda(call(temp.get(), bytes), what);
}

template <class T>
T read_one(const T* device) {
    T v{};
    check_cuda(cudaMemcpy(&v, device, sizeof(T), cudaMemcpyDeviceToHost), "read value");
    return v;
}

struct Positive {
    __device__ int operator()(float v) const { return v > 0.0f; }
};

}  // namespace

RefineResult Densifier::refine(SplatStore& s, const RefineSettings& u) {
    const int n = s.count;
    weights_.reserve(s.capacity);
    flags_.reserve(s.capacity);
    picks_.reserve(s.capacity);
    dead_.reserve(s.capacity);
    count_.reserve(1);
    const Rows rows = rows_of(s);
    weigh<<<blocks(n), kThreads>>>(rows, n, u, weights_.get(), flags_.get());
    check_launch("weigh");
    with_temp(temp_, "select dead", [&](void* t, size_t& bytes) {
        return cub::DeviceSelect::Flagged(t, bytes, thrust::counting_iterator<int>(0), flags_.get(), dead_.get(), count_.get(), n);
    });
    const int dead = read_one(count_.get());
    const int added = std::max(0, std::min(u.target_count, s.capacity) - n);
    int draws = dead + added;
    if (draws == 0 || dead == n) return {0, 0};

    if (u.mode == SplitMode::kStack) {
        cdf_.reserve(s.capacity);
        uses_.reserve(s.capacity);
        with_temp(temp_, "sum weights", [&](void* t, size_t& bytes) {
            return cub::DeviceScan::InclusiveScan(t, bytes, weights_.get(), cdf_.get(), cub::Sum{}, n);
        });
        if (!(read_one(cdf_.get() + n - 1) > 0.0)) return {0, 0};
        uses_.fill_bytes(0, n);
        draw<<<blocks(draws), kThreads>>>(cdf_.get(), n, draws, u.seed, dead, picks_.get(), uses_.get());
        stack_sources<<<blocks(n), kThreads>>>(rows, n, uses_.get(), u.min_opacity, u.state);
        copy_stacked<<<blocks(draws), kThreads>>>(rows, picks_.get(), dead_.get(), dead, n, draws, u.state);
        check_launch("copy_stacked");
    } else {
        keys_alt_.reserve(s.capacity);
        picks_alt_.reserve(s.capacity);
        auto positive = thrust::make_transform_iterator(weights_.get(), Positive{});
        with_temp(temp_, "count sources", [&](void* t, size_t& bytes) {
            return cub::DeviceReduce::Sum(t, bytes, positive, count_.get(), n);
        });
        draws = std::min(draws, read_one(count_.get()));
        if (draws == 0) return {0, 0};
        gumbel_keys<<<blocks(n), kThreads>>>(n, u.seed, weights_.get(), picks_.get());
        cub::DoubleBuffer<float> keys(weights_.get(), keys_alt_.get());
        cub::DoubleBuffer<int> values(picks_.get(), picks_alt_.get());
        with_temp(temp_, "sort sources", [&](void* t, size_t& bytes) {
            return cub::DeviceRadixSort::SortPairsDescending(t, bytes, keys, values, n);
        });
        split_long_axis<<<blocks(draws), kThreads>>>(rows, values.Current(), dead_.get(), dead, n, draws, u);
        check_launch("split_long_axis");
    }
    const int recycled = std::min(dead, draws), grown = draws - recycled;
    s.count = n + grown;
    s.score.fill_bytes(0, s.count);
    s.score_weight.fill_bytes(0, s.count);
    return {recycled, grown};
}

void Densifier::clear_near_cameras(SplatStore& s, const float* centres, int centre_count, float distance) {
    near_cameras<<<blocks(s.count), kThreads>>>(s.geometry.get(), s.count, centres, centre_count, distance * distance);
    check_launch("near_cameras");
}

int Densifier::prune(SplatStore& s, const PruneSettings& u) {
    flags_.reserve(s.capacity);
    picks_.reserve(s.capacity);
    count_.reserve(1);
    mark_kept<<<blocks(s.count), kThreads>>>(s.geometry.get(), s.support.get(), s.count, u, flags_.get());
    check_launch("mark_kept");
    with_temp(temp_, "select kept", [&](void* t, size_t& bytes) {
        return cub::DeviceSelect::Flagged(t, bytes, thrust::counting_iterator<int>(0), flags_.get(), picks_.get(), count_.get(), s.count);
    });
    const int kept = read_one(count_.get());
    if (kept < std::max(100, s.count / 20)) throw std::runtime_error("pruning would remove nearly every splat");
    pack<<<blocks(kept), kThreads>>>(s.geometry.get(), s.colour.get(), picks_.get(), kept, s.geometry_m.get(), s.colour_m.get());
    check_launch("pack");
    std::swap(s.geometry, s.geometry_m);
    std::swap(s.colour, s.colour_m);
    s.count = kept;
    s.geometry_m.fill_bytes(0, s.geometry_m.size());
    s.geometry_v.fill_bytes(0, s.geometry_v.size());
    s.colour_m.fill_bytes(0, s.colour_m.size());
    s.colour_v.fill_bytes(0, s.colour_v.size());
    s.colour_step.fill_bytes(0, s.colour_step.size());
    return kept;
}

}  // namespace d2m
