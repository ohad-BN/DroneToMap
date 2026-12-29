// Culling, depth order, and the per-tile splat lists.
//
// Splats are depth-sorted once. Intersections are then emitted in that order, so a stable sort on the
// tile index alone (about 12 bits) leaves every tile's list front to back.
#include "render/renderer.h"

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <cstring>
#include <utility>

namespace d2m {
namespace {

constexpr int kThreads = 256;

int blocks(int n) { return (n + kThreads - 1) / kThreads; }

// dense1.w: sigma at which the splat's alpha falls below kMinAlpha; negative when culled.
__global__ void cull(const float* geometry, int count, Camera cam, float4* dense0, float4* dense1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dense1[i].w = -1.0f;
    const float* g = geometry + static_cast<size_t>(i) * kGeometry;
    Projection p;
    if (!project_splat(cam, g, p)) return;
    const float opacity = sigmoid(g[10]) * p.compensation;
    if (!(opacity >= kMinAlpha)) return;
    const float cutoff = logf(opacity * (1.0f / kMinAlpha));
    const float rx = sqrtf(2.0f * cutoff * p.sxx), ry = sqrtf(2.0f * cutoff * p.syy);
    if (!(p.mx + rx > 0.0f && p.mx - rx < cam.width && p.my + ry > 0.0f && p.my - ry < cam.height)) return;
    dense0[i] = make_float4(p.mx, p.my, opacity, p.c.z);
    dense1[i] = make_float4(p.cxx, p.cxy, p.cyy, cutoff);
}

struct IsVisible {
    const float4* dense1;
    __device__ bool operator()(int i) const { return dense1[i].w >= 0.0f; }
};

__host__ __device__ uint32_t float_bits(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__global__ void make_depth_keys(const int* ids, int visible, const float4* dense0, float near_z, uint32_t* keys) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < visible) keys[r] = float_bits(dense0[ids[r]].w) - float_bits(near_z);
}

__global__ void gather(
    const int* ids, int visible, const float4* dense0, const float4* dense1, const float* geometry, const float* colour,
    Camera cam, int degree, int* ranks, float4* splat0, float4* splat1, float4* rgb) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= visible) return;
    const int i = ids[r];
    ranks[i] = r;
    splat0[r] = dense0[i];
    splat1[r] = dense1[i];
    float d[3], b[16];
    view_direction(cam, geometry + static_cast<size_t>(i) * kGeometry, d);
    sh_basis(degree, d[0], d[1], d[2], b);
    const float* sh = colour + static_cast<size_t>(i) * kColour;
    float c[3] = {0.5f, 0.5f, 0.5f};
    const int n = sh_count(degree);
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < 3; ++j) c[j] += b[k] * sh[3 * k + j];
    }
    rgb[r] = make_float4(fmaxf(c[0], 0.0f), fmaxf(c[1], 0.0f), fmaxf(c[2], 0.0f), 0.0f);
}

struct TileSpan {
    int x0, x1, y0, y1;  // half open
};

__device__ TileSpan tile_span(const float4& s0, const float4& s1, int tiles_x, int tiles_y) {
    // The covariance diagonal, recovered from its inverse.
    const float inv = 1.0f / (s1.x * s1.z - s1.y * s1.y);
    const float rx = sqrtf(2.0f * s1.w * s1.z * inv), ry = sqrtf(2.0f * s1.w * s1.x * inv);
    // Pixel centres are at half-integers, so a tile spans [16 t + 0.5, 16 t + 15.5].
    TileSpan t;
    t.x0 = max(0, static_cast<int>(floorf((s0.x - rx - 0.5f) / kTileSize)));
    t.y0 = max(0, static_cast<int>(floorf((s0.y - ry - 0.5f) / kTileSize)));
    t.x1 = min(tiles_x, static_cast<int>(floorf((s0.x + rx - 0.5f) / kTileSize)) + 1);
    t.y1 = min(tiles_y, static_cast<int>(floorf((s0.y + ry - 0.5f) / kTileSize)) + 1);
    return t;
}

// Whether sigma <= cutoff somewhere among the tile's pixel centres' bounding box. The quadratic form is
// convex, so its minimum over a box that excludes the centre lies on an edge that faces the centre.
__device__ bool touches(const float4& s0, const float4& s1, int tx, int ty) {
    const float x0 = tx * kTileSize + 0.5f - s0.x, x1 = x0 + (kTileSize - 1);
    const float y0 = ty * kTileSize + 0.5f - s0.y, y1 = y0 + (kTileSize - 1);
    const float ex = clampf(0.0f, x0, x1), ey = clampf(0.0f, y0, y1);
    if (ex == 0.0f && ey == 0.0f) return true;
    const float limit = 2.0f * s1.w * 1.0001f + 1e-3f;
    if (ex != 0.0f) {
        const float y = clampf(-s1.y * ex / s1.z, y0, y1);
        if (s1.x * ex * ex + 2.0f * s1.y * ex * y + s1.z * y * y <= limit) return true;
    }
    if (ey != 0.0f) {
        const float x = clampf(-s1.y * ey / s1.x, x0, x1);
        if (s1.x * x * x + 2.0f * s1.y * x * ey + s1.z * ey * ey <= limit) return true;
    }
    return false;
}

// With offsets == nullptr, writes each splat's tile count; otherwise writes its (tile, rank) pairs.
__global__ void visit_tiles(
    int visible, const float4* splat0, const float4* splat1, int tiles_x, int tiles_y, const uint8_t* active,
    int* counts, const int* offsets, uint16_t* tiles, int* ranks) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r > visible) return;
    if (r == visible) {  // sentinel, so the exclusive scan ends with the total
        if (offsets == nullptr) counts[r] = 0;
        return;
    }
    const float4 s0 = splat0[r], s1 = splat1[r];
    const TileSpan span = tile_span(s0, s1, tiles_x, tiles_y);
    int n = 0;
    const int base = offsets != nullptr ? offsets[r] : 0;
    for (int ty = span.y0; ty < span.y1; ++ty) {
        for (int tx = span.x0; tx < span.x1; ++tx) {
            const int tile = ty * tiles_x + tx;
            if (active != nullptr && active[tile] == 0) continue;
            if (!touches(s0, s1, tx, ty)) continue;
            if (offsets != nullptr) {
                tiles[base + n] = static_cast<uint16_t>(tile);
                ranks[base + n] = r;
            }
            ++n;
        }
    }
    if (offsets == nullptr) counts[r] = n;
}

__global__ void find_tile_offsets(const uint16_t* sorted, int total, int tile_count, int* offsets) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t > tile_count) return;
    int lo = 0, hi = total;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (sorted[mid] < t) lo = mid + 1;
        else hi = mid;
    }
    offsets[t] = lo;
}

int bits_for(uint32_t max_value) {
    int bits = 1;
    while (bits < 32 && (max_value >> bits) != 0) ++bits;
    return bits;
}

template <class F>
void with_temp(DeviceBuffer<char>& temp, const char* what, F&& call) {
    size_t bytes = 0;
    check_cuda(call(nullptr, bytes), what);
    temp.reserve(bytes > 0 ? bytes : 1);
    bytes = temp.size();
    check_cuda(call(temp.get(), bytes), what);
}

int read_int(const int* device) {
    int v = 0;
    check_cuda(cudaMemcpy(&v, device, sizeof(int), cudaMemcpyDeviceToHost), "read count");
    return v;
}

}  // namespace

void Renderer::bin(const Camera& cam, const uint8_t* active_tiles) {
    const int tiles_x = (cam.width + kTileSize - 1) / kTileSize, tiles_y = (cam.height + kTileSize - 1) / kTileSize;
    const int tile_count = tiles_x * tiles_y;
    tile_offsets_.reserve(tile_count + 1);
    if (visible_ == 0) {
        intersections_ = 0;
        tile_offsets_.fill_bytes(0, tile_count + 1);
        return;
    }
    bin_offsets_.reserve(visible_ + 1);
    visit_tiles<<<blocks(visible_ + 1), kThreads>>>(
        visible_, splat0_.get(), splat1_.get(), tiles_x, tiles_y, active_tiles, bin_offsets_.get(), nullptr, nullptr, nullptr);
    check_launch("visit_tiles");
    with_temp(temp_, "scan tile counts", [&](void* t, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(t, bytes, bin_offsets_.get(), bin_offsets_.get(), visible_ + 1);
    });
    const int total = read_int(bin_offsets_.get() + visible_);
    intersections_ = total;
    if (total == 0) {
        tile_offsets_.fill_bytes(0, tile_count + 1);
        return;
    }
    if (static_cast<size_t>(total) > tile_keys_.size()) {
        const size_t room = static_cast<size_t>(total) + total / 4;
        tile_keys_.reserve(room);
        tile_keys_alt_.reserve(room);
        tile_ranks_.reserve(room);
        tile_ranks_alt_.reserve(room);
    }
    visit_tiles<<<blocks(visible_ + 1), kThreads>>>(
        visible_, splat0_.get(), splat1_.get(), tiles_x, tiles_y, active_tiles, nullptr, bin_offsets_.get(),
        tile_keys_.get(), tile_ranks_.get());
    check_launch("visit_tiles");

    cub::DoubleBuffer<uint16_t> keys(tile_keys_.get(), tile_keys_alt_.get());
    cub::DoubleBuffer<int> values(tile_ranks_.get(), tile_ranks_alt_.get());
    with_temp(temp_, "sort tiles", [&](void* t, size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(t, bytes, keys, values, total, 0, bits_for(tile_count - 1));
    });
    tile_ranks_sorted_ = values.Current();
    find_tile_offsets<<<blocks(tile_count + 1), kThreads>>>(keys.Current(), total, tile_count, tile_offsets_.get());
    check_launch("find_tile_offsets");
}

namespace detail {
void rasterize(const Camera& cam, const float4* splat0, const float4* splat1, const float4* colour,
               const int* tile_offsets, const int* tile_ranks, float* rgb, float* alpha);
}

void Renderer::render(const SplatParams& s, const Camera& cam, int sh_degree, const uint8_t* active_tiles,
                      float* rgb, float* alpha) {
    width_ = cam.width;
    height_ = cam.height;
    dense0_.reserve(s.count);
    dense1_.reserve(s.count);
    ranks_.reserve(s.count);
    ids_.reserve(s.count);
    ids_alt_.reserve(s.count);
    counters_.reserve(4);
    ranks_.fill_bytes(0xFF, s.count);

    cull<<<blocks(s.count), kThreads>>>(s.geometry, s.count, cam, dense0_.get(), dense1_.get());
    check_launch("cull");
    with_temp(temp_, "select visible", [&](void* t, size_t& bytes) {
        return cub::DeviceSelect::If(t, bytes, thrust::counting_iterator<int>(0), ids_.get(), counters_.get(), s.count,
                                     IsVisible{dense1_.get()});
    });
    visible_ = read_int(counters_.get());

    if (visible_ > 0) {
        if (static_cast<size_t>(visible_) > splat0_.size()) {
            const size_t room = visible_ + visible_ / 4;
            splat0_.reserve(room);
            splat1_.reserve(room);
            colour_.reserve(room);
            depth_keys_.reserve(room);
            depth_keys_alt_.reserve(room);
        }
        make_depth_keys<<<blocks(visible_), kThreads>>>(ids_.get(), visible_, dense0_.get(), cam.near_z, depth_keys_.get());
        check_launch("make_depth_keys");
        const uint32_t range = float_bits(cam.far_z) - float_bits(cam.near_z);
        cub::DoubleBuffer<uint32_t> keys(depth_keys_.get(), depth_keys_alt_.get());
        cub::DoubleBuffer<int> values(ids_.get(), ids_alt_.get());
        with_temp(temp_, "sort depths", [&](void* t, size_t& bytes) {
            return cub::DeviceRadixSort::SortPairs(t, bytes, keys, values, visible_, 0, bits_for(range));
        });
        if (values.Current() != ids_.get()) std::swap(ids_, ids_alt_);
        gather<<<blocks(visible_), kThreads>>>(
            ids_.get(), visible_, dense0_.get(), dense1_.get(), s.geometry, s.colour, cam, sh_degree, ranks_.get(),
            splat0_.get(), splat1_.get(), colour_.get());
        check_launch("gather");
    }
    bin(cam, active_tiles);
    detail::rasterize(cam, splat0_.get(), splat1_.get(), colour_.get(), tile_offsets_.get(), tile_ranks_sorted_, rgb, alpha);
}

size_t Renderer::memory_bytes() const {
    return dense0_.bytes() + dense1_.bytes() + ranks_.bytes() + ids_.bytes() + ids_alt_.bytes() + depth_keys_.bytes() +
           depth_keys_alt_.bytes() + splat0_.bytes() + splat1_.bytes() + colour_.bytes() + tile_offsets_.bytes() +
           bin_offsets_.bytes() + tile_keys_.bytes() + tile_keys_alt_.bytes() + tile_ranks_.bytes() +
           tile_ranks_alt_.bytes() + temp_.bytes() + sums_.bytes() + error_sums_.bytes();
}

}  // namespace d2m
