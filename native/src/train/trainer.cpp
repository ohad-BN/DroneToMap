#include "train/trainer.h"

#include "d2m/native.h"
#include "render/renderer.h"
#include "train/densify.h"
#include "train/image_ops.h"
#include "train/image_stream.h"
#include "train/optimizer.h"
#include "train/scene.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <variant>

namespace d2m {

void TrainConfig::set(const std::string& name, const std::string& value) {
    const std::map<std::string, std::variant<int*, float*>> fields = {
#define F(x) {#x, &x}
        F(iters), F(max_splats), F(sh_ramp), F(half_until), F(seed), F(shuffle), F(lambda_ssim), F(lr_mean), F(lr_mean_end),
        F(lr_quaternion), F(lr_scale), F(lr_opacity), F(lr_sh0), F(lr_sh_rest), F(lr_exposure), F(lr_pose), F(lr_decay),
        F(pose_start), F(opacity_reg), F(scale_reg), F(big_scale_reg), F(aniso_reg), F(noise), F(visible_only), F(exposure_identity),
        F(exposure_offdiag), F(exposure_anchor), F(refine_start), F(refine_stop), F(refine_every), F(growth),
        F(min_opacity), F(split), F(error_score), F(score_power), F(inherit_state), F(split_offset), F(split_long), F(split_short),
        F(split_opacity), F(camera_clearance), F(prune_at), F(support_steps), F(prune_views), F(support_pixels),
        F(prune_aniso), F(polish_lr_mean), F(polish_lr_mean_end), F(polish_lr_decay),
#undef F
    };
    const auto it = fields.find(name);
    if (it == fields.end()) throw std::invalid_argument("unknown setting: " + name);
    size_t used = 0;
    try {
        std::visit([&](auto* field) {
            if constexpr (std::is_same_v<decltype(field), int*>) *field = std::stoi(value, &used);
            else *field = std::stof(value, &used);
        }, it->second);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != value.size()) throw std::invalid_argument("invalid value for " + name + ": " + value);
}

namespace {

using Clock = std::chrono::steady_clock;

float lerp_log(float a, float b, float t) { return a * std::pow(b / a, t); }

// Adam on small host arrays, for the per-image parameters.
class HostAdam {
public:
    HostAdam(size_t n, float eps = 1e-15f) : m_(n), v_(n), eps_(eps) {}
    void step(std::vector<float>& p, const std::vector<float>& g, float lr) {
        ++t_;
        const float c1 = static_cast<float>(1.0 / (1.0 - std::pow(0.9, t_)));
        const float c2 = static_cast<float>(1.0 / (1.0 - std::pow(0.999, t_)));
        for (size_t i = 0; i < p.size(); ++i) {
            m_[i] = 0.9f * m_[i] + 0.1f * g[i];
            v_[i] = 0.999f * v_[i] + 0.001f * g[i] * g[i];
            p[i] -= lr * m_[i] * c1 / (std::sqrt(v_[i] * c2) + eps_);
        }
    }

private:
    std::vector<float> m_, v_;
    float eps_;
    int t_ = 0;
};

void multiply(const float a[9], const float b[9], float out[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) out[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    }
}

void rotate(const float a[9], const float v[3], float out[3]) {
    for (int i = 0; i < 3; ++i) out[i] = a[3 * i] * v[0] + a[3 * i + 1] * v[1] + a[3 * i + 2] * v[2];
}

void rodrigues(const float w[3], float r[9]) {
    const float t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2], t = std::sqrt(t2);
    const float s = t < 1e-4f ? 1.0f - t2 / 6.0f : std::sin(t) / t;
    const float c = t < 1e-4f ? 0.5f - t2 / 24.0f : (1.0f - std::cos(t)) / t2;
    const float k[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    float kk[9];
    multiply(k, k, kk);
    for (int i = 0; i < 9; ++i) r[i] = (i % 4 == 0 ? 1.0f : 0.0f) + s * k[i] + c * kk[i];
}

// Affine colour correction of each lens image, and small corrections of each lens pose.
class LensParameters {
public:
    LensParameters(const Scene& scene, const TrainConfig& config)
        : scene_(scene), config_(config), lenses_(scene.lens_w2c.size()), exposure(12 * lenses_), pose(6 * lenses_),
          d_exposure_(12 * lenses_), d_pose_(6 * lenses_), adam_exposure_(12 * lenses_), adam_pose_(6 * lenses_) {
        for (size_t i = 0; i < lenses_; ++i) exposure[12 * i] = exposure[12 * i + 4] = exposure[12 * i + 8] = 1.0f;
    }

    Camera camera(const Scene::View& view, bool half) const {
        Camera cam{};
        const auto& w2c = scene_.lens_w2c[view.lens];
        const auto& crop = scene_.crop_rotation[view.crop];
        const float* d = &pose[6 * static_cast<size_t>(view.lens)];
        float delta[9], r[9], t[3];
        rodrigues(d, delta);
        multiply(delta, w2c.data(), r);
        rotate(delta, w2c.data() + 9, t);
        for (int i = 0; i < 3; ++i) t[i] += d[3 + i];
        multiply(crop.data(), r, cam.r);
        rotate(crop.data(), t, cam.t);
        const float s = half ? 0.5f : 1.0f;
        cam.fx = scene_.fx * s;
        cam.fy = scene_.fy * s;
        cam.cx = scene_.cx * s;
        cam.cy = scene_.cy * s;
        cam.width = half ? scene_.width / 2 : scene_.width;
        cam.height = half ? scene_.height / 2 : scene_.height;
        cam.near_z = 0.1f;
        cam.far_z = 1000.0f;
        return cam;
    }

    void update_exposure(int lens, const float g[12]) {
        std::fill(d_exposure_.begin(), d_exposure_.end(), 0.0f);
        float mean[12] = {};
        for (size_t i = 0; i < exposure.size(); ++i) mean[i % 12] += exposure[i];
        for (float& v : mean) v /= static_cast<float>(lenses_);
        for (int k = 0; k < 12; ++k) {
            const float identity = k % 4 == 0 && k < 9 ? 1.0f : 0.0f, n = k < 9 ? 9.0f : 3.0f;
            const float pull = config_.exposure_anchor * 2.0f * (mean[k] - identity) / n / static_cast<float>(lenses_);
            for (size_t i = 0; i < lenses_; ++i) d_exposure_[12 * i + k] = pull;
            const size_t j = 12 * static_cast<size_t>(lens) + k;
            d_exposure_[j] += g[k] + config_.exposure_identity * 2.0f * (exposure[j] - identity) / n;
            if (k < 9 && k % 4 != 0) d_exposure_[j] += config_.exposure_offdiag * 2.0f * exposure[j];
        }
        adam_exposure_.step(exposure, d_exposure_, config_.lr_exposure);
    }

    void update_pose(const Scene::View& view, const float g[6], float lr) {
        std::fill(d_pose_.begin(), d_pose_.end(), 0.0f);
        const auto& r = scene_.crop_rotation[view.crop];
        const size_t j = 6 * static_cast<size_t>(view.lens);
        for (int i = 0; i < 3; ++i) {
            d_pose_[j + i] = r[i] * g[0] + r[3 + i] * g[1] + r[6 + i] * g[2];
            d_pose_[j + 3 + i] = r[i] * g[3] + r[3 + i] * g[4] + r[6 + i] * g[5];
        }
        adam_pose_.step(pose, d_pose_, lr);
    }

private:
    const Scene& scene_;
    const TrainConfig& config_;
    size_t lenses_;

public:
    std::vector<float> exposure, pose;  // [lenses, 12], [lenses, 6]

private:
    std::vector<float> d_exposure_, d_pose_;
    HostAdam adam_exposure_, adam_pose_;
};

std::vector<int> draw_views(const Scene& scene, int n, int seed, bool shuffle) {
    std::vector<int> order(n);
    if (!shuffle) {
        for (int i = 0; i < n; ++i) order[i] = i % static_cast<int>(scene.views.size());
        return order;
    }
    std::vector<double> weights;
    for (const auto& v : scene.views) weights.push_back(v.weight);
    std::mt19937 rng(static_cast<unsigned>(seed));
    std::discrete_distribution<int> pick(weights.begin(), weights.end());
    for (int& i : order) i = pick(rng);
    return order;
}

struct Masks {
    DeviceBuffer<uint8_t> pixels, tiles;
    std::vector<int64_t> valid;
    size_t pixel_stride = 0, tile_stride = 0;

    Masks(const Scene& scene, bool half) {
        const int w = half ? scene.width / 2 : scene.width, h = half ? scene.height / 2 : scene.height;
        const int step = half ? 2 : 1;
        const size_t crops = scene.crop_rotation.size();
        pixel_stride = static_cast<size_t>(w) * h;
        tile_stride = static_cast<size_t>((w + kTileSize - 1) / kTileSize) * ((h + kTileSize - 1) / kTileSize);
        std::vector<uint8_t> host(pixel_stride * crops);
        for (size_t c = 0; c < crops; ++c) {
            const uint8_t* full = scene.crop_masks.data() + c * scene.width * scene.height;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    bool ok = true;
                    for (int dy = 0; dy < step; ++dy) {
                        for (int dx = 0; dx < step; ++dx) ok = ok && full[(y * step + dy) * scene.width + x * step + dx] != 0;
                    }
                    host[c * pixel_stride + static_cast<size_t>(y) * w + x] = ok;
                }
            }
        }
        pixels.reserve(host.size());
        tiles.reserve(tile_stride * crops);
        check_cuda(cudaMemcpy(pixels.get(), host.data(), host.size(), cudaMemcpyHostToDevice), "upload masks");
        for (size_t c = 0; c < crops; ++c) valid.push_back(find_active_tiles(mask(c), w, h, tiles.get() + c * tile_stride));
    }
    const uint8_t* mask(size_t crop) const { return pixels.get() + crop * pixel_stride; }
    const uint8_t* active(size_t crop) const { return tiles.get() + crop * tile_stride; }
};

// What the GPU reports after each step, read by the host one step later.
struct Readback {
    float pose[6], exposure[12], loss[3];
};

size_t free_memory() {
    size_t free = 0, total = 0;
    check_cuda(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    return free;
}

class Trainer {
public:
    Trainer(const Scene& scene, const TrainConfig& config)
        : scene_(scene), config_(config), free_at_start_(free_memory()), lens_(scene, config), splats_(std::max(config.max_splats, scene.splats)),
          full_(scene, false), half_(scene, true) {
        const size_t pixels = static_cast<size_t>(scene.width) * scene.height;
        image_.reserve(3 * pixels);
        image_half_.reserve(3 * pixels / 4);
        for (auto* b : {&target_, &rgb_, &corrected_, &d_rgb_}) b->reserve(3 * pixels);
        alpha_.reserve(pixels);
        error_.reserve(pixels);
        scratch_.reserve(d2m_photometric_loss_scratch_bytes(scene.width, scene.height));
        report_.reserve(1);
        centres_.reserve(scene.camera_centres.size());
        upload(centres_, scene.camera_centres);
        upload(splats_.geometry, scene.geometry);
        upload(splats_.colour, scene.colour);
        splats_.count = scene.splats;
        check_cuda(cudaMallocHost(&readback_, sizeof(Readback)), "cudaMallocHost");
    }
    ~Trainer() { cudaFreeHost(readback_); }
    Trainer(const Trainer&) = delete;
    Trainer& operator=(const Trainer&) = delete;

    void run() {
        const auto order = draw_views(scene_, config_.iters, config_.seed, config_.shuffle != 0);
        ImageStream images(scene_, order);
        const auto start = Clock::now();
        for (int i = 0; i < config_.iters; ++i) {
            step(i, scene_.views[order[i]], images);
            if ((i + 1) % 500 == 0 || i + 1 == config_.iters) report(i + 1, start);
        }
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        absorb_readback();
        flush_colour(splats_, last_update_);
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        seconds_ = std::chrono::duration<float>(Clock::now() - start).count();
    }

    void save(const std::string& path) const {
        std::vector<float> geometry(static_cast<size_t>(splats_.count) * kGeometry);
        std::vector<float> colour(static_cast<size_t>(splats_.count) * kColour);
        check_cuda(cudaMemcpy(geometry.data(), splats_.geometry.get(), geometry.size() * 4, cudaMemcpyDeviceToHost), "read splats");
        check_cuda(cudaMemcpy(colour.data(), splats_.colour.get(), colour.size() * 4, cudaMemcpyDeviceToHost), "read splats");
        if (!std::all_of(geometry.begin(), geometry.end(), [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("training produced non-finite splats");
        }
        std::ofstream out(path, std::ios::binary);
        const auto write = [&](const auto& v) { out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0]))); };
        const std::vector<int32_t> counts = {splats_.count, static_cast<int32_t>(scene_.lens_w2c.size())};
        const std::vector<float> stats = {seconds_, static_cast<float>(peak_memory_) / (1024.0f * 1024.0f)};
        out.write("D2MMDL01", 8);
        write(counts);
        write(stats);
        write(geometry);
        write(colour);
        write(lens_.exposure);
        write(lens_.pose);
        out.flush();
        if (!out) throw std::runtime_error("cannot write " + path);
    }

private:
    template <class T>
    static void upload(DeviceBuffer<T>& to, const std::vector<T>& from) {
        check_cuda(cudaMemcpy(to.get(), from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }

    UpdateSettings update_settings(int i) const {
        const float t = static_cast<float>(i) / static_cast<float>(std::max(1, config_.iters - 1));
        float decay = std::pow(config_.lr_decay, t);
        UpdateSettings u{};
        const bool polishing = config_.prune_at > 0 && i >= config_.prune_at;
        u.lr_mean = scene_.radius * lerp_log(config_.lr_mean, config_.lr_mean_end,
            config_.prune_at > 0 ? std::min(1.0f, static_cast<float>(i) / static_cast<float>(config_.prune_at)) : t);
        if (polishing) {
            const float p = static_cast<float>(i - config_.prune_at) / static_cast<float>(std::max(1, config_.iters - config_.prune_at - 1));
            u.lr_mean = scene_.radius * lerp_log(config_.polish_lr_mean, config_.polish_lr_mean_end, p);
            decay *= std::pow(config_.polish_lr_decay, p);
        } else {
            u.opacity_reg = config_.opacity_reg;
            u.scale_reg = config_.scale_reg;
            u.noise = u.lr_mean * config_.noise / scene_.radius;
        }
        u.lr_quaternion = config_.lr_quaternion * decay;
        u.lr_scale = config_.lr_scale * decay;
        u.lr_opacity = config_.lr_opacity * decay;
        u.lr_sh0 = config_.lr_sh0 * decay;
        u.lr_sh_rest = config_.lr_sh_rest * decay;
        u.big_scale_reg = config_.big_scale_reg;
        u.aniso_reg = config_.aniso_reg;
        u.seed = static_cast<uint32_t>(config_.seed);
        u.step = i + 1 - adam_start_;
        u.sh_degree = std::min(3, i / std::max(1, config_.sh_ramp));
        u.visible_only = config_.visible_only != 0;
        u.track_support = config_.prune_at > 0 && !polishing && i >= config_.prune_at - config_.support_steps;
        u.support_pixels = config_.support_pixels;
        u.total_error = config_.error_score == 2;
        return u;
    }

    // The previous step's gradients of the lens parameters. Valid once the GPU has finished that step.
    void absorb_readback() {
        if (pending_ == nullptr) return;
        if (pending_exposure_) lens_.update_exposure(pending_->lens, readback_->exposure);
        if (pending_pose_lr_ > 0.0f) lens_.update_pose(*pending_, readback_->pose, pending_pose_lr_);
        loss_sum_ += readback_->loss[0];
        ++loss_count_;
        pending_ = nullptr;
    }

    void step(int i, const Scene::View& view, ImageStream& images) {
        const bool polishing = config_.prune_at > 0 && i >= config_.prune_at;
        if (config_.prune_at > 0 && i == config_.prune_at) {
            flush_colour(splats_, last_update_);
            const int before = splats_.count;
            densifier_.prune(splats_, {config_.prune_views, config_.min_opacity, config_.prune_aniso});
            adam_start_ = i;
            std::printf("prune step=%d before=%d after=%d\n", i, before, splats_.count);
        }
        const bool half = i < config_.half_until;
        const Masks& masks = half ? half_ : full_;
        const UpdateSettings u = update_settings(i);
        const Camera cam = lens_.camera(view, half);
        const size_t pixels = static_cast<size_t>(cam.width) * cam.height;

        images.next(image_.get());
        if (half) halve_image(image_.get(), scene_.width, scene_.height, image_half_.get());
        unpack_image(half ? image_half_.get() : image_.get(), pixels, target_.get());

        // Rendering waits for the GPU once, to learn how much it has to draw; the last step is done by then.
        renderer_.render(splats_.params(), cam, u.sh_degree, masks.active(view.crop), rgb_.get(), alpha_.get());
        absorb_readback();

        const float* exposure = &lens_.exposure[12 * static_cast<size_t>(view.lens)];
        const uint8_t* mask = masks.mask(view.crop);
        const int64_t valid = masks.valid[view.crop];
        apply_exposure(rgb_.get(), exposure, mask, target_.get(), cam.width, cam.height, corrected_.get());
        Readback* report = report_.get();
        if (d2m_photometric_loss(corrected_.get(), target_.get(), mask, valid, cam.width, cam.height,
                                 config_.lambda_ssim, scratch_.get(), d_rgb_.get(), report->loss) != 0) {
            throw std::runtime_error(d2m_last_error());
        }
        const bool want_score = config_.error_score && i < config_.refine_stop && !half;
        const bool with_error = u.track_support || want_score;
        if (with_error) error_map(corrected_.get(), target_.get(), pixels, error_.get());
        apply_exposure_backward(rgb_.get(), exposure, mask, cam.width, cam.height, d_rgb_.get(), report->exposure);
        renderer_.backward(rgb_.get(), alpha_.get(), d_rgb_.get(), nullptr, with_error ? error_.get() : nullptr);
        update_splats(renderer_, splats_, cam, u, with_error, report->pose);
        check_cuda(cudaMemcpyAsync(readback_, report, sizeof(Readback), cudaMemcpyDeviceToHost, nullptr), "read back");

        pending_ = &view;
        pending_exposure_ = !polishing;
        const float t = static_cast<float>(i) / static_cast<float>(std::max(1, config_.iters - 1));
        pending_pose_lr_ = i >= config_.pose_start && !polishing ? config_.lr_pose * std::pow(0.1f, t) : 0.0f;
        last_update_ = u;

        if (i > config_.refine_start && i < config_.refine_stop && i % config_.refine_every == 0) {
            densifier_.clear_near_cameras(splats_, centres_.get(), static_cast<int>(scene_.camera_centres.size() / 3),
                                          config_.camera_clearance);
            RefineSettings r{};
            r.target_count = std::min(config_.max_splats, static_cast<int>(static_cast<float>(splats_.count) * config_.growth));
            r.min_opacity = config_.min_opacity;
            r.mode = static_cast<SplitMode>(config_.split);
            r.use_score = want_score;
            r.score_power = config_.score_power;
            r.state = config_.inherit_state;
            r.split_offset = config_.split_offset;
            r.split_long = config_.split_long;
            r.split_short = config_.split_short;
            r.split_opacity = config_.split_opacity;
            r.seed = static_cast<uint32_t>(config_.seed * 7919 + i);
            const RefineResult result = densifier_.refine(splats_, r);
            recycled_ += result.recycled;
        }
    }

    void report(int done, Clock::time_point start) {
        const size_t free = free_memory();
        const size_t used = free_at_start_ > free ? free_at_start_ - free : 0;
        peak_memory_ = std::max(peak_memory_, used);
        std::printf("progress step=%d/%d splats=%d visible=%d loss=%.4f recycled=%lld memory_mb=%.0f free_mb=%.0f elapsed=%.1f\n",
                    done, config_.iters, splats_.count, renderer_.visible(), loss_sum_ / std::max(1, loss_count_),
                    static_cast<long long>(recycled_), static_cast<double>(used) / 1048576.0,
                    static_cast<double>(free) / 1048576.0, std::chrono::duration<double>(Clock::now() - start).count());
        std::fflush(stdout);
        if (!std::isfinite(loss_sum_)) throw std::runtime_error("training diverged: the loss is not finite");
        loss_sum_ = 0.0;
        loss_count_ = 0;
    }

    const Scene& scene_;
    const TrainConfig& config_;
    const size_t free_at_start_;  // before anything below is allocated
    LensParameters lens_;
    SplatStore splats_;
    Renderer renderer_;
    Densifier densifier_;
    Masks full_, half_;
    DeviceBuffer<uint8_t> image_, image_half_, scratch_;
    DeviceBuffer<float> target_, rgb_, corrected_, d_rgb_, alpha_, error_, centres_;
    DeviceBuffer<Readback> report_;
    Readback* readback_ = nullptr;
    const Scene::View* pending_ = nullptr;
    bool pending_exposure_ = false;
    float pending_pose_lr_ = 0.0f;
    UpdateSettings last_update_{};
    int adam_start_ = 0;
    double loss_sum_ = 0.0;
    int loss_count_ = 0;
    int64_t recycled_ = 0;
    size_t peak_memory_ = 0;
    float seconds_ = 0.0f;
};

}  // namespace

void train(const std::string& scene_path, const std::string& out, const TrainConfig& config) {
    if (config.iters < 1 || config.max_splats < 1 || config.refine_every < 1 || config.split < 0 || config.split > 1 ||
        config.prune_at >= config.iters) {
        throw std::invalid_argument("invalid training settings");
    }
    const Scene scene = load_scene(scene_path);
    if (scene.width % 2 || scene.height % 2) throw std::runtime_error("image sides must be even");
    Trainer trainer(scene, config);
    trainer.run();
    trainer.save(out);
}

}  // namespace d2m
