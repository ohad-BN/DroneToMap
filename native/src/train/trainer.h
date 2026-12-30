#pragma once

#include <string>
#include <vector>

namespace d2m {

// Defaults started as the Python trainer's best MCMC recipe (docs/archive/milestones/M2_1_REPORT.md); native/PLAN.md
// lists what was changed since and why.
struct TrainConfig {
    int iters = 15000;
    int max_splats = 1500000;
    int sh_ramp = 1000;           // steps per spherical-harmonic degree
    int half_until = 0;           // train on half-size images before this step
    int seed = 42;
    int shuffle = 1;              // 0: go through the views in order
    float lambda_ssim = 0.5f;

    // Learning rates. Position rates are per metre of the camera path's radius.
    // The opacity rate trades 0.2 dB for solid surfaces: the simulator's collision grid ignores splats under 0.5.
    float lr_mean = 1.6e-4f, lr_mean_end = 1.6e-6f;
    float lr_quaternion = 1e-3f, lr_scale = 5e-3f, lr_opacity = 0.1f, lr_sh0 = 2.5e-3f, lr_sh_rest = 1.25e-4f;
    float lr_exposure = 1e-4f;    // faster, and exposures drift instead of the splats learning the colour
    float lr_pose = 5e-5f;
    float lr_decay = 1.0f;        // factor all other rates reach, exponentially, by the last step
    int pose_start = 2000;

    float opacity_reg = 0.002f, scale_reg = 0.002f, big_scale_reg = 0.0f, aniso_reg = 0.0005f;
    float noise = 5e4f;
    int visible_only = 1;         // update only the splats in view; 0 erases rooms the camera has left
    float exposure_identity = 1e-2f, exposure_offdiag = 1.0f, exposure_anchor = 0.05f;

    int refine_start = 500, refine_stop = 9750, refine_every = 100;
    float growth = 1.05f;
    float min_opacity = 0.005f;
    int split = 1;                // SplitMode: cut long splats in two; stacked copies stay as blurry as their source
    int error_score = 2;          // pick what to split by opacity (0), mean error per pixel (1) or total error (2)
    float score_power = 1.0f;
    int inherit_state = 2;        // RefineSettings::state
    float split_offset = 0.5f, split_long = 0.6f, split_short = 0.95f, split_opacity = 0.8f;
    float camera_clearance = 0.5f;

    // Pruning at `prune_at` keeps splats that at least prune_views of the preceding support_steps images need.
    int prune_at = 0;             // 0: never
    int support_steps = 2000, prune_views = 2;
    float support_pixels = 0.1f, prune_aniso = 40.0f;
    // The polish settles the splats: at full rates they keep jumping around the best picture and look blurred.
    float polish_lr_mean = 3e-6f, polish_lr_mean_end = 3e-7f;
    float polish_lr_decay = 0.05f; // factor all other rates reach, exponentially, during the polish

    // Sets a field by name; throws on unknown names or malformed values.
    void set(const std::string& name, const std::string& value);
};

// Trains on a scene file and writes the model, exposures and pose corrections to `out`.
void train(const std::string& scene, const std::string& out, const TrainConfig& config);

}  // namespace d2m
