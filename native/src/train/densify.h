#pragma once

#include "train/optimizer.h"

#include <cstdint>

namespace d2m {

enum class SplitMode : int {
    kStack = 0,     // 3DGS as MCMC: copies share the source's place and jointly keep its density
    kLongAxis = 1,  // two children side by side along the longest axis
};

struct RefineSettings {
    int target_count;        // grow to at most this many splats
    float min_opacity;       // splats below are recycled
    float recycle_fraction;  // recycle at least this share of the splats, least useful first; 0 to disable
    SplitMode mode;
    bool use_score;          // choose sources by accumulated error instead of opacity
    float score_power;
    int state;               // Adam state after stacking: 0 zero, 1 the source's magnitudes, 2 as gsplat does
    float split_offset;      // long-axis split: child distance and sizes in units of the parent's sizes
    float split_long;
    float split_short;
    float split_opacity;
    uint32_t seed;
};

struct RefineResult {
    int recycled, added;
};

class Densifier {
public:
    RefineResult refine(SplatStore& splats, const RefineSettings& settings);

    // Makes splats within `distance` of any camera centre transparent.
    void clear_near_cameras(SplatStore& splats, const float* centres, int centre_count, float distance);

    struct PruneSettings {
        int min_views;
        float min_opacity, max_anisotropy;
    };
    // Removes splats and forgets the optimizer state. Returns how many remain.
    int prune(SplatStore& splats, const PruneSettings& settings);

private:
    DeviceBuffer<float> weights_, keys_alt_;
    DeviceBuffer<double> cdf_;
    DeviceBuffer<int> picks_, picks_alt_, uses_, dead_, count_;
    DeviceBuffer<uint8_t> flags_;
    DeviceBuffer<char> temp_;
};

}  // namespace d2m
