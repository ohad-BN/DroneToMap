#include "core/error.h"
#include "d2m/native.h"
#include "train/trainer.h"

int d2m_train(const char* scene_path, const char* out_path, const char* const* settings, int32_t setting_count) {
    return d2m::guarded([&] {
        d2m::require(scene_path && out_path && (settings || setting_count == 0), "null pointer");
        d2m::TrainConfig config;
        for (int32_t i = 0; i < setting_count; ++i) config.set(settings[2 * i], settings[2 * i + 1]);
        d2m::train(scene_path, out_path, config);
    });
}
