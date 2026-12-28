#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace d2m {

// Training input written by src/d2m/gs/native_engine.py; the two layouts must match.
struct Scene {
    struct View {
        int32_t keyframe, crop, lens;  // lens: row of lens_w2c
        float weight;                  // relative chance of being drawn
    };
    int32_t width = 0, height = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;  // pixel i covers [i, i + 1)
    float radius = 0;                      // of the camera path, metres
    std::vector<std::array<float, 9>> crop_rotation;  // lens frame to crop frame
    std::vector<uint8_t> crop_masks;                  // [crops, height, width], zero where the drone is in view
    std::vector<std::array<float, 12>> lens_w2c;      // rotation row major, translation
    std::vector<View> views;
    std::vector<float> camera_centres;  // [n, 3]
    std::vector<float> geometry, colour;
    int32_t splats = 0;
    std::string image_dir;

    std::string image_path(const View& view) const;
};

Scene load_scene(const std::string& path);

}  // namespace d2m
