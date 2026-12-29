#pragma once

#include <cstddef>
#include <cstdint>

namespace d2m {

// target = image / 255.
void unpack_image(const uint8_t* image, size_t pixels, float* target);

// Colour correction out = A rgb + b with exposure = {A row major, b}. Masked-out pixels take the target's
// value, so they contribute neither loss nor gradient, not even through SSIM's window.
void apply_exposure(const float* rgb, const float exposure[12], const uint8_t* mask, const float* target,
                    int width, int height, float* out);

// d_out -> d_rgb in place, and dL/d(exposure) into d_exposure [12].
void apply_exposure_backward(const float* rgb, const float exposure[12], const uint8_t* mask, int width, int height,
                             float* d_out, float* d_exposure);

// Mean absolute colour difference per pixel.
void error_map(const float* out, const float* target, size_t pixels, float* error);

// Averages 2 x 2 blocks of an 8-bit image whose sides are even.
void halve_image(const uint8_t* image, int width, int height, uint8_t* out);

// active[tile] = 1 when any pixel of the 16 x 16 tile is valid; returns the number of valid pixels.
int64_t find_active_tiles(const uint8_t* mask, int width, int height, uint8_t* active);

}  // namespace d2m
