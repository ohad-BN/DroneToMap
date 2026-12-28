// C ABI of the native engine. Plain C so the parity tests can call it through ctypes.
//
// Every call returns 0 on success; otherwise d2m_last_error() describes the failure.
// "device" pointers are CUDA addresses on GPU 0. Work is queued on the default stream.
#pragma once

#include <stdint.h>

#if defined(_WIN32)
#if defined(D2M_BUILD_DLL)
#define D2M_API __declspec(dllexport)
#else
#define D2M_API __declspec(dllimport)
#endif
#else
#define D2M_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

D2M_API const char* d2m_last_error(void);

typedef struct D2mDeviceInfo {
    char name[256];
    int32_t compute_major, compute_minor;
    int32_t driver_cuda, runtime_cuda;  // e.g. 12080 for CUDA 12.8
    uint64_t memory_total, memory_free;  // bytes
} D2mDeviceInfo;

D2M_API int d2m_device_info(D2mDeviceInfo* out);

// Bytes of device scratch memory d2m_photometric_loss needs for one image size.
D2M_API uint64_t d2m_photometric_loss_scratch_bytes(int32_t width, int32_t height);

// (1 - lambda_ssim) * L1 + lambda_ssim * (1 - SSIM), and its gradient with respect to pred.
//
// SSIM uses an 11x11 Gaussian window (sigma 1.5) with zero padding on images clamped to [0, 1];
// L1 uses the unclamped images. Both average over the pixels where mask is non-zero.
//
//   pred, target   device, [height, width, 3] float
//   mask           device, [height, width] uint8, or null when every pixel counts
//   valid_pixels   number of non-zero mask pixels; ignored when mask is null
//   scratch        device, d2m_photometric_loss_scratch_bytes(width, height)
//   out_grad       device, [height, width, 3] float
//   out_values     device, 3 floats: total, L1, SSIM
D2M_API int d2m_photometric_loss(
    const float* pred, const float* target, const uint8_t* mask, int64_t valid_pixels,
    int32_t width, int32_t height, float lambda_ssim,
    void* scratch, float* out_grad, float* out_values);

// World-to-camera rotation (row major) and translation. Pixel i covers [i, i + 1), so its centre is i + 0.5.
typedef struct D2mCamera {
    float r[9], t[3];
    float fx, fy, cx, cy;
    int32_t width, height;
    float near_z, far_z;
} D2mCamera;

typedef struct D2mRenderStats {
    int64_t visible, intersections;
    uint64_t memory_bytes;
} D2mRenderStats;

// Splat layout, device floats:
//   geometry [count, 11]  mean xyz, quaternion wxyz (any length), log scale xyz, opacity logit
//   colour   [count, 48]  16 spherical-harmonic coefficients x RGB
typedef struct D2mRenderer D2mRenderer;
D2M_API int d2m_renderer_create(D2mRenderer** out);
D2M_API void d2m_renderer_destroy(D2mRenderer* renderer);

//   active_tiles   device, [ceil(height / 16), ceil(width / 16)] uint8, zero to leave a tile black; or null
//   out_rgb        device, [height, width, 3]; out_alpha: device, [height, width]
D2M_API int d2m_render(
    D2mRenderer* renderer, const float* geometry, const float* colour, int32_t count, const D2mCamera* camera,
    int32_t sh_degree, const uint8_t* active_tiles, float* out_rgb, float* out_alpha);

// Gradients of the last d2m_render, given its unchanged inputs and outputs.
//   d_rgb          device, dL/d(rgb); d_alpha: dL/d(alpha), or null for zero
//   error          device, [height, width], or null; when given, d2m_renderer_error_sums is filled
//   out_geometry   device, [count, 11]; out_colour: device, [count, 48]
//   out_pose       device, [6]: rotation, then translation, of the camera frame
D2M_API int d2m_render_backward(
    D2mRenderer* renderer, const float* geometry, const float* colour, int32_t count, const D2mCamera* camera,
    int32_t sh_degree, const float* rgb, const float* alpha, const float* d_rgb, const float* d_alpha,
    const float* error, float* out_geometry, float* out_colour, float* out_pose);

D2M_API int d2m_renderer_stats(const D2mRenderer* renderer, D2mRenderStats* out);

// Trains on a scene file written by src/d2m/gs/native_engine.py, printing progress to stdout.
//   settings   [2 * setting_count] strings: name, value, name, value, ... (fields of train/trainer.h)
D2M_API int d2m_train(const char* scene_path, const char* out_path, const char* const* settings, int32_t setting_count);

#ifdef __cplusplus
}
#endif
