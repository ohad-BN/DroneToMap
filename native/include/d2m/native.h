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

#ifdef __cplusplus
}
#endif
