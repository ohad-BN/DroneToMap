#include <cstring>

#include "core/cuda.h"
#include "core/error.h"
#include "d2m/native.h"

int d2m_device_info(D2mDeviceInfo* out) {
    return d2m::guarded([&] {
        d2m::require(out != nullptr, "out must not be null");
        *out = {};
        cudaDeviceProp prop{};
        d2m::check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        std::memcpy(out->name, prop.name, sizeof(out->name) - 1);
        out->compute_major = prop.major;
        out->compute_minor = prop.minor;
        d2m::check_cuda(cudaDriverGetVersion(&out->driver_cuda), "cudaDriverGetVersion");
        d2m::check_cuda(cudaRuntimeGetVersion(&out->runtime_cuda), "cudaRuntimeGetVersion");
        size_t free_bytes = 0, total_bytes = 0;
        d2m::check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        out->memory_free = free_bytes;
        out->memory_total = total_bytes;
    });
}
