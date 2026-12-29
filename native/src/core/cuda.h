#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace d2m {

inline void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Kernel launches report failures only through the last error.
inline void check_launch(const char* kernel) { check_cuda(cudaGetLastError(), kernel); }

}  // namespace d2m
