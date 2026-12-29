#pragma once

#include "core/cuda.h"

#include <cstddef>
#include <utility>

namespace d2m {

// Device memory that only ever grows. Growing discards the contents unless keep() is used.
template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { reserve(n); }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
        return *this;
    }

    void reserve(size_t n) {
        if (n <= size_) return;
        cudaFree(data_);
        data_ = nullptr;
        size_ = 0;
        check_cuda(cudaMalloc(&data_, n * sizeof(T)), "cudaMalloc");
        size_ = n;
    }
    void fill_bytes(int value, size_t n) { check_cuda(cudaMemsetAsync(data_, value, n * sizeof(T)), "cudaMemset"); }

    T* get() const { return data_; }
    size_t size() const { return size_; }
    size_t bytes() const { return size_ * sizeof(T); }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
};

}  // namespace d2m
