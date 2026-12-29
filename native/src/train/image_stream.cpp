#include "train/image_stream.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace d2m {

ImageStream::ImageStream(const Scene& scene, std::vector<int> order, int threads, int slots)
    : scene_(scene), order_(std::move(order)), bytes_(3 * static_cast<size_t>(scene.width) * scene.height), slots_(slots) {
    for (int i = 0; i < slots; ++i) {
        check_cuda(cudaMallocHost(&slots_[i].pinned, bytes_), "cudaMallocHost");
        check_cuda(cudaEventCreateWithFlags(&slots_[i].copied, cudaEventDisableTiming), "cudaEventCreate");
        slots_[i].free_for = i;
    }
    for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { work(); });
}

ImageStream::~ImageStream() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    changed_.notify_all();
    for (auto& t : threads_) t.join();
    for (auto& s : slots_) {
        cudaEventSynchronize(s.copied);
        cudaEventDestroy(s.copied);
        cudaFreeHost(s.pinned);
    }
}

void ImageStream::load(int step, Slot& slot) {
    // The slot's previous image may still be on its way to the GPU.
    check_cuda(cudaEventSynchronize(slot.copied), "cudaEventSynchronize");
    const std::string path = scene_.image_path(scene_.views[order_[step]]);
    std::unique_ptr<FILE, int (*)(FILE*)> file(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::setvbuf(file.get(), nullptr, _IONBF, 0);
    // NumPy .npy version 1: magic, version, little-endian header length, header, data.
    unsigned char head[10];
    char text[512] = {};
    if (std::fread(head, 1, 10, file.get()) != 10 || std::memcmp(head, "\x93NUMPY\x01", 7) != 0) {
        throw std::runtime_error(path + " is not a .npy file");
    }
    const size_t length = head[8] + 256u * head[9];
    char shape[64];
    std::snprintf(shape, sizeof(shape), "(%d, %d, 3)", scene_.height, scene_.width);
    if (length >= sizeof(text) || std::fread(text, 1, length, file.get()) != length || !std::strstr(text, shape) ||
        !std::strstr(text, "|u1") || !std::strstr(text, "'fortran_order': False")) {
        throw std::runtime_error(path + " does not hold an 8-bit image of the scene's size");
    }
    if (std::fread(slot.pinned, 1, bytes_, file.get()) != bytes_) throw std::runtime_error(path + " is truncated");
}

void ImageStream::work() {
    try {
        while (true) {
            int step;
            Slot* slot;
            {
                std::unique_lock lock(mutex_);
                step = next_load_++;
                if (step >= static_cast<int>(order_.size())) return;
                slot = &slots_[step % slots_.size()];
                changed_.wait(lock, [&] { return stop_ || error_ || slot->free_for == step; });
                if (stop_ || error_) return;
            }
            load(step, *slot);
            {
                std::lock_guard lock(mutex_);
                slot->ready = true;
            }
            changed_.notify_all();
        }
    } catch (...) {
        {
            std::lock_guard lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
        changed_.notify_all();
    }
}

void ImageStream::next(uint8_t* device) {
    const int step = next_use_++;
    if (step >= static_cast<int>(order_.size())) throw std::logic_error("image sequence is exhausted");
    Slot& slot = slots_[step % slots_.size()];
    {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return error_ || slot.ready; });
        if (error_) std::rethrow_exception(error_);
    }
    check_cuda(cudaMemcpyAsync(device, slot.pinned, bytes_, cudaMemcpyHostToDevice, nullptr), "upload image");
    check_cuda(cudaEventRecord(slot.copied), "cudaEventRecord");
    {
        std::lock_guard lock(mutex_);
        slot.ready = false;
        slot.free_for = step + static_cast<int>(slots_.size());
    }
    changed_.notify_all();
}

}  // namespace d2m
