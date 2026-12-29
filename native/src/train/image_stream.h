#pragma once

#include "core/cuda.h"
#include "train/scene.h"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace d2m {

// Reads the images of a known sequence of views ahead of time, into pinned memory.
class ImageStream {
public:
    ImageStream(const Scene& scene, std::vector<int> order, int threads = 4, int slots = 12);
    ~ImageStream();
    ImageStream(const ImageStream&) = delete;
    ImageStream& operator=(const ImageStream&) = delete;

    // Queues the copy of the next image in the sequence to device memory.
    void next(uint8_t* device);

private:
    struct Slot {
        uint8_t* pinned = nullptr;
        cudaEvent_t copied = nullptr;
        bool ready = false;
        int free_for = 0;   // the sequence position that may be loaded next
    };
    void work();
    void load(int step, Slot& slot);

    const Scene& scene_;
    std::vector<int> order_;
    size_t bytes_;
    std::vector<Slot> slots_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::exception_ptr error_;
    int next_load_ = 0, next_use_ = 0;
    bool stop_ = false;
};

}  // namespace d2m
