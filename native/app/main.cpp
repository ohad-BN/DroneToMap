#include <cstdio>
#include <string_view>

#include "d2m/native.h"

int main(int argc, char** argv) {
    if (argc != 2 || std::string_view(argv[1]) != "info") {
        std::fprintf(stderr, "usage: d2m info\n");
        return 2;
    }
    D2mDeviceInfo info;
    if (d2m_device_info(&info) != 0) {
        std::fprintf(stderr, "error: %s\n", d2m_last_error());
        return 1;
    }
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    std::printf("%s | compute %d.%d | driver CUDA %d | runtime CUDA %d | %.2f / %.2f GiB free\n",
                info.name, info.compute_major, info.compute_minor, info.driver_cuda, info.runtime_cuda,
                static_cast<double>(info.memory_free) / gib, static_cast<double>(info.memory_total) / gib);
    return 0;
}
