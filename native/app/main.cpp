#include <cstdio>
#include <string_view>
#include <vector>

#include "d2m/native.h"

namespace {

int fail() {
    std::fprintf(stderr, "error: %s\n", d2m_last_error());
    return 1;
}

int info() {
    D2mDeviceInfo info;
    if (d2m_device_info(&info) != 0) return fail();
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    std::printf("%s | compute %d.%d | driver CUDA %d | runtime CUDA %d | %.2f / %.2f GiB free\n",
                info.name, info.compute_major, info.compute_minor, info.driver_cuda, info.runtime_cuda,
                static_cast<double>(info.memory_free) / gib, static_cast<double>(info.memory_total) / gib);
    return 0;
}

int usage() {
    std::fprintf(stderr, "usage: d2m info\n       d2m train SCENE OUT [--setting value ...]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (command == "info" && argc == 2) return info();
    if (command == "train" && argc >= 4 && argc % 2 == 0) {
        std::vector<const char*> settings;
        for (int i = 4; i < argc; i += 2) {
            if (std::string_view(argv[i]).substr(0, 2) != "--") return usage();
            settings.push_back(argv[i] + 2);
            settings.push_back(argv[i + 1]);
        }
        return d2m_train(argv[2], argv[3], settings.data(), static_cast<int32_t>(settings.size() / 2)) == 0 ? 0 : fail();
    }
    return usage();
}
