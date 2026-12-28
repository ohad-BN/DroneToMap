#pragma once

#include <exception>
#include <stdexcept>
#include <string>

namespace d2m {

void set_last_error(const std::string& message) noexcept;

// Turns exceptions into the C ABI's return code.
template <class F>
int guarded(F&& body) noexcept {
    try {
        body();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
    } catch (...) {
        set_last_error("unknown error");
    }
    return 1;
}

inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

}  // namespace d2m
