#include "core/error.h"

#include "d2m/native.h"

namespace {
thread_local std::string last_error;
}

void d2m::set_last_error(const std::string& message) noexcept {
    try {
        last_error = message;
    } catch (...) {
        last_error.clear();
    }
}

const char* d2m_last_error(void) { return last_error.c_str(); }
