#pragma once

// Size-safe wrappers for dtoa_milo.h. The legacy formatter remains available;
// this header adds a bounded-buffer API and a std::string convenience API.
#include "dtoa_milo.h"

#include <cstddef>
#include <cstring>
#include <string>

#if defined(DTOA_MILO_THROW_ON_NONFINITE)
#  include <stdexcept>
#endif

namespace dtoa_milo_safe_detail {

inline std::size_t format(double value, char *buffer, std::size_t capacity) {
    // Any finite double produced by this formatter fits comfortably in 64 bytes.
    char temporary[64] = {0};

    if (std::isnan(value)) {
#if defined(DTOA_MILO_THROW_ON_NONFINITE)
        throw std::runtime_error("dtoa_milo: NaN input");
#else
        std::memcpy(temporary, "nan", sizeof("nan"));
#endif
    } else if (std::isinf(value)) {
#if defined(DTOA_MILO_THROW_ON_NONFINITE)
        throw std::runtime_error("dtoa_milo: Inf input");
#else
        const char *text = std::signbit(value) ? "-inf" : "inf";
        std::memcpy(temporary, text, std::strlen(text) + 1);
#endif
    } else {
        dtoa_milo_detail::dtoa_milo(value, temporary);

        // The original implementation omits '+' for positive exponents,
        // although its documented/self-test spelling uses e+N.
        char *exponent = std::strchr(temporary, 'e');
        if (exponent && exponent[1] != '-' && exponent[1] != '+') {
            const std::size_t length = std::strlen(temporary);
            if (length + 1 < sizeof(temporary)) {
                std::memmove(exponent + 2, exponent + 1,
                             length - static_cast<std::size_t>(exponent - temporary));
                exponent[1] = '+';
            }
        }
    }

    const std::size_t required = std::strlen(temporary);
    if (buffer && capacity > required) {
        std::memcpy(buffer, temporary, required + 1);
    } else if (buffer && capacity != 0) {
        // On insufficient capacity, leave a valid empty C string. The return
        // value is still the required character count, excluding the NUL.
        buffer[0] = '\0';
    }
    return required;
}

} // namespace dtoa_milo_safe_detail

// Returns the number of characters required, excluding the terminating NUL.
// A null buffer is a size query. If capacity is too small, buffer is cleared
// (when possible) and the required size is returned. Success requires
// capacity > the returned length.
inline std::size_t dtoa_milo(char *buffer, std::size_t capacity, double value) {
    return dtoa_milo_safe_detail::format(value, buffer, capacity);
}

inline std::string dtoa_milo(double value) {
    char buffer[64] = {0};
    const std::size_t length = dtoa_milo_safe_detail::format(value, buffer, sizeof(buffer));
    return std::string(buffer, length);
}
