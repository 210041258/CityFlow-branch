// Focused tests for the bounded-buffer and std::string APIs in dtoa_milo_safe.h.
// This file is picked up by tests/CMakeLists.txt's cpp/*.cpp test glob.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "dtoa_milo_safe.h"

namespace {

std::uint64_t bitsOf(double value) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "expected IEEE-754 binary64");
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

double doubleFromBits(std::uint64_t bits) {
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void expectRoundTrip(double value) {
    const std::string formatted = dtoa_milo(value);
    char *end = nullptr;
    const double parsed = std::strtod(formatted.c_str(), &end);
    ASSERT_NE(end, formatted.c_str()) << "no characters parsed from: " << formatted;
    EXPECT_EQ(*end, '\0') << "trailing characters in: " << formatted;
    EXPECT_EQ(bitsOf(parsed), bitsOf(value)) << "formatted as: " << formatted;
}

void expectSafeBufferRoundTrip(double value) {
    char guarded[66];
    std::memset(guarded, '#', sizeof(guarded));
    const std::size_t length = dtoa_milo(guarded + 1, sizeof(guarded) - 2, value);

    ASSERT_LT(length, sizeof(guarded) - 2) << "formatted output does not fit";
    EXPECT_EQ(guarded[0], '#') << "write before output buffer";
    EXPECT_EQ(guarded[length + 1], '\0');
    EXPECT_EQ(guarded[length + 2], '#') << "write past terminating NUL";
    EXPECT_EQ(std::string(guarded + 1), dtoa_milo(value));
    EXPECT_EQ(dtoa_milo(nullptr, 0, value), length);
    expectRoundTrip(value);
}

} // namespace

TEST(DtoaMiloSafe, StringApiPreservesCommonFormatting) {
    EXPECT_EQ(dtoa_milo(0.0), "0.0");
    EXPECT_EQ(dtoa_milo(-0.0), "-0.0");
    EXPECT_EQ(dtoa_milo(1.0), "1.0");
    EXPECT_EQ(dtoa_milo(-1.0), "-1.0");
    EXPECT_EQ(dtoa_milo(0.1), "0.1");
    EXPECT_EQ(dtoa_milo(1e21), "1e+21");
    EXPECT_EQ(dtoa_milo(1e-10), "1e-10");
}

TEST(DtoaMiloSafe, BoundedBufferReportsRequiredLengthAndWritesTerminator) {
    char buffer[64] = {};
    const std::size_t required = dtoa_milo(buffer, sizeof(buffer), 1e21);

    EXPECT_EQ(required, std::strlen("1e+21"));
    EXPECT_STREQ(buffer, "1e+21");
    EXPECT_EQ(buffer[required], '\0');
}

TEST(DtoaMiloSafe, NullBufferCanQueryRequiredLength) {
    EXPECT_EQ(dtoa_milo(nullptr, 0, -123.5), std::strlen("-123.5"));
}

TEST(DtoaMiloSafe, InsufficientCapacityDoesNotWritePartialOutput) {
    char buffer[5] = {'x', 'x', 'x', 'x', 'x'};

    const std::size_t required = dtoa_milo(buffer, sizeof(buffer), 1e21);

    EXPECT_EQ(required, std::strlen("1e+21"));
    EXPECT_EQ(buffer[0], '\0');
}

TEST(DtoaMiloSafe, ExactTextCapacityIsInsufficientWithoutNulSpace) {
    char buffer[5] = {'x', 'x', 'x', 'x', 'x'};

    const std::size_t required = dtoa_milo(buffer, sizeof(buffer), 1e21);

    EXPECT_EQ(required, 5u);
    EXPECT_EQ(buffer[0], '\0');
}

TEST(DtoaMiloSafe, ZeroCapacityLeavesBufferUntouched) {
    char buffer = 'x';
    EXPECT_EQ(dtoa_milo(&buffer, 0, 1.0), 3u);
    EXPECT_EQ(buffer, 'x');
}

TEST(DtoaMiloSafe, NonFiniteValuesHaveStableSpellings) {
    EXPECT_EQ(dtoa_milo(std::numeric_limits<double>::quiet_NaN()), "nan");
    EXPECT_EQ(dtoa_milo(std::numeric_limits<double>::infinity()), "inf");
    EXPECT_EQ(dtoa_milo(-std::numeric_limits<double>::infinity()), "-inf");
}

TEST(DtoaMiloSafe, RoundTripsExtremesAndSubnormalTransitions) {
    // Include the first subnormals, the subnormal/normal boundary, and the
    // largest finite values, along with their sign-bit counterparts.
    const std::uint64_t positiveBits[] = {
        UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000002),
        UINT64_C(0x0000000000000003), UINT64_C(0x0000000000000004),
        UINT64_C(0x0000000000000008), UINT64_C(0x0000000000000010),
        UINT64_C(0x00000000000003e8), UINT64_C(0x000ffffffffffffd),
        UINT64_C(0x000ffffffffffffe), UINT64_C(0x000fffffffffffff),
        UINT64_C(0x0010000000000000), UINT64_C(0x0010000000000001),
        UINT64_C(0x0010000000000002), UINT64_C(0x3fefffffffffffff),
        UINT64_C(0x3ff0000000000000), UINT64_C(0x3ff0000000000001),
        UINT64_C(0x7feffffffffffffd), UINT64_C(0x7feffffffffffffe),
        UINT64_C(0x7fefffffffffffff),
    };

    for (std::uint64_t bits : positiveBits) {
        for (std::uint64_t sign : {UINT64_C(0), UINT64_C(0x8000000000000000)}) {
            const double value = doubleFromBits(bits | sign);
            SCOPED_TRACE("bits=0x" + std::to_string(bits | sign));
            expectSafeBufferRoundTrip(value);
        }
    }

    expectSafeBufferRoundTrip(0.0);
    expectSafeBufferRoundTrip(-0.0);
}

TEST(DtoaMiloSafe, RoundTripsPowersAndNeighboursAcrossBinaryExponentRange) {
    // Exercise every representable power-of-two scale from the least
    // subnormal through the largest finite binade, plus adjacent doubles.
    for (int exponent = -1074; exponent <= 1023; ++exponent) {
        const double power = std::ldexp(1.0, exponent);
        if (!std::isfinite(power) || power == 0.0) {
            continue;
        }

        const double values[] = {
            std::nextafter(power, 0.0), power,
            std::nextafter(power, std::numeric_limits<double>::infinity()),
            -std::nextafter(power, 0.0), -power,
            -std::nextafter(power, std::numeric_limits<double>::infinity()),
        };
        for (double value : values) {
            if (!std::isfinite(value)) {
                continue;
            }
            SCOPED_TRACE("binary exponent=" + std::to_string(exponent));
            expectSafeBufferRoundTrip(value);
        }
    }
}

TEST(DtoaMiloSafe, RoundTripsValuesAdjacentToDecimalBoundaries) {
    const double values[] = {
        std::nextafter(0.1, 0.0), 0.1, std::nextafter(0.1, 1.0),
        std::nextafter(0.2, 0.0), 0.2, std::nextafter(0.2, 1.0),
        std::nextafter(0.3, 0.0), 0.3, std::nextafter(0.3, 1.0),
        std::nextafter(0.0925, 0.0), 0.0925,
        std::nextafter(0.0925, 1.0),
        std::nextafter(1.0, 0.0), 1.0, std::nextafter(1.0, 2.0),
    };

    for (double value : values) {
        SCOPED_TRACE(value);
        expectSafeBufferRoundTrip(value);
    }
}

TEST(DtoaMiloSafe, DeterministicRandomFiniteRoundTrips) {
    std::uint64_t state = UINT64_C(0xDEADBEEFCAFEBABE);
    for (int i = 0; i < 100000; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;

        double value = 0.0;
        std::memcpy(&value, &state, sizeof(value));
        if (!std::isfinite(value)) {
            continue;
        }
        expectRoundTrip(value);
    }
}
