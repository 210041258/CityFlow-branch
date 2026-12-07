// Focused tests for the bounded-buffer and std::string APIs in dtoa_milo_safe.h.
// This file is picked up by tests/CMakeLists.txt's cpp/*.cpp test glob.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include "dtoa_milo_safe.h"

namespace {

std::uint64_t bitsOf(double value) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "expected IEEE-754 binary64");
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void expectRoundTrip(double value) {
    const std::string formatted = dtoa_milo(value);
    char *end = nullptr;
    const double parsed = std::strtod(formatted.c_str(), &end);
    ASSERT_NE(end, formatted.c_str()) << "no characters parsed from: " << formatted;
    EXPECT_EQ(*end, '\0') << "trailing characters in: " << formatted;
    EXPECT_EQ(bitsOf(parsed), bitsOf(value)) << "formatted as: " << formatted;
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

TEST(DtoaMiloSafe, HandlesExtremesAndSubnormals) {
    const double values[] = {
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::denorm_min(),
        -std::numeric_limits<double>::max(),
        1e-6,
        1e-5,
        1e20,
        1e21,
        1e-100,
        1e100,
    };

    for (double value : values) {
        SCOPED_TRACE(value);
        expectRoundTrip(value);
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
        expectRoundTrip(value);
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
