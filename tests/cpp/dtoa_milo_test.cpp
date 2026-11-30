// dtoa_milo_test.cpp

// Correctness suite for dtoa_milo.h + ftoa_milo.h + atof_milo.h.

// Run with:
//     ./dtoa_milo_test
//     ./dtoa_milo_test --gtest_filter='RoundTrip.FloatExhaustive'
//
// The exhaustive float round-trip is ~2^32 iterations; on a 2-core CI box
// it takes ~40s in Release. Skip it in fast CI with the last form above.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "dtoa_milo.h"
#include "ftoa_milo.h"
#include "atof_milo.h"

namespace {

std::string formatDouble(double x) {
    char buf[64];
    dtoa_milo(x, buf);
    return std::string(buf);
}

std::string formatFloat(float x) {
    char buf[32];
    ftoa_milo(x, buf);
    return std::string(buf);
}

std::string formatDoubleFromBits(std::uint64_t bits) {
    double x;
    std::memcpy(&x, &bits, 8);
    char buf[64];
    dtoa_milo(x, buf);
    return std::string(buf);
}

double parseDouble(const std::string& s) {
    return atof_milo(s.c_str());
}

float parseFloat(const std::string& s) {
    return static_cast<float>(atof_milo(s.c_str()));
}

std::uint64_t doubleBits(double x) {
    std::uint64_t u;
    std::memcpy(&u, &x, 8);
    return u;
}

std::uint32_t floatBits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

bool sameBits(double a, double b) {
    return doubleBits(a) == doubleBits(b);
}

bool sameBits(float a, float b) {
    return floatBits(a) == floatBits(b);
}

double doubleFromBits(std::uint64_t bits) {
    double x;
    std::memcpy(&x, &bits, 8);
    return x;
}

float floatFromBits(std::uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
}


struct BoundaryCase {
    std::uint64_t bits;
    const char*   shortest;
    const char*   label;
};

struct BoundaryGroup {
    const char*         name;
    const BoundaryCase* cases;
    std::size_t         count;
};

}  

namespace {

const BoundaryCase kHistory0925[] = {
    {0x3FB7A0A3D70A3D6BULL, "0.09249999999999999", "0.0925 -6 ulp"},
    {0x3FB7A0A3D70A3D6CULL, "0.09249999999999999", "0.0925 -5 ulp"},
    {0x3FB7A0A3D70A3D6DULL, "0.09249999999999999", "0.0925 -4 ulp"},
    {0x3FB7A0A3D70A3D6EULL, "0.09249999999999999", "0.0925 -3 ulp"},
    {0x3FB7A0A3D70A3D6FULL, "0.09249999999999999", "0.0925 -2 ulp"},
    {0x3FB7A0A3D70A3D70ULL, "0.09249999999999999", "0.0925 -1 ulp"},
    {0x3FB7A0A3D70A3D71ULL, "0.0925",              "0.0925 +0 ulp (exact nearest)"},
    {0x3FB7A0A3D70A3D72ULL, "0.09250000000000001", "0.0925 +1 ulp"},
    {0x3FB7A0A3D70A3D73ULL, "0.09250000000000001", "0.0925 +2 ulp"},
    {0x3FB7A0A3D70A3D74ULL, "0.09250000000000001", "0.0925 +3 ulp"},
    {0x3FB7A0A3D70A3D75ULL, "0.09250000000000001", "0.0925 +4 ulp"},
    {0x3FB7A0A3D70A3D76ULL, "0.09250000000000001", "0.0925 +5 ulp"},
    {0x3FB7A0A3D70A3D77ULL, "0.09250000000000002", "0.0925 +6 ulp"},
};

}  // namespace

TEST(History, ZeroZeroNineTwoFive) {
    EXPECT_EQ(formatDouble(0.0925), "0.0925")
        << "0.0925 must round-trip to its shortest representation "
           "'0.0925', not a longer expansion. If this fails, the rounding "
           "path in GrisuRound or Prettify has regressed.";
}

TEST(History, ZeroZeroNineTwoFiveRoundTrip) {
    EXPECT_TRUE(sameBits(parseDouble(formatDouble(0.0925)), 0.0925))
        << "atof_milo(dtoa_milo(0.0925)) != 0.0925 — the parse path "
           "cannot recover the exact double from its own output.";
}

TEST(History, ZeroZeroNineTwoFiveNeighbours) {
    for (const auto& c : kHistory0925) {
        SCOPED_TRACE(c.label);
        const std::string formatted = formatDoubleFromBits(c.bits);
        EXPECT_EQ(formatted, c.shortest)
            << "bits=0x" << std::hex << c.bits << std::dec;
        EXPECT_TRUE(sameBits(parseDouble(formatted), doubleFromBits(c.bits)))
            << "round-trip failed for " << c.label;
    }
}

TEST(History, ZeroZeroNineTwoFiveMonotonic) {
    double prev = std::numeric_limits<double>::quiet_NaN();
    for (const auto& c : kHistory0925) {
        SCOPED_TRACE(c.label);
        const double parsed = parseDouble(formatDoubleFromBits(c.bits));
        if (!std::isnan(prev)) {
            EXPECT_GT(parsed, prev)
                << "non-monotonic at " << c.label;
        }
        prev = parsed;
    }
}


namespace {

const BoundaryCase kBoundary0_1[] = {
    {0x3FB9999999999994ULL, "0.09999999999999999", "0.1 -6 ulp"},
    {0x3FB9999999999995ULL, "0.09999999999999999", "0.1 -5 ulp"},
    {0x3FB9999999999996ULL, "0.09999999999999999", "0.1 -4 ulp"},
    {0x3FB9999999999997ULL, "0.09999999999999999", "0.1 -3 ulp"},
    {0x3FB9999999999998ULL, "0.09999999999999999", "0.1 -2 ulp"},
    {0x3FB9999999999999ULL, "0.09999999999999999", "0.1 -1 ulp"},
    {0x3FB999999999999AULL, "0.1",                 "0.1 +0 ulp (exact nearest)"},
    {0x3FB999999999999BULL, "0.10000000000000001", "0.1 +1 ulp"},
    {0x3FB999999999999CULL, "0.10000000000000001", "0.1 +2 ulp"},
    {0x3FB999999999999DULL, "0.10000000000000001", "0.1 +3 ulp"},
    {0x3FB999999999999EULL, "0.10000000000000001", "0.1 +4 ulp"},
    {0x3FB999999999999FULL, "0.10000000000000001", "0.1 +5 ulp"},
    {0x3FB99999999999A0ULL, "0.10000000000000002", "0.1 +6 ulp"},
};

const BoundaryCase kBoundary0_2[] = {
    {0x3FC9999999999994ULL, "0.19999999999999998", "0.2 -6 ulp"},
    {0x3FC9999999999995ULL, "0.19999999999999998", "0.2 -5 ulp"},
    {0x3FC9999999999996ULL, "0.19999999999999998", "0.2 -4 ulp"},
    {0x3FC9999999999997ULL, "0.19999999999999998", "0.2 -3 ulp"},
    {0x3FC9999999999998ULL, "0.19999999999999998", "0.2 -2 ulp"},
    {0x3FC9999999999999ULL, "0.19999999999999998", "0.2 -1 ulp"},
    {0x3FC999999999999AULL, "0.2",                 "0.2 +0 ulp (exact nearest)"},
    {0x3FC999999999999BULL, "0.20000000000000001", "0.2 +1 ulp"},
    {0x3FC999999999999CULL, "0.20000000000000001", "0.2 +2 ulp"},
    {0x3FC999999999999DULL, "0.20000000000000001", "0.2 +3 ulp"},
    {0x3FC999999999999EULL, "0.20000000000000001", "0.2 +4 ulp"},
    {0x3FC999999999999FULL, "0.20000000000000001", "0.2 +5 ulp"},
    {0x3FC99999999999A0ULL, "0.20000000000000002", "0.2 +6 ulp"},
};

const BoundaryCase kBoundary0_3[] = {
    {0x3FD333333333332DULL, "0.29999999999999999", "0.3 -6 ulp"},
    {0x3FD333333333332EULL, "0.29999999999999999", "0.3 -5 ulp"},
    {0x3FD333333333332FULL, "0.29999999999999999", "0.3 -4 ulp"},
    {0x3FD3333333333330ULL, "0.29999999999999999", "0.3 -3 ulp"},
    {0x3FD3333333333331ULL, "0.29999999999999999", "0.3 -2 ulp"},
    {0x3FD3333333333332ULL, "0.29999999999999999", "0.3 -1 ulp"},
    {0x3FD3333333333333ULL, "0.3",                 "0.3 +0 ulp (exact nearest)"},
    {0x3FD3333333333334ULL, "0.30000000000000004", "0.3 +1 ulp (== 0.1 + 0.2)"},
    {0x3FD3333333333335ULL, "0.30000000000000004", "0.3 +2 ulp"},
    {0x3FD3333333333336ULL, "0.30000000000000004", "0.3 +3 ulp"},
    {0x3FD3333333333337ULL, "0.30000000000000004", "0.3 +4 ulp"},
    {0x3FD3333333333338ULL, "0.30000000000000004", "0.3 +5 ulp"},
    {0x3FD3333333333339ULL, "0.30000000000000004", "0.3 +6 ulp"},
};

const BoundaryCase kBoundaryThird[] = {
    {0x3FD555555555554FULL, "0.33333333333333326", "1/3 -6 ulp"},
    {0x3FD5555555555550ULL, "0.33333333333333326", "1/3 -5 ulp"},
    {0x3FD5555555555551ULL, "0.33333333333333331", "1/3 -4 ulp"},
    {0x3FD5555555555552ULL, "0.33333333333333331", "1/3 -3 ulp"},
    {0x3FD5555555555553ULL, "0.33333333333333331", "1/3 -2 ulp"},
    {0x3FD5555555555554ULL, "0.33333333333333331", "1/3 -1 ulp"},
    {0x3FD5555555555555ULL, "0.33333333333333331", "1/3 +0 ulp (exact nearest)"},
    {0x3FD5555555555556ULL, "0.33333333333333337", "1/3 +1 ulp"},
    {0x3FD5555555555557ULL, "0.33333333333333337", "1/3 +2 ulp"},
    {0x3FD5555555555558ULL, "0.33333333333333337", "1/3 +3 ulp"},
    {0x3FD5555555555559ULL, "0.33333333333333337", "1/3 +4 ulp"},
    {0x3FD555555555555AULL, "0.33333333333333343", "1/3 +5 ulp"},
    {0x3FD555555555555BULL, "0.33333333333333343", "1/3 +6 ulp"},
};

const BoundaryCase kBoundaryTwoThirds[] = {
    {0x3FE555555555554FULL, "0.66666666666666652", "2/3 -6 ulp"},
    {0x3FE5555555555550ULL, "0.66666666666666652", "2/3 -5 ulp"},
    {0x3FE5555555555551ULL, "0.66666666666666663", "2/3 -4 ulp"},
    {0x3FE5555555555552ULL, "0.66666666666666663", "2/3 -3 ulp"},
    {0x3FE5555555555553ULL, "0.66666666666666663", "2/3 -2 ulp"},
    {0x3FE5555555555554ULL, "0.66666666666666663", "2/3 -1 ulp"},
    {0x3FE5555555555555ULL, "0.66666666666666663", "2/3 +0 ulp (exact nearest)"},
    {0x3FE5555555555556ULL, "0.66666666666666674", "2/3 +1 ulp"},
    {0x3FE5555555555557ULL, "0.66666666666666674", "2/3 +2 ulp"},
    {0x3FE5555555555558ULL, "0.66666666666666674", "2/3 +3 ulp"},
    {0x3FE5555555555559ULL, "0.66666666666666674", "2/3 +4 ulp"},
    {0x3FE555555555555AULL, "0.66666666666666674", "2/3 +5 ulp"},
    {0x3FE555555555555BULL, "0.66666666666666685", "2/3 +6 ulp"},
};

const BoundaryCase kBoundary1e_5[] = {
    {0x3EE4F8B588E368EBULL, "9.9999999999999995e-06", "1e-5 -6 ulp"},
    {0x3EE4F8B588E368ECULL, "9.9999999999999995e-06", "1e-5 -5 ulp"},
    {0x3EE4F8B588E368EDULL, "9.9999999999999995e-06", "1e-5 -4 ulp"},
    {0x3EE4F8B588E368EEULL, "9.9999999999999995e-06", "1e-5 -3 ulp"},
    {0x3EE4F8B588E368EFULL, "9.9999999999999995e-06", "1e-5 -2 ulp"},
    {0x3EE4F8B588E368F0ULL, "9.9999999999999995e-06", "1e-5 -1 ulp"},
    {0x3EE4F8B588E368F1ULL, "1e-05",                  "1e-5 +0 ulp"},
    {0x3EE4F8B588E368F2ULL, "1.0000000000000001e-05", "1e-5 +1 ulp"},
    {0x3EE4F8B588E368F3ULL, "1.0000000000000001e-05", "1e-5 +2 ulp"},
    {0x3EE4F8B588E368F4ULL, "1.0000000000000001e-05", "1e-5 +3 ulp"},
    {0x3EE4F8B588E368F5ULL, "1.0000000000000001e-05", "1e-5 +4 ulp"},
    {0x3EE4F8B588E368F6ULL, "1.0000000000000001e-05", "1e-5 +5 ulp"},
    {0x3EE4F8B588E368F7ULL, "1.0000000000000002e-05", "1e-5 +6 ulp"},
};

const BoundaryCase kBoundary1e_10[] = {
    {0x3DDB7CDFD9D7BDB5ULL, "9.9999999999999992e-11", "1e-10 -6 ulp"},
    {0x3DDB7CDFD9D7BDB6ULL, "9.9999999999999992e-11", "1e-10 -5 ulp"},
    {0x3DDB7CDFD9D7BDB7ULL, "9.9999999999999992e-11", "1e-10 -4 ulp"},
    {0x3DDB7CDFD9D7BDB8ULL, "9.9999999999999992e-11", "1e-10 -3 ulp"},
    {0x3DDB7CDFD9D7BDB9ULL, "9.9999999999999992e-11", "1e-10 -2 ulp"},
    {0x3DDB7CDFD9D7BDBAULL, "9.9999999999999992e-11", "1e-10 -1 ulp"},
    {0x3DDB7CDFD9D7BDBBULL, "1e-10",                  "1e-10 +0 ulp"},
    {0x3DDB7CDFD9D7BDBCULL, "1.0000000000000001e-10", "1e-10 +1 ulp"},
    {0x3DDB7CDFD9D7BDBDULL, "1.0000000000000001e-10", "1e-10 +2 ulp"},
    {0x3DDB7CDFD9D7BDBEULL, "1.0000000000000001e-10", "1e-10 +3 ulp"},
    {0x3DDB7CDFD9D7BDBFULL, "1.0000000000000001e-10", "1e-10 +4 ulp"},
    {0x3DDB7CDFD9D7BDC0ULL, "1.0000000000000001e-10", "1e-10 +5 ulp"},
    {0x3DDB7CDFD9D7BDC1ULL, "1.0000000000000002e-10", "1e-10 +6 ulp"},
};

const BoundaryGroup kBoundaryGroups[] = {
    {"0.1",   kBoundary0_1,       sizeof(kBoundary0_1)       / sizeof(BoundaryCase)},
    {"0.2",   kBoundary0_2,       sizeof(kBoundary0_2)       / sizeof(BoundaryCase)},
    {"0.3",   kBoundary0_3,       sizeof(kBoundary0_3)       / sizeof(BoundaryCase)},
    {"1/3",   kBoundaryThird,     sizeof(kBoundaryThird)     / sizeof(BoundaryCase)},
    {"2/3",   kBoundaryTwoThirds, sizeof(kBoundaryTwoThirds) / sizeof(BoundaryCase)},
    {"1e-5",  kBoundary1e_5,      sizeof(kBoundary1e_5)      / sizeof(BoundaryCase)},
    {"1e-10", kBoundary1e_10,     sizeof(kBoundary1e_10)     / sizeof(BoundaryCase)},
};

}  // namespace

TEST(History, MoreBoundaries) {
    for (const auto& group : kBoundaryGroups) {
        SCOPED_TRACE(std::string("boundary group: ") + group.name);
        for (std::size_t i = 0; i < group.count; i++) {
            const BoundaryCase& c = group.cases[i];
            SCOPED_TRACE(c.label);
            const std::string formatted = formatDoubleFromBits(c.bits);
            EXPECT_EQ(formatted, c.shortest)
                << "dtoa_milo(" << group.name << " neighbour, bits=0x"
                << std::hex << c.bits << std::dec
                << ") = '" << formatted << "', expected '"
                << c.shortest << "'";
        }
    }
}

TEST(History, MoreBoundariesRoundTrip) {
    for (const auto& group : kBoundaryGroups) {
        SCOPED_TRACE(std::string("boundary group: ") + group.name);
        for (std::size_t i = 0; i < group.count; i++) {
            const BoundaryCase& c = group.cases[i];
            SCOPED_TRACE(c.label);
            const std::string formatted = formatDoubleFromBits(c.bits);
            const std::uint64_t parsedBits =
                doubleBits(parseDouble(formatted));
            EXPECT_EQ(parsedBits, c.bits)
                << "round-trip of " << group.name << " neighbour (bits=0x"
                << std::hex << c.bits << std::dec
                << ") via '" << formatted << "' failed: parsed bits=0x"
                << std::hex << parsedBits << std::dec;
        }
    }
}

TEST(History, MoreBoundariesMonotonic) {
    for (const auto& group : kBoundaryGroups) {
        SCOPED_TRACE(std::string("boundary group: ") + group.name);
        double prev = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t i = 0; i < group.count; i++) {
            const BoundaryCase& c = group.cases[i];
            SCOPED_TRACE(c.label);
            const double parsed = parseDouble(formatDoubleFromBits(c.bits));
            if (!std::isnan(prev)) {
                EXPECT_GT(parsed, prev)
                    << "non-monotonic at " << group.name << " ULP " << i
                    << ": prev=" << std::setprecision(17) << prev
                    << " current=" << parsed;
            }
            prev = parsed;
        }
    }
}


TEST(Determinism, SameInputSameString) {
    const std::vector<double> inputs = {
        0.0, -0.0, 1.0, -1.0,
        0.0925, -0.0925,
        3.141592653589793, -3.141592653589793,
        1e-308, 1e308,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
    };
    for (double x : inputs) {
        const std::string a = formatDouble(x);
        const std::string b = formatDouble(x);
        const std::string c = formatDouble(x);
        EXPECT_EQ(a, b);
        EXPECT_EQ(b, c);
    }
}


TEST(RoundTrip, DoublePowersOfTen) {
    for (int exp = -307; exp <= 308; exp++) {
        SCOPED_TRACE("10^" + std::to_string(exp));
        const double x = std::pow(10.0, exp);
        if (!std::isfinite(x)) continue;
        const std::string s = formatDouble(x);
        EXPECT_TRUE(sameBits(parseDouble(s), x)) << "formatted as: " << s;
    }
}

TEST(RoundTrip, DoubleSubnormals) {
    for (std::uint64_t bits = 1; bits <= 1000; bits++) {
        const double x = doubleFromBits(bits);
        if (!std::isfinite(x)) continue;
        const std::string s = formatDouble(x);
        EXPECT_TRUE(sameBits(parseDouble(s), x))
            << "bits = " << bits << " formatted as: " << s;
    }
}

TEST(RoundTrip, DoubleRandomSample) {
    std::uint64_t state = 0xDEADBEEFCAFEBABEULL;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (int i = 0; i < 1'000'000; i++) {
        const double x = doubleFromBits(next());
        if (!std::isfinite(x)) continue;
        const std::string s = formatDouble(x);
        if (!sameBits(parseDouble(s), x)) {
            FAIL() << "round-trip failed for x=" << std::setprecision(17)
                   << x << " bits=0x" << std::hex << doubleBits(x)
                   << " formatted as '" << s << "'";
        }
    }
}


TEST(RoundTrip, FloatExhaustive) {
    // Every non-negative finite float (NaN and inf are skipped; the
    // formatter asserts on them). ~40s on a 2-core CI box.
    for (std::uint32_t bits = 0; bits < 0x7F800000u; bits++) {
        const float x = floatFromBits(bits);
        if (!std::isfinite(x)) continue;
        const std::string s = formatFloat(x);
        if (!sameBits(parseFloat(s), x)) {
            FAIL() << "float round-trip failed: bits=0x" << std::hex << bits
                   << " value=" << std::setprecision(9) << x
                   << " formatted as '" << s << "'";
        }
    }
    for (std::uint32_t bits = 0x80000000u; bits < 0xFF800000u; bits++) {
        const float x = floatFromBits(bits);
        if (!std::isfinite(x)) continue;
        const std::string s = formatFloat(x);
        if (!sameBits(parseFloat(s), x)) {
            FAIL() << "negative float round-trip failed: bits=0x" << std::hex
                   << bits << " value=" << std::setprecision(9) << x
                   << " formatted as '" << s << "'";
        }
    }
}


TEST(CrossFormat, FloatMatchesWidenedDouble) {
    const std::vector<float> samples = {
        0.0f, -0.0f, 1.0f, -1.0f,
        0.0925f, -0.0925f,
        3.14159265f, 2.71828f,
        1e-38f, 1e38f,
        std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::max(),
    };
    for (float f : samples) {
        if (!std::isfinite(f)) continue;
        const std::string asFloat  = formatFloat(f);
        const std::string asDouble = formatDouble(static_cast<double>(f));
        EXPECT_EQ(asFloat, asDouble)
            << "float " << f << " formatted as " << asFloat
            << ", widened double formatted as " << asDouble;
    }
}
