// dtoa_milo_test.cpp
//
// Correctness suite for dtoa_milo.h + ftoa_milo.h + atof_milo.h.
//
// Run with:
//     ./dtoa_milo_test
//     ./dtoa_milo_test --gtest_filter='RoundTrip.FloatExhaustive'
//     DTOA_MILO_SKIP_EXHAUSTIVE=1 ./dtoa_milo_test
//
// The exhaustive float round-trip is ~2^32 iterations; on a 2-core CI box
// it takes ~40s in Release. Skip it with either of the last two forms.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
#  include <charconv>
#  define DTOA_MILO_HAVE_TO_CHARS 1
#else
#  define DTOA_MILO_HAVE_TO_CHARS 0
#endif

#include <gtest/gtest.h>

#include "dtoa_milo.h"
#include "ftoa_milo.h"
#include "atof_milo.h"

namespace {

constexpr std::uint64_t kDoubleSignBit = 0x8000'0000'0000'0000ULL;

// ---------------------------------------------------------------------------
// Formatting / parsing / bit-cast helpers.
// ---------------------------------------------------------------------------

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
    return formatDouble(x);
}

double parseDouble(const std::string& s) { return atof_milo(s.c_str()); }
float  parseFloat (const std::string& s) { return static_cast<float>(atof_milo(s.c_str())); }

std::uint64_t doubleBits(double x) { std::uint64_t u; std::memcpy(&u, &x, 8); return u; }
std::uint32_t floatBits (float  x) { std::uint32_t u; std::memcpy(&u, &x, 4); return u; }

double doubleFromBits(std::uint64_t u) { double x; std::memcpy(&x, &u, 8); return x; }
float  floatFromBits (std::uint32_t u) { float  x; std::memcpy(&x, &u, 4); return x; }

bool sameBits(double a, double b) { return doubleBits(a) == doubleBits(b); }
bool sameBits(float  a, float  b) { return floatBits(a)  == floatBits(b);  }

// ---------------------------------------------------------------------------
// Boundary-case tables.  Each entry pins the *shortest round-tripping string*
// for a specific bit pattern so a regression in the Grisu/Prettify rounding
// path is caught immediately with a human-readable label.
// ---------------------------------------------------------------------------

struct BoundaryCase {
    std::uint64_t bits;
    std::string   shortest;
    std::string   label;
};

struct BoundaryGroup {
    const char*         name;
    const BoundaryCase* cases;
    std::size_t         count;
    bool                alsoNegatives;   // run the same checks on -x
};

BoundaryCase negate(const BoundaryCase& c) {
    return { c.bits | kDoubleSignBit, "-" + c.shortest, "-" + c.label };
}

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
    {"0.1",   kBoundary0_1,       std::size(kBoundary0_1),       true},
    {"0.2",   kBoundary0_2,       std::size(kBoundary0_2),       true},
    {"0.3",   kBoundary0_3,       std::size(kBoundary0_3),       true},
    {"1/3",   kBoundaryThird,     std::size(kBoundaryThird),     true},
    {"2/3",   kBoundaryTwoThirds, std::size(kBoundaryTwoThirds), true},
    {"1e-5",  kBoundary1e_5,      std::size(kBoundary1e_5),      true},
    {"1e-10", kBoundary1e_10,     std::size(kBoundary1e_10),     true},
};

// ---------------------------------------------------------------------------
// Reusable per-case checks.  Free functions so the same logic is used by the
// positive cases and their sign-mirrored twins.
// ---------------------------------------------------------------------------

void expectFormatted(const BoundaryCase& c) {
    SCOPED_TRACE(c.label);
    EXPECT_EQ(formatDoubleFromBits(c.bits), c.shortest)
        << "bits=0x" << std::hex << c.bits << std::dec;
}

void expectRoundTrip(const BoundaryCase& c) {
    SCOPED_TRACE(c.label);
    const std::string s = formatDoubleFromBits(c.bits);
    EXPECT_EQ(doubleBits(parseDouble(s)), c.bits)
        << "formatted as '" << s << "'";
}

// For positive groups: values must ascend.  For negative groups: they must
// descend (since more-negative magnitudes come first in the source table).
void expectMonotonicDouble(const BoundaryCase* cases, std::size_t n,
                           bool negatives) {
    double prev = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        SCOPED_TRACE(cases[i].label);
        const std::uint64_t bits =
            negatives ? (cases[i].bits | kDoubleSignBit) : cases[i].bits;
        const double v = parseDouble(formatDoubleFromBits(bits));
        if (i > 0) {
            if (negatives) {
                EXPECT_LT(v, prev) << "non-monotonic at index " << i;
            } else {
                EXPECT_GT(v, prev) << "non-monotonic at index " << i;
            }
        }
        prev = v;
    }
}

void checkGroup(const BoundaryGroup& g) {
    SCOPED_TRACE(std::string("group: ") + g.name);
    for (std::size_t i = 0; i < g.count; i++) {
        expectFormatted (g.cases[i]);
        expectRoundTrip(g.cases[i]);
        if (g.alsoNegatives) {
            const BoundaryCase n = negate(g.cases[i]);
            expectFormatted (n);
            expectRoundTrip(n);
        }
    }
}

}  // namespace

// ===========================================================================
// History tests: the 0.0925 regression that motivated this suite.
// ===========================================================================

TEST(History, ZeroZeroNineTwoFive) {
    expectFormatted({doubleBits(0.0925), "0.0925", "0.0925 (exact double)"});
}

TEST(History, ZeroZeroNineTwoFiveRoundTrip) {
    expectRoundTrip({doubleBits(0.0925), "0.0925", "0.0925 (exact double)"});
}

TEST(History, ZeroZeroNineTwoFiveNeighbours) {
    for (const auto& c : kHistory0925) {
        expectFormatted(c);
        expectRoundTrip(c);
    }
}

TEST(History, ZeroZeroNineTwoFiveMonotonic) {
    expectMonotonicDouble(kHistory0925, std::size(kHistory0925), false);
}

// ===========================================================================
// Boundary tables (positive + sign-mirrored negatives).
// ===========================================================================

TEST(History, MoreBoundaries) {
    for (const auto& g : kBoundaryGroups) checkGroup(g);
}

TEST(History, MoreBoundariesRoundTrip) {
    // Round-trip is checked inside checkGroup; re-running here is deliberate
    // so the test name reports the failure category explicitly.
    for (const auto& g : kBoundaryGroups) {
        SCOPED_TRACE(std::string("group: ") + g.name);
        for (std::size_t i = 0; i < g.count; i++) {
            expectRoundTrip(g.cases[i]);
            if (g.alsoNegatives) expectRoundTrip(negate(g.cases[i]));
        }
    }
}

TEST(History, MoreBoundariesMonotonic) {
    for (const auto& g : kBoundaryGroups) {
        SCOPED_TRACE(std::string("group: ") + g.name);
        expectMonotonicDouble(g.cases, g.count, /*negatives=*/false);
        if (g.alsoNegatives)
            expectMonotonicDouble(g.cases, g.count, /*negatives=*/true);
    }
}

// ===========================================================================
// Determinism.
// ===========================================================================

TEST(Determinism, SameInputSameString) {
    const std::vector<double> inputs = {
        0.0, -0.0, 1.0, -1.0,
        0.0925, -0.0925,
        3.141592653589793, -3.141592653589793,
        1e-308, 1e308, 1e-320,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::lowest(),
        std::numeric_limits<double>::min(),
    };
    for (double x : inputs) {
        const std::string a = formatDouble(x);
        for (int k = 0; k < 5; k++) {
            EXPECT_EQ(formatDouble(x), a)
                << "x=" << std::setprecision(17) << x;
        }
    }
}

// ===========================================================================
// Round-trip fuzz + special values.
// ===========================================================================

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

TEST(RoundTrip, SignedZeroIsPreserved) {
    const std::string sp = formatDouble( 0.0);
    const std::string sn = formatDouble(-0.0);
    EXPECT_TRUE (sameBits(parseDouble(sp),  0.0)) << "got '" << sp << "'";
    EXPECT_TRUE (sameBits(parseDouble(sn), -0.0)) << "got '" << sn << "'";
    EXPECT_NE(sp, sn) << "positive and negative zero formatted identically";
    EXPECT_EQ(sn.front(), '-') << "negative zero must carry a '-' sign";
}

TEST(RoundTrip, DoubleFiniteExtremes) {
    const std::vector<double> samples = {
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::denorm_min(),
        -std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::lowest(),
    };
    for (double x : samples) {
        EXPECT_TRUE(sameBits(parseDouble(formatDouble(x)), x))
            << "x=" << std::setprecision(17) << x;
    }
}

TEST(RoundTrip, FloatExhaustive) {
    if (std::getenv("DTOA_MILO_SKIP_EXHAUSTIVE")) {
        GTEST_SKIP() << "DTOA_MILO_SKIP_EXHAUSTIVE is set";
    }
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

// ===========================================================================
// Cross-format consistency.
// ===========================================================================

TEST(CrossFormat, FloatMatchesWidenedDouble) {
    const std::vector<float> samples = {
        0.0f, -0.0f, 1.0f, -1.0f,
        0.0925f, -0.0925f,
        3.14159265f, -3.14159265f,
        2.71828f,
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

TEST(CrossFormat, SignSymmetry) {
    // For non-zero f, formatFloat(-f) must be "-" + formatFloat(f).
    // (The -0.0 case is handled separately by SignedZeroIsPreserved.)
    const std::vector<float> samples = {
        0.0925f, 3.14159265f, 1e-38f, 1e38f,
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::denorm_min(),
    };
    for (float f : samples) {
        if (!std::isfinite(f) || f == 0.0f) continue;
        EXPECT_EQ(formatFloat(-f), "-" + formatFloat(f));
    }
}

// ===========================================================================
// atof_milo interop with std::to_chars (independent shortest-string oracle).
// ===========================================================================

#if DTOA_MILO_HAVE_TO_CHARS

TEST(CrossFormat, AtofParsesStdShortestOutput) {
    std::uint64_t state = 0xC0FFEE123456789ULL;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (int i = 0; i < 100'000; i++) {
        const double x = doubleFromBits(next());
        if (!std::isfinite(x)) continue;
        char buf[64];
        auto r = std::to_chars(buf, buf + sizeof(buf), x);
        ASSERT_EQ(r.ec, std::errc{});
        const std::string s(buf, r.ptr);
        EXPECT_TRUE(sameBits(parseDouble(s), x))
            << "atof_milo(std::to_chars output) failed: x="
            << std::setprecision(17) << x << " s='" << s << "'";
    }
}

TEST(Shortest, LengthNeverExceedsStdToChars) {
    // Both dtoa_milo and std::to_chars emit a shortest round-tripping string.
    // They may differ in style ("1e+20" vs "1e20", "e+05" vs "e5") so allow
    // a couple of extra chars.  If dtoa_milo's output is significantly longer
    // than std::to_chars' for the same value, it is not shortest.
    for (const auto& g : kBoundaryGroups) {
        SCOPED_TRACE(std::string("group: ") + g.name);
        for (std::size_t i = 0; i < g.count; i++) {
            const auto& c = g.cases[i];
            SCOPED_TRACE(c.label);
            char buf[64];
            auto r = std::to_chars(buf, buf + sizeof(buf), doubleFromBits(c.bits));
            ASSERT_EQ(r.ec, std::errc{});
            const std::string stdStr(buf, r.ptr);
            const std::string ourStr = formatDoubleFromBits(c.bits);
            EXPECT_LE(ourStr.size(), stdStr.size() + 2)
                << "dtoa_milo='" << ourStr << "' std::to_chars='" << stdStr << "'";
        }
    }
}

#endif  // DTOA_MILO_HAVE_TO_CHARS
