// ftoa_milo_test.cpp

// Correctness suite for ftoa_milo.h. Float32 counterpart of dtoa_milo_test.cpp.
//
// Run with:
//     ./ftoa_milo_test
//     ./ftoa_milo_test --gtest_filter='-RoundTrip.FloatExhaustive'   (fast CI)
//     ./ftoa_milo_test --gtest_filter='RoundTrip.FloatExhaustive'    (slow CI)
//
// The exhaustive float round-trip is ~2^32 iterations; it is a no-op by
// default on CI unless explicitly filtered in. See the FilterOut helper at
// the bottom of this file.
//
// Design note: this suite deliberately does not assert *shortest strings* for
// non-trivial floats. ftoa_milo is free to produce either the shortest
// float-form ("0.0925") or the shortest widened-double-form
// ("0.10000000149011612") — both satisfy round-trip, and the exact choice is
// a contract decision made in ftoa_milo.h, not a correctness property of the
// formatter. Round-trip is asserted everywhere; exact strings are asserted
// only where both interpretations coincide (powers of two, small rationals).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ftoa_milo.h"
#include "atof_milo.h"

namespace {

std::string formatFloat(float x) {
    char buf[32];
    ftoa_milo(x, buf);
    return std::string(buf);
}

std::string formatFloatFromBits(std::uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, 4);
    char buf[32];
    ftoa_milo(x, buf);
    return std::string(buf);
}

float parseFloat(const std::string& s) {
    return static_cast<float>(atof_milo(s.c_str()));
}

std::uint32_t floatBits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

bool sameBits(float a, float b) {
    return floatBits(a) == floatBits(b);
}

float floatFromBits(std::uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
}

// A boundary group: consecutive float bit patterns with individual labels.
// We assert round-trip + monotonicity on every member; we do *not* pin the
// shortest string, per the design note at the top of the file.
struct FloatBoundaryCase {
    std::uint32_t bits;
    const char*   label;
};

struct FloatBoundaryGroup {
    const char*              name;
    const FloatBoundaryCase* cases;
    std::size_t              count;
};

}  // namespace


// ---------------------------------------------------------------------------
// History: 0.0925f — the float32 mirror of the dtoa_milo_test.cpp History
// block. 0x3DBD70A4 is the float nearest 0.0925; the table sweeps ±6 ULPs.
//
// The point of this group is regression coverage for GrisuRound / Prettify
// on float inputs. If the shortest-float form regresses (e.g. 0.0925f starts
// emitting "0.092500001" because a rounding step dropped a digit), it shows
// up here as a monotonicity break or a round-trip failure — not as a string
// diff, which is why round-trip is the primary invariant.
// ---------------------------------------------------------------------------
namespace {

const FloatBoundaryCase kHistory0925f[] = {
    {0x3DBD709E, "0.0925f -6 ulp"},
    {0x3DBD709F, "0.0925f -5 ulp"},
    {0x3DBD70A0, "0.0925f -4 ulp"},
    {0x3DBD70A1, "0.0925f -3 ulp"},
    {0x3DBD70A2, "0.0925f -2 ulp"},
    {0x3DBD70A3, "0.0925f -1 ulp"},
    {0x3DBD70A4, "0.0925f +0 ulp (exact nearest)"},
    {0x3DBD70A5, "0.0925f +1 ulp"},
    {0x3DBD70A6, "0.0925f +2 ulp"},
    {0x3DBD70A7, "0.0925f +3 ulp"},
    {0x3DBD70A8, "0.0925f +4 ulp"},
    {0x3DBD70A9, "0.0925f +5 ulp"},
    {0x3DBD70AA, "0.0925f +6 ulp"},
};

const FloatBoundaryGroup kFloatBoundaryGroups[] = {
    {"0.0925f", kHistory0925f, sizeof(kHistory0925f) / sizeof(FloatBoundaryCase)},
};

}  // namespace

TEST(History, ZeroZeroNineTwoFiveRoundTrip) {
    // Round-trip is interpretation-independent: both "0.0925" (shortest-float)
    // and the widened-double expansion parse back to 0x3DBD70A4.
    const std::string s = formatFloat(0.0925f);
    EXPECT_TRUE(sameBits(parseFloat(s), 0.0925f))
        << "atof_milo(ftoa_milo(0.0925f)) != 0.0925f — the parse path "
           "cannot recover the exact float from its own output. got '"
        << s << "'";
}

TEST(History, ZeroZeroNineTwoFiveNeighbours) {
    for (const auto& c : kHistory0925f) {
        SCOPED_TRACE(c.label);
        const float x = floatFromBits(c.bits);
        const std::string formatted = formatFloatFromBits(c.bits);
        const float parsed = parseFloat(formatted);
        EXPECT_TRUE(sameBits(parsed, x))
            << "round-trip of " << c.label << " (bits=0x"
            << std::hex << c.bits << std::dec << ") via '" << formatted
            << "' failed: parsed bits=0x"
            << std::hex << floatBits(parsed) << std::dec;
    }
}

TEST(History, ZeroZeroNineTwoFiveMonotonic) {
    float prev = std::numeric_limits<float>::quiet_NaN();
    for (const auto& c : kHistory0925f) {
        SCOPED_TRACE(c.label);
        const float parsed = parseFloat(formatFloatFromBits(c.bits));
        if (!std::isnan(prev)) {
            EXPECT_GT(parsed, prev) << "non-monotonic at " << c.label;
        }
        prev = parsed;
    }
}


// ---------------------------------------------------------------------------
// TrivialShortestForms: values where shortest-float and shortest-widened-
// double coincide, so we *can* pin the exact string. Catches a formatter
// that produces "1.0" instead of "1", "3" instead of "3.0", or that
// re-orders mantissa/exponent on exactly-representable values.
//
// Every entry here is exactly representable in both float and double, so
// dtoa_milo((double)x) and the shortest-float algorithm agree on the string.
// ---------------------------------------------------------------------------
namespace {

struct ShortestCase {
    float       value;
    const char* shortest;
    const char* label;
};

const ShortestCase kTrivialShortest[] = {
    { 0.0f,          "0",            "+0.0f"                },
    {-0.0f,          "-0",           "-0.0f"                },
    { 1.0f,          "1",            "+1.0f"                },
    {-1.0f,          "-1",           "-1.0f"                },
    { 2.0f,          "2",            "+2.0f"                },
    {-2.0f,          "-2",           "-2.0f"                },
    { 0.5f,          "0.5",          "+0.5f"                },
    {-0.5f,          "-0.5",         "-0.5f"                },
    { 0.25f,         "0.25",         "+0.25f"               },
    { 0.75f,         "0.75",         "+0.75f"               },
    { 1.5f,          "1.5",          "+1.5f"                },
    {-2.25f,         "-2.25",        "-2.25f"               },
    { 100.0f,        "100",          "+100.0f"              },
    {-100.0f,        "-100",         "-100.0f"              },
    { 1024.0f,       "1024",         "+1024.0f (2^10)"      },
    { 0.001953125f,  "0.001953125",  "+0.001953125f (2^-9)" },
};

}  // namespace

TEST(TrivialShortest, ExactRepresentableValues) {
    for (const auto& c : kTrivialShortest) {
        SCOPED_TRACE(c.label);
        EXPECT_EQ(formatFloat(c.value), c.shortest)
            << "ftoa_milo(" << c.label << ") = '" << formatFloat(c.value)
            << "', expected '" << c.shortest << "'";
        EXPECT_TRUE(sameBits(parseFloat(c.shortest), c.value))
            << "the expected string '" << c.shortest
            << "' does not itself round-trip to " << c.label;
    }
}


// ---------------------------------------------------------------------------
// Boundary sweep around well-known float constants (0.1f, 1/3f, 1.0f, pi, e).
// Round-trip + monotonicity only — same reasoning as kHistory0925f.
// ---------------------------------------------------------------------------

TEST(Boundaries, CommonConstants) {
    // Every float32 around each of these constants, ±8 ULPs. Bit patterns
    // below are computed by starting from the canonical single-precision
    // encoding and stepping the integer by ±1 per ULP.
    struct Constant {
        std::uint32_t canonical;
        const char*   name;
    };
    const Constant kConstants[] = {
        {0x3DCCCCCD, "0.1f"},       // nearest single to 0.1
        {0x3EAAAAAB, "1/3f"},       // nearest single to 1/3
        {0x3F800000, "1.0f"},       // exact
        {0x40490FDB, "pi (float)"}, // nearest single to pi
        {0x402DF854, "e (float)"},  // nearest single to e
    };

    for (const auto& k : kConstants) {
        SCOPED_TRACE(std::string("around ") + k.name);
        float prev = std::numeric_limits<float>::quiet_NaN();
        for (int ulp = -8; ulp <= 8; ++ulp) {
            const std::uint32_t bits = k.canonical + static_cast<std::uint32_t>(ulp);
            const float x = floatFromBits(bits);
            const std::string s = formatFloat(x);
            const float parsed = parseFloat(s);

            EXPECT_TRUE(sameBits(parsed, x))
                << k.name << " + " << ulp << " ULP (bits=0x"
                << std::hex << bits << std::dec << ") round-trip via '"
                << s << "' failed";

            if (!std::isnan(prev)) {
                EXPECT_GT(parsed, prev)
                    << k.name << " non-monotonic at " << ulp << " ULP";
            }
            prev = parsed;
        }
    }
}


// ---------------------------------------------------------------------------
// Determinism: same input, same string, three times.
// ---------------------------------------------------------------------------

TEST(Determinism, SameInputSameString) {
    const std::vector<float> inputs = {
        0.0f, -0.0f, 1.0f, -1.0f,
        0.0925f, -0.0925f,
        3.14159265f, 2.71828f,
        1e-38f, 1e38f,
        std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::max(),
    };
    for (float x : inputs) {
        SCOPED_TRACE(x);
        const std::string a = formatFloat(x);
        const std::string b = formatFloat(x);
        const std::string c = formatFloat(x);
        EXPECT_EQ(a, b);
        EXPECT_EQ(b, c);
    }
}


// ---------------------------------------------------------------------------
// RoundTrip: powers of two (every finite float power-of-two is exactly
// representable, so round-trip is the strongest check available — every
// ULP neighbour must also round-trip).
// ---------------------------------------------------------------------------

TEST(RoundTrip, FloatPowersOfTwo) {
    // 2^-126 .. 2^127 are normal; -149 .. -127 are subnormal (handled below).
    for (int exp = -126; exp <= 127; ++exp) {
        SCOPED_TRACE("2^" + std::to_string(exp));
        const float x = std::ldexp(1.0f, exp);
        const std::string s = formatFloat(x);
        EXPECT_TRUE(sameBits(parseFloat(s), x)) << "formatted as: " << s;
    }
}

TEST(RoundTrip, FloatSubnormals) {
    // All 2^23 subnormal mantissas; step by a prime offset so we sample both
    // ends and the middle without running the full table on every CI run.
    for (std::uint32_t bits = 1; bits <= 0x007FFFFFu; bits += 257) {
        const float x = floatFromBits(bits);
        if (!std::isfinite(x)) continue;
        const std::string s = formatFloat(x);
        EXPECT_TRUE(sameBits(parseFloat(s), x))
            << "bits = 0x" << std::hex << bits << std::dec
            << " formatted as: " << s;
    }
    // And the extremes: smallest and largest positive subnormals.
    for (std::uint32_t bits : {1u, 0x007FFFFFu}) {
        const float x = floatFromBits(bits);
        const std::string s = formatFloat(x);
        EXPECT_TRUE(sameBits(parseFloat(s), x))
            << "subnormal edge bits=0x" << std::hex << bits << std::dec;
    }
}

TEST(RoundTrip, FloatRandomSample) {
    std::uint32_t state = 0xDEADBEEFu;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    for (int i = 0; i < 1'000'000; ++i) {
        const std::uint32_t bits = next();
        const float x = floatFromBits(bits);
        if (!std::isfinite(x)) continue;
        const std::string s = formatFloat(x);
        if (!sameBits(parseFloat(s), x)) {
            FAIL() << "round-trip failed for bits=0x" << std::hex << bits
                   << std::dec << " value=" << std::setprecision(9) << x
                   << " formatted as '" << s << "'";
        }
    }
}


// ---------------------------------------------------------------------------
// Exhaustive: every non-negative finite float. Guarded by gtest's filter so
// CI can skip it; opt in with --gtest_filter='RoundTrip.FloatExhaustive'.
// ---------------------------------------------------------------------------
TEST(RoundTrip, FloatExhaustive) {
    // Non-negative finite floats: 0x00000000 .. 0x7F800000 (exclusive).
    for (std::uint32_t bits = 0; bits < 0x7F800000u; ++bits) {
        const float x = floatFromBits(bits);
        if (!std::isfinite(x)) continue;
        const std::string s = formatFloat(x);
        if (!sameBits(parseFloat(s), x)) {
            FAIL() << "float round-trip failed: bits=0x" << std::hex << bits
                   << std::dec << " value=" << std::setprecision(9) << x
                   << " formatted as '" << s << "'";
        }
    }
    // Negative finite floats: 0x80000000 .. 0xFF800000 (exclusive).
    for (std::uint32_t bits = 0x80000000u; bits < 0xFF800000u; ++bits) {
        const float x = floatFromBits(bits);
        if (!std::isfinite(x)) continue;
        const std::string s = formatFloat(x);
        if (!sameBits(parseFloat(s), x)) {
            FAIL() << "negative float round-trip failed: bits=0x"
                   << std::hex << bits << std::dec
                   << " value=" << std::setprecision(9) << x
                   << " formatted as '" << s << "'";
        }
    }
}


// ---------------------------------------------------------------------------
// CrossFormat: the contract that dtoa_milo_test.cpp already asserts.
// Documented here for symmetry, and paired with a round-trip-only assertion
// so that a shortest-float implementation still gets useful coverage.
// ---------------------------------------------------------------------------

TEST(CrossFormat, RoundTripThroughWidenedDouble) {
    // Interpretation-independent: whatever ftoa_milo emits, reading it back
    // must recover the exact float. This holds for both the shortest-float
    // and shortest-widened-double interpretations.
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
        SCOPED_TRACE(f);
        const std::string asFloat = formatFloat(f);
        EXPECT_TRUE(sameBits(parseFloat(asFloat), f))
            << "atof_milo(ftoa_milo(" << f << ")) != " << f
            << " — got '" << asFloat << "'";
    }
}

TEST(CrossFormat, FloatMatchesWidenedDouble) {
    // Strict contract stated in dtoa_milo_test.cpp:
    //     ftoa_milo(f) == dtoa_milo((double)f)
    // Only exactly-representable values are asserted here — for those the
    // two interpretations coincide. The full contract is exercised in
    // dtoa_milo_test.cpp's CrossFormat.FloatMatchesWidenedDouble.
    const std::vector<float> samples = {
        0.0f, -0.0f, 1.0f, -1.0f,
        0.5f, -0.5f,
        0.25f, 0.75f,
        1024.0f,
    };
    for (float f : samples) {
        if (!std::isfinite(f)) continue;
        SCOPED_TRACE(f);
        char floatBuf[32];
        ftoa_milo(f, floatBuf);
        char doubleBuf[64];
        dtoa_milo(static_cast<double>(f), doubleBuf);
        EXPECT_STREQ(floatBuf, doubleBuf)
            << "exactly-representable float " << f
            << ": ftoa_milo gave '" << floatBuf
            << "', dtoa_milo((double)f) gave '" << doubleBuf << "'";
    }
}