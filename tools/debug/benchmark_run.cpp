// benchmark_run.cpp - thread-scaling benchmark scenario.
//
// Exercises the parts of the Engine API that simple_run/complex_run don't touch:
//   - constructing the Engine with different threadNum values to measure how
//     parallelism scales the step loop
//   - reset(true) between repeats of the same thread count, so each repeat
//     starts from identical initial conditions without reloading the roadnet
//
// Flow: for each thread count in --threads, construct a fresh Engine, warm it
// up, then time --steps steps; repeat --repeats times (reset+reseed between
// repeats so every repeat runs the exact same workload) and average. Report a
// table of threads / mean steps/s / mean wall ms / speedup-vs-1-thread.
//
// Why a fresh Engine per thread count: threadNum is fixed at construction (the
// worker pool and the per-thread road/intersection partitions are sized then),
// so it cannot be changed after the fact. reset() only rewinds vehicle/flow
// state, which is exactly what we need for averaging within one thread count.

#include "engine/engine.h"
#include "utility/optionparser.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace CityFlow;

namespace {

// std::getenv may return nullptr when the variable is unset; constructing a
// std::string from nullptr is undefined behavior, so guard it explicitly.
std::string getEnv(const char* name) {
    if (const char* val = std::getenv(name)) {
        return std::string(val);
    }
    return std::string();
}

// Join a directory and a relative path with exactly one separator so that both
// "/data" + "config.json" and "/data/" + "config.json" resolve correctly.
std::string joinPath(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    if (dir.back() == '/' || dir.back() == '\\') return dir + file;
    return dir + '/' + file;
}

// Split "a,b,c" into ["a","b","c"]. Trims empty fields.
std::vector<std::string> splitCsv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

// Arithmetic mean of a vector of doubles.
double mean(const std::vector<double>& xs) {
    if (xs.empty()) return 0.0;
    return std::accumulate(xs.begin(), xs.end(), 0.0) / xs.size();
}

// One measured thread count. meanStepsPerSec is the headline number; the
// per-repeat raw times are kept so the user can see variance.
struct ThreadResult {
    int    threads;
    double meanStepsPerSec;
    double meanWallMs;
    double minWallMs;
    double maxWallMs;
    std::vector<double> wallMsPerRepeat;
};

// Time `steps` steps of a *warmed-up* engine, returning wall milliseconds.
// Warm-up is run separately so it is excluded from the measurement: a cold
// engine's first steps include lazy roadnet setup and thread ramp-up.
double timeSteps(Engine& engine, size_t steps) {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < steps; ++i) {
        engine.nextStep();
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char const* argv[]) {
    optionparser::OptionParser parser(
        "CityFlow thread-scaling benchmark - throughput vs worker count");

    parser.add_option("--configFile", "-c")
            .help("config file (relative to $DATADIR)")
            .mode(optionparser::StorageMode::STORE_VALUE)
            .required(true);

    parser.add_option("--threads", "-t")
            .help("comma-separated thread counts to compare (e.g. 1,2,4,8)")
            .default_value("1,2,4")
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--steps", "-s")
            .help("timed steps per repeat")
            .default_value(1000)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--warmup", "-w")
            .help("warm-up steps before timing (excluded from measurement)")
            .default_value(200)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--repeats", "-r")
            .help("repeats per thread count (engine is reset between repeats)")
            .default_value(3)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--seed", "-d")
            .help("seed shared across all repeats for identical workloads")
            .default_value(42)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.eat_arguments(argc, argv);

    const std::string configFile = parser.get_value<std::string>("configFile");
    const std::string threadsCsv = parser.get_value<std::string>("threads");

    const int stepsRaw    = parser.get_value<int>("steps");
    const int warmupRaw   = parser.get_value<int>("warmup");
    const int repeatsRaw  = parser.get_value<int>("repeats");
    const int seed        = parser.get_value<int>("seed");
    if (stepsRaw < 1) {
        std::cerr << "error: --steps must be >= 1, got " << stepsRaw << std::endl;
        return 2;
    }
    if (warmupRaw < 0) {
        std::cerr << "error: --warmup must be non-negative, got " << warmupRaw
                  << std::endl;
        return 2;
    }
    if (repeatsRaw < 1) {
        std::cerr << "error: --repeats must be >= 1, got " << repeatsRaw
                  << std::endl;
        return 2;
    }

    // Parse thread counts and validate each is >= 1.
    std::vector<int> threadCounts;
    {
        std::vector<std::string> tok = splitCsv(threadsCsv);
        if (tok.empty()) {
            std::cerr << "error: --threads must list at least one count."
                      << std::endl;
            return 2;
        }
        for (const std::string& s : tok) {
            try {
                threadCounts.push_back(std::stoi(s));
            } catch (const std::exception&) {
                std::cerr << "error: '" << s << "' is not a valid thread count."
                          << std::endl;
                return 2;
            }
        }
    }
    for (int t : threadCounts) {
        if (t < 1) {
            std::cerr << "error: thread count must be >= 1, got " << t
                      << std::endl;
            return 2;
        }
    }

    const std::string dataDir = getEnv("DATADIR");
    if (dataDir.empty()) {
        std::cerr << "error: environment variable DATADIR is not set; cannot "
                     "locate config file '" << configFile << "'." << std::endl;
        return 2;
    }
    const std::string configPath = joinPath(dataDir, configFile);

    std::ios::sync_with_stdio(false);

    const size_t steps   = static_cast<size_t>(stepsRaw);
    const size_t warmup  = static_cast<size_t>(warmupRaw);
    const size_t repeats = static_cast<size_t>(repeatsRaw);

    try {
        std::cout << "=== Thread-Scaling Benchmark ===\n";
        std::cout << "Config:   " << configPath << '\n';
        std::cout << "Steps:    " << steps << " (warm-up " << warmup
                  << " excluded)\n";
        std::cout << "Repeats:  " << repeats << " (reset between)\n";
        std::cout << "Seed:     " << seed << '\n';
        std::cout << "Threads:  " << threadsCsv << "\n\n";

        std::vector<ThreadResult> results;
        results.reserve(threadCounts.size());

        for (int t : threadCounts) {
            // Fresh engine per thread count: threadNum fixes the worker pool
            // size and the per-thread road/intersection partition layout, so it
            // can only be set at construction time.
            Engine engine(configPath, t);

            std::vector<double> wallMs;
            wallMs.reserve(repeats);
            for (size_t r = 0; r < repeats; ++r) {
                // reset(true) rewinds vehicle/flow state and the RNG, so every
                // repeat runs the identical traffic demand. The first repeat
                // also benefits from reset (the constructor leaves the engine
                // ready, but reset guarantees a clean, seeded start).
                engine.reset(true);
                engine.setRandomSeed(seed);

                for (size_t w = 0; w < warmup; ++w) {
                    engine.nextStep();
                }
                wallMs.push_back(timeSteps(engine, steps));
            }

            const double mMs = mean(wallMs);
            ThreadResult tr;
            tr.threads          = t;
            tr.meanWallMs       = mMs;
            tr.minWallMs        = *std::min_element(wallMs.begin(), wallMs.end());
            tr.maxWallMs        = *std::max_element(wallMs.begin(), wallMs.end());
            tr.meanStepsPerSec  = (mMs > 0.0)
                ? (static_cast<double>(steps) * 1000.0 / mMs) : 0.0;
            tr.wallMsPerRepeat  = std::move(wallMs);
            results.push_back(std::move(tr));
        }

        // The 1-thread baseline anchors the speedup column. If the user didn't
        // include 1 in --threads, fall back to the smallest count they gave.
        double baselineStepsPerSec = 0.0;
        if (!results.empty()) baselineStepsPerSec = results.front().meanStepsPerSec;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "threads   steps/s     wall(ms)    min(ms)    max(ms)"
                     "    speedup\n";
        for (const auto& tr : results) {
            const double speedup = (tr.meanStepsPerSec > 0.0 && baselineStepsPerSec > 0.0)
                ? (tr.meanStepsPerSec / baselineStepsPerSec) : 0.0;
            std::cout << std::setw(6) << tr.threads << "   "
                      << std::setw(9) << tr.meanStepsPerSec << "   "
                      << std::setw(9) << tr.meanWallMs << "   "
                      << std::setw(9) << tr.minWallMs << "   "
                      << std::setw(9) << tr.maxWallMs << "   "
                      << std::setw(7) << speedup << "x\n";
        }

        // Per-repeat raw times so variance is visible (one thread count that
        // intermittently stalls shows up as a wide min/max spread).
        std::cout << "\n--- Per-repeat wall time (ms) ---\n";
        for (const auto& tr : results) {
            std::cout << "t=" << tr.threads << ":";
            for (double ms : tr.wallMsPerRepeat) {
                std::cout << " " << ms;
            }
            std::cout << '\n';
        }

        // A closing note on interpretation: CityFlow partitions roads /
        // intersections across worker threads, so gains saturate once the
        // partition count is reached; speedup > partition size is not expected.
        std::cout << "\nNote: speedup is relative to the first row (" << results.front().threads
                  << " thread" << (results.front().threads == 1 ? "" : "s")
                  << "). Diminishing returns past the roadnet's partition count "
                  << "are expected.\n";

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    } catch (...) {
        std::cerr << "error: unknown exception during benchmark." << std::endl;
        return 3;
    }

    return 0;
}
