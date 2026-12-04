// snapshot_run.cpp - snapshot/resume determinism scenario.
//
// Exercises the parts of the Engine API that simple_run/complex_run don't touch:
//   - snapshot() to capture the full engine state into an Archive
//   - load(Archive) to rewind the engine back to that captured state
//
// Flow: run --prefix steps, snapshot, run --suffix steps (producing state A),
// then load() the snapshot and run the same --suffix steps again (producing
// state B). If snapshot/load is faithful and the engine is deterministic, A and
// B must match to floating-point epsilon on every vehicle's speed and distance,
// the vehicle count, the simulation clock, and the average travel time. The
// runner prints a field-by-field comparison and a PASS/FAIL verdict.
//
// This is the check you'd run after touching Archive, the serialization code, or
// anything in the RNG / thread-partition path: a regression here means replays
// from a checkpoint would silently diverge from the original run.

#include "engine/engine.h"
#include "utility/optionparser.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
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

// A captured fleet state at one instant: the per-vehicle speed/distance maps
// plus the scalar aggregates the engine reports. Two of these (A and B) are
// compared after the rewind.
struct FleetState {
    size_t vehicleCount;
    double currentTime;
    double avgTravelTime;
    std::map<std::string, double> speeds;
    std::map<std::string, double> distances;
};

// Capture the current fleet state. The maps are keyed by vehicle id, so the
// comparison can detect both missing vehicles and per-vehicle drift.
FleetState capture(const Engine& engine) {
    FleetState s;
    s.vehicleCount   = engine.getVehicleCount();
    s.currentTime    = engine.getCurrentTime();
    s.avgTravelTime  = engine.getAverageTravelTime();
    s.speeds         = engine.getVehicleSpeed();
    s.distances      = engine.getVehicleDistance();
    return s;
}

// |a - b| <= eps. Tolerant comparison for the floating-point fields; speeds and
// distances go through doubles internally so bit-exact equality is too strict.
bool approxEqual(double a, double b, double eps) {
    return std::fabs(a - b) <= eps;
}

}  // namespace

int main(int argc, char const* argv[]) {
    optionparser::OptionParser parser(
        "CityFlow snapshot/load determinism check");

    parser.add_option("--configFile", "-c")
            .help("config file (relative to $DATADIR)")
            .mode(optionparser::StorageMode::STORE_VALUE)
            .required(true);

    parser.add_option("--threadNum", "-t")
            .help("number of worker threads (>= 1)")
            .default_value(1)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--seed", "-r")
            .help("deterministic random seed")
            .default_value(42)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--prefix", "-p")
            .help("steps to run before snapshotting")
            .default_value(500)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--suffix", "-s")
            .help("steps to run after snapshot (and again after load)")
            .default_value(500)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--eps", "-e")
            .help("tolerance for floating-point field comparison")
            .default_value(1e-6)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.eat_arguments(argc, argv);

    const std::string configFile = parser.get_value<std::string>("configFile");
    const int threadNum = parser.get_value<int>("threadNum");
    const int seed      = parser.get_value<int>("seed");
    const int prefixRaw = parser.get_value<int>("prefix");
    const int suffixRaw = parser.get_value<int>("suffix");
    const double eps    = parser.get_value<double>("eps");
    if (threadNum < 1) {
        std::cerr << "error: --threadNum must be >= 1, got " << threadNum
                  << std::endl;
        return 2;
    }
    if (prefixRaw < 0 || suffixRaw < 0) {
        std::cerr << "error: --prefix/--suffix must be non-negative." << std::endl;
        return 2;
    }
    if (eps <= 0.0) {
        std::cerr << "error: --eps must be positive, got " << eps << std::endl;
        return 2;
    }

    const std::string dataDir = getEnv("DATADIR");
    if (dataDir.empty()) {
        std::cerr << "error: environment variable DATADIR is not set; cannot "
                     "locate config file '" << configFile << "'." << std::endl;
        return 2;
    }
    const std::string configPath = joinPath(dataDir, configFile);

    std::ios::sync_with_stdio(false);

    const size_t prefix = static_cast<size_t>(prefixRaw);
    const size_t suffix = static_cast<size_t>(suffixRaw);

    try {
        Engine engine(configPath, threadNum);
        engine.setRandomSeed(seed);

        std::cout << "=== Snapshot/Load Determinism Check ===\n";
        std::cout << "Config:   " << configPath << '\n';
        std::cout << "Threads:  " << threadNum << '\n';
        std::cout << "Seed:     " << seed << '\n';
        std::cout << "Prefix:   " << prefix << " steps (then snapshot)\n";
        std::cout << "Suffix:   " << suffix << " steps (run twice)\n";
        std::cout << "Eps:      " << eps << "\n\n";

        // ----- Prefix: drive the engine forward, then checkpoint.
        for (size_t i = 0; i < prefix; ++i) {
            engine.nextStep();
        }
        // snapshot() returns an Archive by value; load() takes it back by const
        // ref. The Archive holds the full state (vehicles, flows, RNG, signal
        // timers), so resuming from it must reproduce the suffix exactly.
        auto snap = engine.snapshot();
        std::cout << "Snapshot taken at step " << prefix
                  << " (" << engine.getVehicleCount() << " vehicles).\n";

        // ----- Suffix run A: the original continuation.
        for (size_t i = 0; i < suffix; ++i) {
            engine.nextStep();
        }
        const FleetState stateA = capture(engine);

        // ----- Rewind: load() the snapshot, then re-run the suffix.
        // If load() is faithful, the engine is now in exactly the state it was
        // at step `prefix`, and the next `suffix` steps must reproduce A.
        engine.load(snap);
        for (size_t i = 0; i < suffix; ++i) {
            engine.nextStep();
        }
        const FleetState stateB = capture(engine);

        // ----- Compare A and B field by field.
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "\n--- Comparison (A = original suffix, B = post-rewind suffix) ---\n";

        bool ok = true;

        ok &= approxEqual(stateA.currentTime, stateB.currentTime, eps);
        std::cout << "currentTime:     A=" << stateA.currentTime
                  << "  B=" << stateB.currentTime
                  << "  " << (approxEqual(stateA.currentTime, stateB.currentTime, eps) ? "OK" : "MISMATCH")
                  << '\n';

        ok &= approxEqual(stateA.avgTravelTime, stateB.avgTravelTime, eps);
        std::cout << "avgTravelTime:   A=" << stateA.avgTravelTime
                  << "  B=" << stateB.avgTravelTime
                  << "  " << (approxEqual(stateA.avgTravelTime, stateB.avgTravelTime, eps) ? "OK" : "MISMATCH")
                  << '\n';

        ok &= (stateA.vehicleCount == stateB.vehicleCount);
        std::cout << "vehicleCount:    A=" << stateA.vehicleCount
                  << "  B=" << stateB.vehicleCount
                  << "  " << (stateA.vehicleCount == stateB.vehicleCount ? "OK" : "MISMATCH")
                  << '\n';

        // Set-of-ids comparison: a vehicle present in A but not B (or vice
        // versa) is a hard mismatch even before looking at numbers.
        size_t idMismatches = 0;
        for (const auto& kv : stateA.speeds) {
            if (stateB.speeds.find(kv.first) == stateB.speeds.end()) {
                ++idMismatches;
            }
        }
        for (const auto& kv : stateB.speeds) {
            if (stateA.speeds.find(kv.first) == stateA.speeds.end()) {
                ++idMismatches;
            }
        }
        ok &= (idMismatches == 0);
        std::cout << "vehicle ids:     A=" << stateA.speeds.size()
                  << "  B=" << stateB.speeds.size()
                  << "  missing=" << idMismatches
                  << "  " << (idMismatches == 0 ? "OK" : "MISMATCH") << '\n';

        // Per-vehicle speed / distance drift. Count how many vehicles exceed
        // eps on either field; report the worst offender for triage.
        size_t speedDrift = 0, distDrift = 0;
        double worstSpeedErr = 0.0, worstDistErr = 0.0;
        std::string worstId;
        for (const auto& kv : stateA.speeds) {
            auto bit = stateB.speeds.find(kv.first);
            if (bit == stateB.speeds.end()) continue;
            const double serr = std::fabs(kv.second - bit->second);
            if (serr > eps) {
                ++speedDrift;
                if (serr > worstSpeedErr) {
                    worstSpeedErr = serr;
                    worstId = kv.first;
                }
            }
            auto dit = stateB.distances.find(kv.first);
            if (dit != stateB.distances.end()) {
                const auto ait = stateA.distances.find(kv.first);
                if (ait != stateA.distances.end()) {
                    const double derr = std::fabs(ait->second - dit->second);
                    if (derr > eps) {
                        ++distDrift;
                        if (derr > worstDistErr) {
                            worstDistErr = derr;
                        }
                    }
                }
            }
        }
        ok &= (speedDrift == 0 && distDrift == 0);
        std::cout << "speed drift:     " << speedDrift
                  << " vehicles over eps (worst " << worstSpeedErr;
        if (!worstId.empty()) std::cout << " on " << worstId;
        std::cout << ")  " << (speedDrift == 0 ? "OK" : "MISMATCH") << '\n';
        std::cout << "distance drift:  " << distDrift
                  << " vehicles over eps (worst " << worstDistErr
                  << ")  " << (distDrift == 0 ? "OK" : "MISMATCH") << '\n';

        std::cout << "\nVERDICT: " << (ok ? "PASS - snapshot/load is deterministic."
                                          : "FAIL - rewind diverged from original run.")
                  << '\n';
        if (!ok) {
            // Non-zero exit so a CI step can detect the regression.
            return 5;
        }

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    } catch (...) {
        std::cerr << "error: unknown exception during scenario." << std::endl;
        return 3;
    }

    return 0;
}
