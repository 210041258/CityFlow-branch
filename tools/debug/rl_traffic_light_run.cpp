// rl_traffic_light_run.cpp - fixed-time signal control scenario.
//
// Exercises the parts of the Engine API that simple_run/complex_run don't touch:
//   - setTrafficLightPhase(intersectionId, phaseIndex) to override signals
//   - reset() to run a clean baseline against the same engine
//   - getLaneWaitingVehicleCount / getAverageTravelTime to score the policy
//
// The Engine API does not expose intersection IDs or phase counts, so the user
// supplies the lights to control and the cycle shape on the command line. The
// runner then runs the same totalStep count twice - once with the engine's
// default signal policy (baseline), once with a fixed-time rotator over the
// listed intersections (controlled) - and prints a side-by-side comparison so
// you can see whether the hand-tuned cycle beats the default.

#include "engine/engine.h"
#include "utility/optionparser.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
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

// Sum the values of a std::map<std::string, V>.
template <typename V>
V sumValues(const std::map<std::string, V>& m) {
    V s = V{};
    for (const auto& kv : m) s += kv.second;
    return s;
}

// Split "a,b,c" into ["a","b","c"]. Trims empty fields so trailing commas
// don't produce phantom intersection IDs that setTrafficLightPhase would reject.
std::vector<std::string> splitCsv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

// One measurement of the network state at a sample point. Used to draw the
// queue-length time series for each policy.
struct Sample {
    size_t step;
    int    waitingTotal;
    int    laneTotal;
    size_t vehicleCount;
};

// Result of one full policy run (baseline or controlled).
struct RunResult {
    double wallSec;
    double avgTravelTime;
    int    finalWaiting;
    int    finalLaneTotal;
    size_t finalVehicles;
    std::vector<Sample> samples;
};

// Run totalStep steps of the engine under a given signal policy.
//
// `policy` is invoked once per step BEFORE nextStep(), so it can call
// setTrafficLightPhase on whatever intersections it wants. Pass nullptr for the
// baseline (engine default signals).
RunResult runPolicy(Engine& engine, size_t totalStep, size_t sampleInterval,
                    size_t seed,
                    const std::function<void(Engine&, size_t)>& policy) {
    // reset(true) wipes vehicle/flow state and reseeds the RNG so both policies
    // start from the exact same initial conditions - the only difference is the
    // signal control. Without this the controlled run would inherit the
    // baseline's residual traffic and the comparison would be meaningless.
    engine.reset(true);
    engine.setRandomSeed(static_cast<int>(seed));

    RunResult r;
    if (sampleInterval > 0) {
        r.samples.reserve(totalStep / sampleInterval + 1);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t step = 0; step < totalStep; ++step) {
        if (policy) policy(engine, step);
        engine.nextStep();

        if (sampleInterval > 0 && step % sampleInterval == 0) {
            const auto lwvc = engine.getLaneWaitingVehicleCount();
            const auto lvc  = engine.getLaneVehicleCount();
            r.samples.push_back(Sample{
                step,
                sumValues<int>(lwvc),
                sumValues<int>(lvc),
                engine.getVehicleCount()
            });
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    r.wallSec         = std::chrono::duration<double>(t1 - t0).count();
    r.avgTravelTime   = engine.getAverageTravelTime();
    r.finalWaiting    = sumValues<int>(engine.getLaneWaitingVehicleCount());
    r.finalLaneTotal  = sumValues<int>(engine.getLaneVehicleCount());
    r.finalVehicles   = engine.getVehicleCount();
    return r;
}

}  // namespace

int main(int argc, char const* argv[]) {
    optionparser::OptionParser parser(
        "CityFlow fixed-time traffic-light scenario - baseline vs controlled");

    parser.add_option("--configFile", "-c")
            .help("config file (relative to $DATADIR)")
            .mode(optionparser::StorageMode::STORE_VALUE)
            .required(true);

    parser.add_option("--totalStep", "-s")
            .help("simulation steps per policy run")
            .default_value(1000)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--threadNum", "-t")
            .help("number of worker threads (>= 1)")
            .default_value(1)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--seed", "-r")
            .help("RNG seed shared by both policy runs")
            .default_value(42)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--lights", "-l")
            .help("comma-separated intersection IDs to control (e.g. i_0_0,i_1_1)")
            .mode(optionparser::StorageMode::STORE_VALUE)
            .required(true);

    parser.add_option("--phaseCount", "-n")
            .help("number of phases in a full signal cycle (>= 1)")
            .default_value(2)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--phaseLen", "-d")
            .help("steps each phase lasts before rotating")
            .default_value(10)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--sampleInterval", "-i")
            .help("sample queue length every N steps (0 = off)")
            .default_value(50)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.eat_arguments(argc, argv);

    const std::string configFile = parser.get_value<std::string>("configFile");
    const std::string lightsCsv  = parser.get_value<std::string>("lights");

    const int totalStepRaw = parser.get_value<int>("totalStep");
    const int threadNum    = parser.get_value<int>("threadNum");
    const int seed         = parser.get_value<int>("seed");
    const int phaseCount   = parser.get_value<int>("phaseCount");
    const int phaseLen     = parser.get_value<int>("phaseLen");
    const int sampleIntRaw = parser.get_value<int>("sampleInterval");
    if (totalStepRaw < 0) {
        std::cerr << "error: --totalStep must be non-negative, got "
                  << totalStepRaw << std::endl;
        return 2;
    }
    if (threadNum < 1) {
        std::cerr << "error: --threadNum must be >= 1, got "
                  << threadNum << std::endl;
        return 2;
    }
    if (phaseCount < 1) {
        std::cerr << "error: --phaseCount must be >= 1, got "
                  << phaseCount << std::endl;
        return 2;
    }
    if (phaseLen < 1) {
        std::cerr << "error: --phaseLen must be >= 1, got "
                  << phaseLen << std::endl;
        return 2;
    }
    if (sampleIntRaw < 0) {
        std::cerr << "error: --sampleInterval must be non-negative, got "
                  << sampleIntRaw << std::endl;
        return 2;
    }

    const std::vector<std::string> lights = splitCsv(lightsCsv);
    if (lights.empty()) {
        std::cerr << "error: --lights must list at least one intersection ID."
                  << std::endl;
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

    const size_t totalStep      = static_cast<size_t>(totalStepRaw);
    const size_t sampleInterval = static_cast<size_t>(sampleIntRaw);

    // The controlled policy: every --phaseLen steps, advance the active phase
    // on every listed intersection by one, wrapping at --phaseCount. This is a
    // fixed-time controller (no feedback) - the simplest thing you'd compare an
    // RL policy against.
    const auto controlled = [&](Engine& eng, size_t step) {
        const int phase = static_cast<int>((step / static_cast<size_t>(phaseLen))
                                           % static_cast<size_t>(phaseCount));
        for (const std::string& id : lights) {
            eng.setTrafficLightPhase(id, phase);
        }
    };

    try {
        Engine engine(configPath, threadNum);

        std::cout << "=== Traffic-Light Scenario ===\n";
        std::cout << "Config:      " << configPath << '\n';
        std::cout << "Steps:       " << totalStep << '\n';
        std::cout << "Threads:     " << threadNum << '\n';
        std::cout << "Seed:        " << seed << '\n';
        std::cout << "Lights:      " << lights.size() << " intersections ("
                  << lightsCsv << ")\n";
        std::cout << "Cycle:       " << phaseCount << " phases x "
                  << phaseLen << " steps\n\n";

        // Pass nullptr as the policy to get the engine's default signal behavior.
        const RunResult baseline =
            runPolicy(engine, totalStep, sampleInterval,
                      static_cast<size_t>(seed), nullptr);
        const RunResult controlledR =
            runPolicy(engine, totalStep, sampleInterval,
                      static_cast<size_t>(seed), controlled);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "--- Results ---\n";
        std::cout << "                  baseline    controlled    delta\n";
        std::cout << "avg travel (s)   ";
        std::cout << std::setw(10) << baseline.avgTravelTime << "   "
                  << std::setw(10) << controlledR.avgTravelTime << "   "
                  << std::setw(10)
                  << (controlledR.avgTravelTime - baseline.avgTravelTime)
                  << '\n';
        std::cout << "final waiting   ";
        std::cout << std::setw(10) << baseline.finalWaiting << "   "
                  << std::setw(10) << controlledR.finalWaiting << "   "
                  << std::setw(10)
                  << (controlledR.finalWaiting - baseline.finalWaiting)
                  << '\n';
        std::cout << "final on-lane   ";
        std::cout << std::setw(10) << baseline.finalLaneTotal << "   "
                  << std::setw(10) << controlledR.finalLaneTotal << "   "
                  << std::setw(10)
                  << (controlledR.finalLaneTotal - baseline.finalLaneTotal)
                  << '\n';
        std::cout << "wall time (s)   ";
        std::cout << std::setw(10) << baseline.wallSec << "   "
                  << std::setw(10) << controlledR.wallSec << "   "
                  << std::setw(10)
                  << (controlledR.wallSec - baseline.wallSec)
                  << '\n';

        // The headline number: lower avg travel time means the controller got
        // vehicles through the network faster.
        if (controlledR.avgTravelTime < baseline.avgTravelTime) {
            std::cout << "\nVERDICT: controlled cycle beats baseline by "
                      << (baseline.avgTravelTime - controlledR.avgTravelTime)
                      << "s avg travel.\n";
        } else {
            std::cout << "\nVERDICT: baseline is better (or equal); controlled "
                      << "is worse by "
                      << (controlledR.avgTravelTime - baseline.avgTravelTime)
                      << "s avg travel.\n";
        }

        // Queue-length time series so the comparison can be plotted. Two
        // tab-separated columns per policy, indexed by sample step.
        if (!baseline.samples.empty()) {
            std::cout << "\n--- Queue series (waiting vehicles per sample) ---\n";
            std::cout << "step\tbaseline\tcontrolled\n";
            const size_t n = std::min(baseline.samples.size(),
                                      controlledR.samples.size());
            for (size_t i = 0; i < n; ++i) {
                std::cout << baseline.samples[i].step << '\t'
                          << baseline.samples[i].waitingTotal << '\t'
                          << controlledR.samples[i].waitingTotal << '\n';
            }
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
