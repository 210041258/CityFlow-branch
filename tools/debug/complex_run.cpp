#include "engine/engine.h"
#include "utility/optionparser.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace CityFlow;

namespace {


std::string getEnv(const char* name) {
    if (const char* val = std::getenv(name)) {
        return std::string(val);
    }
    return std::string();
}


std::string joinPath(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    if (dir.back() == '/' || dir.back() == '\\') return dir + file;
    return dir + '/' + file;
}


template <typename V>
V sumValues(const std::map<std::string, V>& m) {
    V s = V{};
    for (const auto& kv : m) s += kv.second;
    return s;
}

struct AggStats {
    double mn, mx, mean;
    size_t n;
};
AggStats aggregate(const std::map<std::string, double>& m) {
    if (m.empty()) return {0.0, 0.0, 0.0, 0};
    double mn = std::numeric_limits<double>::max();
    double mx = std::numeric_limits<double>::lowest();
    double sum = 0.0;
    for (const auto& kv : m) {
        mn = std::min(mn, kv.second);
        mx = std::max(mx, kv.second);
        sum += kv.second;
    }
    return {mn, mx, sum / static_cast<double>(m.size()), m.size()};
}

}  // namespace

int main(int argc, char const* argv[]) {
    optionparser::OptionParser parser(
        "CityFlow complex runner - full telemetry, replay, and fleet stats");

    parser.add_option("--configFile", "-c")
            .help("config file (relative to $DATADIR)")
            .mode(optionparser::StorageMode::STORE_VALUE)
            .required(true);

    parser.add_option("--totalStep", "-s")
            .help("simulation steps")
            .default_value(1000)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--threadNum", "-t")
            .help("number of worker threads (>= 1)")
            .default_value(1)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--seed", "-r")
            .help("deterministic random seed")
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--replayFile", "-f")
            .help("enable replay logging to this file (relative to $DATADIR)")
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--sampleInterval", "-i")
            .help("sample telemetry every N steps (0 = off)")
            .default_value(0)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--verbose", "-v")
            .help("per-step log: step / vehicles / sim time")
            .mode(optionparser::StorageMode::STORE_TRUE);

    parser.add_option("--progress", "-p")
            .help("progress line every N steps")
            .default_value(0)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.eat_arguments(argc, argv);

    const std::string configFile = parser.get_value<std::string>("configFile");
    const bool verbose   = parser.get_value("verbose");
    const bool hasSeed   = parser.get_value("seed");
    const bool hasReplay = parser.get_value("replayFile");

    // optionparser parses everything via std::stoi and hands back a signed int.
    // Validate before widening to size_t: a negative --totalStep would otherwise
    // become ~1.8e19 and the loop would run until int overflow (UB).
    const int totalStepRaw = parser.get_value<int>("totalStep");
    const int threadNum    = parser.get_value<int>("threadNum");
    const int sampleIntRaw = parser.get_value<int>("sampleInterval");
    const int progressRaw  = parser.get_value<int>("progress");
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
    if (sampleIntRaw < 0) {
        std::cerr << "error: --sampleInterval must be non-negative, got "
                  << sampleIntRaw << std::endl;
        return 2;
    }
    if (progressRaw < 0) {
        std::cerr << "error: --progress must be non-negative, got "
                  << progressRaw << std::endl;
        return 2;
    }
    const size_t totalStep      = static_cast<size_t>(totalStepRaw);
    const size_t sampleInterval = static_cast<size_t>(sampleIntRaw);
    const size_t progressEvery  = static_cast<size_t>(progressRaw);

    const std::string dataDir = getEnv("DATADIR");
    if (dataDir.empty()) {
        std::cerr << "error: environment variable DATADIR is not set; cannot "
                     "locate config file '" << configFile << "'." << std::endl;
        return 2;
    }
    const std::string configPath = joinPath(dataDir, configFile);

    // Decouple C++ streams from C stdio for faster verbose/progress output.
    // Safe here: optionparser has finished all of its printf/cerr work.
    std::ios::sync_with_stdio(false);

    // One telemetry row per sample. Recorded only when --sampleInterval > 0.
    struct Sample {
        size_t step;
        double simTime;          // engine.getCurrentTime()
        size_t vehicleCount;     // engine.getVehicleCount()
        int    laneVehicleTotal; // sum of engine.getLaneVehicleCount()
        int    laneWaitingTotal; // sum of engine.getLaneWaitingVehicleCount()
        double avgTravelTime;    // engine.getAverageTravelTime()
    };
    std::vector<Sample> samples;
    if (sampleInterval > 0) {
        samples.reserve(totalStep / sampleInterval + 1);
    }

    try {
        // Engine owns a std::mutex and a std::vector<std::thread>, so it is
        // neither default-constructible nor movable; construct it in place.
        Engine engine(configPath, threadNum);

        if (hasSeed) {
            engine.setRandomSeed(parser.get_value<int>("seed"));
        }

        if (hasReplay) {
            const std::string replayPath =
                joinPath(dataDir, parser.get_value<std::string>("replayFile"));
            engine.setReplayLogFile(replayPath);
            engine.setSaveReplay(true);
        }

        // Static config read once, reported in the summary.
        const double interval  = engine.getInterval();   // sim seconds / step
        const bool   laneChange = engine.hasLaneChange();

        const auto tStart = std::chrono::steady_clock::now();
        for (size_t step = 0; step < totalStep; ++step) {
            if (verbose) {
                std::cout << "step " << step
                          << "  vehicles " << engine.getVehicleCount()
                          << "  time " << engine.getCurrentTime() << '\n';
            } else if (progressEvery > 0 && step % progressEvery == 0) {
                std::cout << "step " << step << '/' << totalStep
                          << "  vehicles=" << engine.getVehicleCount() << '\n';
            }

            engine.nextStep();

            if (sampleInterval > 0 && step % sampleInterval == 0) {
                const auto lvc  = engine.getLaneVehicleCount();
                const auto lwvc = engine.getLaneWaitingVehicleCount();
                samples.push_back(Sample{
                    step,
                    engine.getCurrentTime(),
                    engine.getVehicleCount(),
                    sumValues<int>(lvc),
                    sumValues<int>(lwvc),
                    engine.getAverageTravelTime()
                });
            }
        }
        const auto tEnd = std::chrono::steady_clock::now();
        const double wallSec =
            std::chrono::duration<double>(tEnd - tStart).count();

        // ----- Final summary ------------------------------------------------
        // More comprehensive than simple_run's two-line "Total Step / Time":
        // throughput, realtime ratio, average travel time, lane-level totals,
        // and aggregate speed/distance statistics over the running fleet.
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "=== Simulation Summary ===\n";
        std::cout << "Config:        " << configPath << '\n';
        std::cout << "Steps:         " << totalStep << '\n';
        std::cout << "Threads:       " << threadNum << '\n';
        std::cout << "Lane change:   " << (laneChange ? "on" : "off") << '\n';
        std::cout << "Step interval: " << interval << "s (sim)\n";
        std::cout << "Sim time:      " << engine.getCurrentTime() << "s\n";
        std::cout << "Wall time:     " << wallSec << "s\n";
        if (wallSec > 0.0) {
            std::cout << "Throughput:    " << (totalStep / wallSec)
                      << " steps/s\n";
            const double simTime = engine.getCurrentTime();
            if (simTime > 0.0) {
                std::cout << "Realtime ratio:" << (simTime / wallSec) << "x\n";
            }
        }
        std::cout << "Avg travel:    " << engine.getAverageTravelTime() << "s\n";
        std::cout << "Final vehicles:" << engine.getVehicleCount() << '\n';

        const auto lvc  = engine.getLaneVehicleCount();
        const auto lwvc = engine.getLaneWaitingVehicleCount();
        std::cout << "Lanes:         " << lvc.size() << " lanes, "
                  << sumValues<int>(lvc) << " vehicles on-lane\n";
        std::cout << "Waiting:       " << sumValues<int>(lwvc)
                  << " vehicles waiting\n";

        // Aggregate fleet speed/distance stats.
        const auto speeds    = engine.getVehicleSpeed();
        const auto distances = engine.getVehicleDistance();
        if (!speeds.empty()) {
            const AggStats a = aggregate(speeds);
            std::cout << "Speed:         n=" << a.n
                      << "  min=" << a.mn
                      << "  max=" << a.mx
                      << "  mean=" << a.mean << '\n';
        }
        if (!distances.empty()) {
            const AggStats a = aggregate(distances);
            std::cout << "Distance:      n=" << a.n
                      << "  min=" << a.mn
                      << "  max=" << a.mx
                      << "  mean=" << a.mean << '\n';
        }

        // Per-vehicle peek: dump the full info map + leader for the first
        // running vehicle. getVehicleInfo returns whatever fields the engine
        // tracks (id, speed, distance, lane, route progress, ...).
        const auto vehicles = engine.getVehicles(false);
        if (!vehicles.empty()) {
            const std::string& vid = vehicles.front();
            const auto info = engine.getVehicleInfo(vid);
            std::cout << "--- Sample vehicle ---\n";
            std::cout << "id: " << vid << '\n';
            for (const auto& kv : info) {
                std::cout << "  " << kv.first << ": " << kv.second << '\n';
            }
            try {
                const std::string leader = engine.getLeader(vid);
                std::cout << "  leader: "
                          << (leader.empty() ? "<none>" : leader) << '\n';
            } catch (const std::exception&) {
                std::cout << "  leader: <unavailable>\n";
            }
        }

        if (!samples.empty()) {
            std::cout << "--- Telemetry (" << samples.size()
                      << " samples) ---\n";
            std::cout << "step\ttime\tvehicles\tlaneTotal\twaiting\tavgTravel\n";
            for (const auto& s : samples) {
                std::cout << s.step << '\t' << s.simTime << '\t'
                          << s.vehicleCount << '\t' << s.laneVehicleTotal
                          << '\t' << s.laneWaitingTotal << '\t'
                          << s.avgTravelTime << '\n';
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    } catch (...) {
        std::cerr << "error: unknown exception during simulation." << std::endl;
        return 3;
    }

    return 0;
}
