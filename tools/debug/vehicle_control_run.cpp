// vehicle_control_run.cpp - per-vehicle manipulation scenario.
//
// Exercises the parts of the Engine API that simple_run/complex_run don't touch:
//   - getVehicles() to enumerate the running fleet and pick a target
//   - getVehicleInfo(id) / getLeader(id) to inspect one vehicle
//   - setVehicleSpeed(id, speed) to override a vehicle's speed each step
//   - setRoute(id, anchors) to reroute a vehicle through new anchor roads
//   - getVehicleSpeed / getVehicleDistance to sample the target's trajectory
//
// Flow: warm up the network so vehicles exist, pick a target, snapshot its
// info/leader, optionally reroute it, clamp its speed for --hold steps while
// recording its trajectory, then release the override and observe recovery for
// --after steps. The trajectory table makes the speed clamp and recovery
// directly visible.

#include "engine/engine.h"
#include "utility/optionparser.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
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

// One trajectory row for the target vehicle. Recorded every step during the
// hold and after phases so the speed clamp and recovery are visible.
struct TrajRow {
    size_t step;
    double simTime;
    double speed;
    double distance;
    bool   present;  // false once the target leaves the network
};

}  // namespace

int main(int argc, char const* argv[]) {
    optionparser::OptionParser parser(
        "CityFlow per-vehicle control scenario - speed clamp + reroute");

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

    parser.add_option("--warmup", "-w")
            .help("steps to run before picking a target vehicle")
            .default_value(200)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--hold", "-h")
            .help("steps to hold the speed override on the target")
            .default_value(100)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--after", "-a")
            .help("steps to observe after releasing the override")
            .default_value(100)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--speed", "-s")
            .help("speed (m/s) to clamp the target to during --hold")
            .default_value(0)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--vehicle", "-i")
            .help("target vehicle id; if unset, the first running vehicle is used")
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--route", "-p")
            .help("comma-separated anchor road ids to reroute the target through "
                  "(optional; if unset the route is left unchanged)")
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.eat_arguments(argc, argv);

    const std::string configFile = parser.get_value<std::string>("configFile");
    const bool hasVehicle = parser.get_value("vehicle");
    const bool hasRoute   = parser.get_value("route");
    const std::string targetId =
        hasVehicle ? parser.get_value<std::string>("vehicle") : std::string();
    const std::vector<std::string> anchors =
        hasRoute ? splitCsv(parser.get_value<std::string>("route"))
                 : std::vector<std::string>();

    const int threadNum = parser.get_value<int>("threadNum");
    const int seed      = parser.get_value<int>("seed");
    const int warmupRaw = parser.get_value<int>("warmup");
    const int holdRaw   = parser.get_value<int>("hold");
    const int afterRaw  = parser.get_value<int>("after");
    const double clampSpeed = parser.get_value<double>("speed");
    if (threadNum < 1) {
        std::cerr << "error: --threadNum must be >= 1, got " << threadNum
                  << std::endl;
        return 2;
    }
    if (warmupRaw < 0 || holdRaw < 0 || afterRaw < 0) {
        std::cerr << "error: --warmup/--hold/--after must be non-negative."
                  << std::endl;
        return 2;
    }
    if (clampSpeed < 0) {
        std::cerr << "error: --speed must be non-negative, got " << clampSpeed
                  << std::endl;
        return 2;
    }
    if (hasRoute && anchors.empty()) {
        std::cerr << "error: --route must list at least one anchor road id."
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

    const size_t warmup = static_cast<size_t>(warmupRaw);
    const size_t hold   = static_cast<size_t>(holdRaw);
    const size_t after  = static_cast<size_t>(afterRaw);

    try {
        Engine engine(configPath, threadNum);
        engine.setRandomSeed(seed);

        // ----- Warm-up: let traffic materialize so there's a target to grab.
        for (size_t step = 0; step < warmup; ++step) {
            engine.nextStep();
        }

        // ----- Pick the target vehicle.
        std::string target;
        if (hasVehicle) {
            target = targetId;
        } else {
            const auto vehicles = engine.getVehicles(false);
            if (vehicles.empty()) {
                std::cerr << "error: no running vehicles after " << warmup
                          << " warm-up steps; increase --warmup." << std::endl;
                return 4;
            }
            target = vehicles.front();
        }

        std::cout << "=== Vehicle Control Scenario ===\n";
        std::cout << "Config:        " << configPath << '\n';
        std::cout << "Threads:       " << threadNum << '\n';
        std::cout << "Seed:          " << seed << '\n';
        std::cout << "Warm-up:       " << warmup << " steps\n";
        std::cout << "Hold:          " << hold << " steps @ " << clampSpeed
                  << " m/s\n";
        std::cout << "After:         " << after << " steps\n";
        std::cout << "Target:        " << target << '\n';

        // ----- Inspect the target before intervention.
        // getVehicleInfo returns whatever fields the engine tracks (speed,
        // distance, lane, route progress, ...). getLeader returns the immediate
        // leader's id, or "" if the target is at the head of its lane.
        const auto infoPre = engine.getVehicleInfo(target);
        std::cout << "\n--- Pre-intervention info ---\n";
        for (const auto& kv : infoPre) {
            std::cout << "  " << kv.first << ": " << kv.second << '\n';
        }
        try {
            const std::string leader = engine.getLeader(target);
            std::cout << "  leader: " << (leader.empty() ? "<none>" : leader)
                      << '\n';
        } catch (const std::exception& e) {
            std::cout << "  leader: <unavailable: " << e.what() << ">\n";
        }

        // ----- Optional reroute.
        // setRoute re-plans the vehicle's path through the given anchor roads.
        // It returns false if the anchors are not valid road ids or the vehicle
        // can't be rerouted (e.g. already past the anchor); we report but don't
        // abort, since the speed-clamp phase is still meaningful on its own.
        if (hasRoute) {
            std::cout << "\n--- Rerouting ---\n";
            std::cout << "  anchors:";
            for (const auto& a : anchors) std::cout << " " << a;
            std::cout << '\n';
            const bool ok = engine.setRoute(target, anchors);
            std::cout << "  setRoute: " << (ok ? "ok" : "failed") << '\n';
        }

        // ----- Hold phase: clamp the target's speed every step.
        // setVehicleSpeed is a per-step override - the engine's car-following
        // model would otherwise immediately accelerate back to free-flow speed,
        // so we re-assert the clamp before each nextStep to keep it pinned.
        std::vector<TrajRow> traj;
        traj.reserve(hold + after);

        auto record = [&](size_t step) {
            const auto speeds    = engine.getVehicleSpeed();
            const auto distances = engine.getVehicleDistance();
            const auto sit = speeds.find(target);
            const auto dit = distances.find(target);
            const bool present = (sit != speeds.end());
            traj.push_back(TrajRow{
                step,
                engine.getCurrentTime(),
                present ? sit->second : 0.0,
                present ? dit->second : 0.0,
                present
            });
        };

        for (size_t step = 0; step < hold; ++step) {
            // Only clamp while the target is still in the network; once it
            // leaves, setVehicleSpeed would throw, so we stop overriding.
            const auto speeds = engine.getVehicleSpeed();
            if (speeds.find(target) != speeds.end()) {
                engine.setVehicleSpeed(target, clampSpeed);
            }
            engine.nextStep();
            record(step);
        }

        // ----- After phase: release the override and watch the target recover.
        for (size_t step = 0; step < after; ++step) {
            engine.nextStep();
            record(hold + step);
        }

        // ----- Trajectory dump.
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\n--- Target trajectory (step / time / speed / distance / present) ---\n";
        for (const auto& r : traj) {
            std::cout << r.step << '\t' << r.simTime << '\t' << r.speed << '\t'
                      << r.distance << '\t' << (r.present ? "yes" : "no") << '\n';
        }

        // ----- Post-intervention info, if the target is still around.
        const auto speeds = engine.getVehicleSpeed();
        if (speeds.find(target) != speeds.end()) {
            const auto infoPost = engine.getVehicleInfo(target);
            std::cout << "\n--- Post-intervention info ---\n";
            for (const auto& kv : infoPost) {
                std::cout << "  " << kv.first << ": " << kv.second << '\n';
            }
        } else {
            std::cout << "\nTarget left the network during the run.\n";
        }

        std::cout << "\nFinal vehicles: " << engine.getVehicleCount()
                  << "  avg travel: " << engine.getAverageTravelTime() << "s\n";

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    } catch (...) {
        std::cerr << "error: unknown exception during scenario." << std::endl;
        return 3;
    }

    return 0;
}
