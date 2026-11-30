#pragma once

#include <map>
#include <string>
#include <vector>

#include "engine/engine.h"

namespace cityflow_test {

struct LaneSnapshot {
    std::map<std::string, std::vector<std::string>> laneVehicles;
    std::map<std::string, int>                      laneWaiting;
    std::map<std::string, double>                   vehicleDistance;
    std::map<std::string, double>                   vehicleSpeed;
};

LaneSnapshot captureLaneSnapshot(CityFlow::Engine& engine);

std::string intersectionIdFromLane(const std::string& laneId);

template <typename Map>
std::vector<std::string> sortedKeys(const Map& m) {
    std::vector<std::string> ids;
    ids.reserve(m.size());
    for (const auto& [id, _] : m) {
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<std::string> sortedLaneIntersectionIds(
    const std::map<std::string, std::vector<std::string>>& laneVehicles);

std::string describeIdSetDiff(
    const std::vector<std::string>& before,
    const std::vector<std::string>& after,
    const std::string& label);

std::string describeLaneDiff(
    const std::map<std::string, std::vector<std::string>>& before,
    const std::map<std::string, std::vector<std::string>>& after);

template <typename T>
std::string describeScalarDiff(
    const std::map<std::string, T>& before,
    const std::map<std::string, T>& after) {
    std::ostringstream os;
    for (const auto& [k, vBefore] : before) {
        auto it = after.find(k);
        if (it == after.end()) {
            os << "  key '" << k << "' missing after reset\n";
            continue;
        }
        if (it->second != vBefore) {
            os << "  key '" << k << "': before=" << vBefore
               << " after=" << it->second << "\n";
        }
    }
    return os.str();
}

std::string describePhaseDiff(
    const std::map<std::string, std::string>& before,
    const std::map<std::string, std::string>& after);

using PhaseSnapshotMap = std::map<std::string, std::string>;
using PhaseTrajectory  = std::vector<PhaseSnapshotMap>;

size_t countPhaseChanges(const PhaseTrajectory& phases);

}  // namespace cityflow_test
