#include "support/lane_snapshot.h"


#include <algorithm>
#include <iterator>
#include <set>
#include <sstream>

namespace cityflow_test {

LaneSnapshot captureLaneSnapshot(CityFlow::Engine& engine) {
    return {
        engine.getLaneVehicles(),
        engine.getLaneWaitingVehicleCount(),
        engine.getVehicleDistance(),
        engine.getVehicleSpeed(),
    };
}

std::string intersectionIdFromLane(const std::string& laneId) {
    auto pos = laneId.rfind('_');
    return (pos == std::string::npos) ? laneId : laneId.substr(0, pos);
}

std::vector<std::string> sortedLaneIntersectionIds(
    const std::map<std::string, std::vector<std::string>>& laneVehicles) {
    std::set<std::string> ids;
    for (const auto& [lane, _] : laneVehicles) {
        ids.insert(intersectionIdFromLane(lane));
    }
    return {ids.begin(), ids.end()};
}

std::string describeIdSetDiff(
    const std::vector<std::string>& before,
    const std::vector<std::string>& after,
    const std::string& label) {
    std::vector<std::string> missing, extra;
    std::set_difference(before.begin(), before.end(),
                        after.begin(), after.end(),
                        std::back_inserter(missing));
    std::set_difference(after.begin(), after.end(),
                        before.begin(), before.end(),
                        std::back_inserter(extra));
    if (missing.empty() && extra.empty()) {
        return "";
    }
    std::ostringstream os;
    os << "  " << label << " ID set mismatch:";
    if (!missing.empty()) {
        os << "\n    missing from after (" << missing.size() << "): [";
        for (const auto& id : missing) {
            os << id << " ";
        }
        os << "]";
    }
    if (!extra.empty()) {
        os << "\n    extra in after (" << extra.size() << "): [";
        for (const auto& id : extra) {
            os << id << " ";
        }
        os << "]";
    }
    return os.str();
}

std::string describeLaneDiff(
    const std::map<std::string, std::vector<std::string>>& before,
    const std::map<std::string, std::vector<std::string>>& after) {
    std::ostringstream os;
    for (const auto& [lane, vBefore] : before) {
        auto it = after.find(lane);
        if (it == after.end()) {
            os << "  lane '" << lane << "' missing after reset\n";
            continue;
        }
        if (it->second != vBefore) {
            os << "  lane '" << lane << "' queue differs:\n";
            os << "    before: [";
            for (const auto& v : vBefore) {
                os << v << " ";
            }
            os << "]\n";
            os << "    after : [";
            for (const auto& v : it->second) {
                os << v << " ";
            }
            os << "]\n";
        }
    }
    for (const auto& [lane, _] : after) {
        if (before.find(lane) == before.end()) {
            os << "  lane '" << lane << "' extra after reset\n";
        }
    }
    return os.str();
}

std::string describePhaseDiff(
    const std::map<std::string, std::string>& before,
    const std::map<std::string, std::string>& after) {
    std::ostringstream os;
    auto allIds = sortedKeys(before);
    for (const auto& id : sortedKeys(after)) {
        allIds.push_back(id);
    }
    std::sort(allIds.begin(), allIds.end());
    allIds.erase(std::unique(allIds.begin(), allIds.end()), allIds.end());

    for (const auto& id : allIds) {
        auto itB = before.find(id);
        auto itA = after.find(id);
        if (itB == before.end()) {
            os << "  intersection '" << id
               << "': extra after reset (was absent)\n";
        } else if (itA == after.end()) {
            os << "  intersection '" << id
               << "': missing after reset (was '" << itB->second << "')\n";
        } else if (itB->second != itA->second) {
            os << "  intersection '" << id << "': before='" << itB->second
               << "' after='" << itA->second << "'\n";
        }
    }
    return os.str();
}

size_t countPhaseChanges(const PhaseTrajectory& phases) {
    size_t n = 0;
    for (size_t i = 1; i < phases.size(); i++) {
        for (const auto& [id, phase] : phases[i]) {
            auto prev = phases[i - 1].find(id);
            if (prev != phases[i - 1].end() && prev->second != phase) {
                n++;
            }
        }
    }
    return n;
}

}  // namespace cityflow_test



