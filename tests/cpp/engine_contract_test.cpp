#include <algorithm>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engine/engine.h"

using namespace CityFlow;

namespace {

const size_t      g_workerThreads =
    std::min(std::thread::hardware_concurrency(), 4u);
const std::string g_configPath = "examples/config.json";


constexpr size_t kMaxIntersectionsForFullRun = 20;
constexpr size_t kMaxIntersectionsForSampling = 200;

constexpr size_t kDefaultResetSteps   = 200;
constexpr size_t kDefaultDifferential = 500;
constexpr size_t kDefaultPerturbation = 400;
constexpr size_t kMaxDiffLinesPerCategory = 10;

constexpr size_t kMaxLanesForStructural = 5000;

}  

namespace cityflow_test {

class StepMeter {
  public:
    StepMeter(std::string phaseName, size_t budget)
        : phaseName_(std::move(phaseName)), budget_(budget) {}

    void tick()           { ++used_; }
    void tick_n(size_t n) { used_ += n; }

    size_t used()   const { return used_; }
    size_t budget() const { return budget_; }

    std::string recap() const {
        std::ostringstream os;
        os << "[" << phaseName_ << "] "
           << used_ << "/" << budget_ << " steps consumed (" << percent()
           << "% of budget)";
        return os.str();
    }

    size_t unreached(size_t stepIndex) const {
        return (stepIndex < budget_) ? (budget_ - stepIndex) : 0;
    }

  private:
    double percent() const {
        if (budget_ == 0) return 0.0;
        return 100.0 * static_cast<double>(used_) /
                       static_cast<double>(budget_);
    }
    std::string phaseName_;
    size_t budget_;
    size_t used_ = 0;
};

class CostLedger {
  public:
    void record(const StepMeter& meter) {
        std::ostringstream os;
        os << "  " << meter.recap() << "\n";
        lines_ += os.str();
    }
    void recordOnce(const std::string& key, const StepMeter& meter) {
        if (recorded_.count(key)) return;
        recorded_.insert(key);
        record(meter);
    }
    const std::string& lines() const { return lines_; }
  private:
    std::string lines_;
    std::set<std::string> recorded_;
};

CostLedger g_ledger;

std::string configTypo(
    const StepMeter& meter,
    const std::string& fieldPath,
    const std::string& expected,
    const std::string& actual) {
    std::ostringstream os;
    os << "CONFIG TYPO at field '" << fieldPath << "'\n"
       << "  expected: " << expected << "\n"
       << "  actual  : " << actual   << "\n"
       << "  " << meter.recap() << "\n"
       << "  fix: edit " << fieldPath << " in the config file. No engine "
          "state was consumed before this failure.";
    return os.str();
}

std::string invariantViolation(
    const StepMeter& meter,
    const std::string& subjectNoun,
    const std::string& subjectId,
    const std::string& invariant,
    size_t stepIndex,
    const std::string& observed) {
    const size_t unreached = meter.unreached(stepIndex);
    std::ostringstream os;
    os << "INVARIANT VIOLATION: " << subjectNoun;
    if (!subjectId.empty()) os << " '" << subjectId << "'";
    os << "\n"
       << "  invariant: " << invariant << "\n"
       << "  observed : " << observed << " at step " << stepIndex << "\n"
       << "  " << meter.recap() << "\n"
       << "  failure fired at step " << stepIndex
       << " — " << unreached
       << " step(s) of the phase budget were never checked";
    return os.str();
}

std::string configNoOp(
    const StepMeter& meter,
    const std::string& axisName,
    const std::string& axisChange,
    const std::string& observed,
    const std::string& fixHint) {
    std::ostringstream os;
    os << "CONFIG AXIS IS A NO-OP: '" << axisName << "'\n"
       << "  change   : " << axisChange << "\n"
       << "  observed : " << observed << "\n"
       << "  " << meter.recap() << "\n"
       << "  fix: " << fixHint;
    return os.str();
}



struct LaneSnapshot {
    std::map<std::string, std::vector<std::string>> laneVehicles;
    std::map<std::string, int>                      laneWaiting;
    std::map<std::string, double>                   vehicleDistance;
    std::map<std::string, double>                   vehicleSpeed;
};

LaneSnapshot captureLaneSnapshot(Engine& engine) {
    return {
        engine.getLaneVehicles(),
        engine.getLaneWaitingVehicleCount(),
        engine.getVehicleDistance(),
        engine.getVehicleSpeed(),
    };
}

std::unordered_map<std::string, std::string>& laneIdCache() {
    static std::unordered_map<std::string, std::string> cache;
    return cache;
}

std::string intersectionIdFromLane(const std::string& laneId) {
    auto& cache = laneIdCache();
    auto it = cache.find(laneId);
    if (it != cache.end()) return it->second;

    auto pos = laneId.rfind('_');
    std::string id = (pos == std::string::npos) ? laneId : laneId.substr(0, pos);
    cache.emplace(laneId, id);
    return id;
}

template <typename Map>
std::vector<std::string> sortedKeys(const Map& m) {
    std::vector<std::string> ids;
    ids.reserve(m.size());
    for (const auto& entry : m) {
        ids.push_back(entry.first);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<std::string> sortedLaneIntersectionIds(
    const std::map<std::string, std::vector<std::string>>& laneVehicles) {
    std::set<std::string> ids;
    for (const auto& entry : laneVehicles) {
        ids.insert(intersectionIdFromLane(entry.first));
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
        os << "\n    missing from after (" << missing.size() << "): ";
        for (size_t i = 0; i < missing.size() && i < kMaxDiffLinesPerCategory; i++) {
            os << "[" << missing[i] << "] ";
        }
        if (missing.size() > kMaxDiffLinesPerCategory) {
            os << "... (+" << (missing.size() - kMaxDiffLinesPerCategory) << " more)";
        }
    }
    if (!extra.empty()) {
        os << "\n    extra in after (" << extra.size() << "): ";
        for (size_t i = 0; i < extra.size() && i < kMaxDiffLinesPerCategory; i++) {
            os << "[" << extra[i] << "] ";
        }
        if (extra.size() > kMaxDiffLinesPerCategory) {
            os << "... (+" << (extra.size() - kMaxDiffLinesPerCategory) << " more)";
        }
    }
    return os.str();
}

std::string describeLaneDiff(
    const std::map<std::string, std::vector<std::string>>& before,
    const std::map<std::string, std::vector<std::string>>& after) {
    std::ostringstream os;
    size_t printed = 0, total = 0;
    for (const auto& entry : before) {
        const std::string& lane    = entry.first;
        const auto&        vBefore = entry.second;
        auto it = after.find(lane);
        if (it == after.end()) {
            if (printed < kMaxDiffLinesPerCategory) {
                os << "  lane '" << lane << "' missing after reset\n";
            }
            ++printed; ++total;
            continue;
        }
        if (it->second != vBefore) {
            if (printed < kMaxDiffLinesPerCategory) {
                os << "  lane '" << lane << "' queue differs:\n";
                os << "    before: [";
                for (size_t i = 0; i < vBefore.size() && i < 10; i++) {
                    os << vBefore[i] << " ";
                }
                if (vBefore.size() > 10) {
                    os << "... (+" << (vBefore.size() - 10) << ")";
                }
                os << "]\n";
                os << "    after : [";
                for (size_t i = 0; i < it->second.size() && i < 10; i++) {
                    os << it->second[i] << " ";
                }
                if (it->second.size() > 10) {
                    os << "... (+" << (it->second.size() - 10) << ")";
                }
                os << "]\n";
            }
            ++printed; ++total;
        }
    }
    for (const auto& entry : after) {
        if (before.find(entry.first) == before.end()) {
            if (printed < kMaxDiffLinesPerCategory) {
                os << "  lane '" << entry.first << "' extra after reset\n";
            }
            ++printed; ++total;
        }
    }
    if (total > kMaxDiffLinesPerCategory) {
        os << "  ... (" << (total - kMaxDiffLinesPerCategory)
           << " more lane difference(s) suppressed)\n";
    }
    return os.str();
}

template <typename T>
std::string describeScalarDiff(
    const std::map<std::string, T>& before,
    const std::map<std::string, T>& after) {
    std::ostringstream os;
    size_t printed = 0, total = 0;
    for (const auto& entry : before) {
        const std::string& key     = entry.first;
        const T&           vBefore = entry.second;
        auto it = after.find(key);
        if (it == after.end()) {
            if (printed < kMaxDiffLinesPerCategory) {
                os << "  key '" << key << "' missing after reset\n";
            }
            ++printed; ++total;
            continue;
        }
        if (it->second != vBefore) {
            if (printed < kMaxDiffLinesPerCategory) {
                os << "  key '" << key << "': before=" << vBefore
                   << " after=" << it->second << "\n";
            }
            ++printed; ++total;
        }
    }
    if (total > kMaxDiffLinesPerCategory) {
        os << "  ... (" << (total - kMaxDiffLinesPerCategory)
           << " more value difference(s) suppressed)\n";
    }
    return os.str();
}

std::string describePhaseDiff(
    const std::map<std::string, std::string>& before,
    const std::map<std::string, std::string>& after) {
    std::ostringstream os;
    auto allIds = sortedKeys(before);
    for (const auto& id : sortedKeys(after)) allIds.push_back(id);
    std::sort(allIds.begin(), allIds.end());
    allIds.erase(std::unique(allIds.begin(), allIds.end()), allIds.end());

    size_t printed = 0, total = 0;
    for (const auto& id : allIds) {
        auto itB = before.find(id);
        auto itA = after.find(id);
        std::string line;
        if (itB == before.end()) {
            line = "  intersection '" + id + "': extra after reset\n";
        } else if (itA == after.end()) {
            line = "  intersection '" + id + "': missing after reset\n";
        } else if (itB->second != itA->second) {
            line = "  intersection '" + id + "': before='" + itB->second +
                   "' after='" + itA->second + "'\n";
        } else {
            continue;
        }
        if (printed < kMaxDiffLinesPerCategory) {
            os << line;
        }
        ++printed; ++total;
    }
    if (total > kMaxDiffLinesPerCategory) {
        os << "  ... (" << (total - kMaxDiffLinesPerCategory)
           << " more phase difference(s) suppressed)\n";
    }
    return os.str();
}

using PhaseSnapshotMap = std::map<std::string, std::string>;
using PhaseTrajectory  = std::vector<PhaseSnapshotMap>;

size_t countPhaseChanges(const PhaseTrajectory& phases) {
    size_t n = 0;
    for (size_t i = 1; i < phases.size(); i++) {
        for (const auto& entry : phases[i]) {
            const std::string& id    = entry.first;
            const std::string& phase = entry.second;
            auto prev = phases[i - 1].find(id);
            if (prev != phases[i - 1].end() && prev->second != phase) {
                n++;
            }
        }
    }
    return n;
}

size_t g_intersectionCount = 0;

size_t scaledResetSteps() {
    if (g_intersectionCount <= kMaxIntersectionsForFullRun) {
        return kDefaultResetSteps;
    }
    return std::max<size_t>(
        20,
        kDefaultResetSteps * kMaxIntersectionsForFullRun / g_intersectionCount);
}

size_t scaledDifferentialSteps() {
    if (g_intersectionCount <= kMaxIntersectionsForFullRun) {
        return kDefaultDifferential;
    }
    return std::max<size_t>(
        50,
        kDefaultDifferential * kMaxIntersectionsForFullRun / g_intersectionCount);
}

size_t scaledPerturbationSteps() {
    if (g_intersectionCount <= kMaxIntersectionsForFullRun) {
        return kDefaultPerturbation;
    }
    return std::max<size_t>(
        50,
        kDefaultPerturbation * kMaxIntersectionsForFullRun / g_intersectionCount);
}

}

using namespace cityflow_test;



namespace {

class Structural : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        Engine engine(g_configPath, g_workerThreads);
        s_phases    = engine.getTrafficLightPhase();
        s_lanes     = engine.getLaneVehicles();
        s_distances = engine.getVehicleDistance();
        s_phaseIds  = sortedKeys(s_phases);
        s_laneIds   = sortedLaneIntersectionIds(s_lanes);
        g_intersectionCount = s_phaseIds.size();
    }

    void TearDown() override {
        if (meter_) g_ledger.recordOnce(meter_->recap(), *meter_);
    }

    std::unique_ptr<StepMeter> meter_;

    static std::map<std::string, std::string>              s_phases;
    static std::map<std::string, std::vector<std::string>> s_lanes;
    static std::map<std::string, double>                   s_distances;
    static std::vector<std::string>                        s_phaseIds;
    static std::vector<std::string>                        s_laneIds;
};

std::map<std::string, std::string>              Structural::s_phases;
std::map<std::string, std::vector<std::string>> Structural::s_lanes;
std::map<std::string, double>                   Structural::s_distances;
std::vector<std::string>                        Structural::s_phaseIds;
std::vector<std::string>                        Structural::s_laneIds;

} 

TEST_F(Structural, EveryIntersectionHasAPhase) {
    meter_ = std::make_unique<StepMeter>("phase0.structure", 0);
    for (const auto& id : s_laneIds) {
        if (!std::binary_search(s_phaseIds.begin(), s_phaseIds.end(), id)) {
            FAIL() << configTypo(
                *meter_,
                "intersections['" + id + "'].phases",
                "at least one phase entry",
                "absent");
        }
    }
}

TEST_F(Structural, PhaseNamesAreFromTheKnownSet) {
    meter_ = std::make_unique<StepMeter>("phase0.phase-names", 0);
    static const std::set<std::string> kKnown = {
        "NS_GREEN", "NS_YELLOW", "EW_GREEN", "EW_YELLOW", "ALL_RED",
    };
    for (const auto& entry : s_phases) {
        if (!kKnown.count(entry.second)) {
            FAIL() << configTypo(
                *meter_,
                "intersections['" + entry.first + "'].phases[*].name",
                "one of {NS_GREEN, NS_YELLOW, EW_GREEN, EW_YELLOW, ALL_RED}",
                entry.second);
        }
    }
}

TEST_F(Structural, LaneIdsAreWellFormed) {
    if (s_lanes.size() > kMaxLanesForStructural) {
        GTEST_SKIP() << "config has " << s_lanes.size()
                     << " lanes, above kMaxLanesForStructural="
                     << kMaxLanesForStructural
                     << " — skipping O(L) well-formedness check";
    }
    meter_ = std::make_unique<StepMeter>("phase0.lane-ids", 0);
    for (const auto& entry : s_lanes) {
        if (entry.first.find('_') == std::string::npos) {
            FAIL() << configTypo(
                *meter_,
                "roads[*].lanes[*].id",
                "contains '_' so intersection prefix is extractable",
                entry.first);
        }
    }
}

TEST_F(Structural, AllLanesEmptyAtStepZero) {
    meter_ = std::make_unique<StepMeter>("phase1.step-zero-lanes", 0);
    for (const auto& entry : s_lanes) {
        if (!entry.second.empty()) {
            FAIL() << invariantViolation(
                *meter_, "lane", entry.first,
                "lane must be empty at step 0", 0,
                std::to_string(entry.second.size()) + " vehicle(s) present");
        }
    }
}

TEST_F(Structural, AllDistancesZeroAtStepZero) {
    meter_ = std::make_unique<StepMeter>("phase1.step-zero-distances", 0);
    for (const auto& entry : s_distances) {
        if (entry.second != 0.0) {
            FAIL() << invariantViolation(
                *meter_, "vehicle", entry.first,
                "distance == 0 at step 0", 0,
                "distance=" + std::to_string(entry.second));
        }
    }
}

namespace {

class Trajectory : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        if (g_intersectionCount == 0) {
            Engine probe(g_configPath, g_workerThreads);
            g_intersectionCount = probe.getTrafficLightPhase().size();
        }
        if (g_intersectionCount > kMaxIntersectionsForSampling) {
            s_skipReason =
                "config has " + std::to_string(g_intersectionCount) +
                " intersections, above kMaxIntersectionsForSampling=" +
                std::to_string(kMaxIntersectionsForSampling) +
                " — full trajectory retention would OOM CI";
            return;
        }

        s_steps = scaledResetSteps();
        s_fixtureMeter = StepMeter("phase2.fixture", 2 * s_steps);

        Engine engine(g_configPath, g_workerThreads);
        for (size_t i = 0; i < s_steps; i++) {
            engine.nextStep();
            s_fixtureMeter.tick();
            s_trajectoryBefore.push_back(captureLaneSnapshot(engine));
            s_phasesBefore.push_back(engine.getTrafficLightPhase());
        }
        s_curTime = engine.getCurrentTime();
        s_vehCnt  = engine.getVehicleCount();
        s_phaseChangesBefore = countPhaseChanges(s_phasesBefore);
        s_phaseIds = sortedKeys(s_phasesBefore.front());

        engine.reset(true);

        for (size_t i = 0; i < s_steps; i++) {
            engine.nextStep();
            s_fixtureMeter.tick();
            s_trajectoryAfter.push_back(captureLaneSnapshot(engine));
            s_phasesAfter.push_back(engine.getTrafficLightPhase());
        }

        g_ledger.recordOnce("phase2.fixture", s_fixtureMeter);
    }

    void SetUp() override {
        if (!s_skipReason.empty()) GTEST_SKIP() << s_skipReason;
    }

    void TearDown() override {
        if (meter_) g_ledger.recordOnce(meter_->recap(), *meter_);
    }

    std::unique_ptr<StepMeter> meter_;

    static std::string                               s_skipReason;
    static size_t                                    s_steps;
    static StepMeter                                 s_fixtureMeter;
    static std::vector<LaneSnapshot>                 s_trajectoryBefore;
    static std::vector<LaneSnapshot>                 s_trajectoryAfter;
    static PhaseTrajectory                           s_phasesBefore;
    static PhaseTrajectory                           s_phasesAfter;
    static double                                    s_curTime;
    static size_t                                    s_vehCnt;
    static size_t                                    s_phaseChangesBefore;
    static std::vector<std::string>                  s_phaseIds;
};

std::string                      Trajectory::s_skipReason;
size_t                           Trajectory::s_steps = 0;
StepMeter                        Trajectory::s_fixtureMeter{"phase2.fixture", 0};
std::vector<LaneSnapshot>        Trajectory::s_trajectoryBefore;
std::vector<LaneSnapshot>        Trajectory::s_trajectoryAfter;
PhaseTrajectory                  Trajectory::s_phasesBefore;
PhaseTrajectory                  Trajectory::s_phasesAfter;
double                           Trajectory::s_curTime = 0.0;
size_t                           Trajectory::s_vehCnt = 0;
size_t                           Trajectory::s_phaseChangesBefore = 0;
std::vector<std::string>         Trajectory::s_phaseIds;

}  // namespace

TEST_F(Trajectory, TestIsNotVacuous) {
    meter_ = std::make_unique<StepMeter>("phase2.vacuity", s_steps);
    meter_->tick_n(s_steps);
    if (s_phaseChangesBefore == 0) {
        FAIL() << invariantViolation(
            *meter_, "phase trajectory", "",
            "at least one phase change across the run", s_steps,
            "0 phase changes");
    }
}

TEST_F(Trajectory, SpeedsWithinPhysicalBounds) {
    meter_ = std::make_unique<StepMeter>("phase2.speed-bounds", s_steps);
    for (size_t i = 0; i < s_trajectoryBefore.size(); i++) {
        meter_->tick();
        for (const auto& entry : s_trajectoryBefore[i].vehicleSpeed) {
            if (entry.second < 0.0 || entry.second >= 50.0) {
                FAIL() << invariantViolation(
                    *meter_, "vehicle", entry.first,
                    "0 <= speed < 50 m/s", i,
                    "speed=" + std::to_string(entry.second));
            }
        }
    }
}

TEST_F(Trajectory, TrajectorySizesMatch) {
    meter_ = std::make_unique<StepMeter>("phase2.sizes", s_steps);
    meter_->tick_n(s_steps);
    if (s_trajectoryAfter.size() != s_trajectoryBefore.size()) {
        FAIL() << invariantViolation(
            *meter_, "trajectory", "",
            "post-reset size == pre-reset size",
            s_trajectoryBefore.size(),
            "after=" + std::to_string(s_trajectoryAfter.size()));
    }
}

TEST_F(Trajectory, LaneTrajectoriesMatch) {
    meter_ = std::make_unique<StepMeter>("phase2.lanes", s_steps);
    ASSERT_EQ(s_trajectoryAfter.size(), s_trajectoryBefore.size());

    std::string failure;
    for (size_t i = 0; i < s_trajectoryBefore.size(); i++) {
        const LaneSnapshot& a = s_trajectoryBefore[i];
        const LaneSnapshot& b = s_trajectoryAfter[i];

        if (a.laneVehicles != b.laneVehicles) {
            meter_->tick();
            failure = invariantViolation(
                *meter_, "lane snapshot", "laneVehicles",
                "post-reset == pre-reset", i,
                describeLaneDiff(a.laneVehicles, b.laneVehicles));
            break;
        }
        if (a.laneWaiting != b.laneWaiting) {
            meter_->tick();
            failure = invariantViolation(
                *meter_, "lane snapshot", "laneWaiting",
                "post-reset == pre-reset", i,
                describeScalarDiff(a.laneWaiting, b.laneWaiting));
            break;
        }
        if (a.vehicleDistance != b.vehicleDistance) {
            meter_->tick();
            failure = invariantViolation(
                *meter_, "lane snapshot", "vehicleDistance",
                "post-reset == pre-reset", i,
                describeScalarDiff(a.vehicleDistance, b.vehicleDistance));
            break;
        }
        if (a.vehicleSpeed != b.vehicleSpeed) {
            meter_->tick();
            failure = invariantViolation(
                *meter_, "lane snapshot", "vehicleSpeed",
                "post-reset == pre-reset", i,
                describeScalarDiff(a.vehicleSpeed, b.vehicleSpeed));
            break;
        }
        meter_->tick();
    }
    if (!failure.empty()) FAIL() << failure;
}

TEST_F(Trajectory, PhaseTrajectoriesMatch) {
    meter_ = std::make_unique<StepMeter>("phase2.phases", s_steps);
    ASSERT_EQ(s_phasesAfter.size(), s_phasesBefore.size());

    std::string failure;
    for (size_t i = 0; i < s_phasesBefore.size(); i++) {
        meter_->tick();
        if (s_phasesBefore[i] == s_phasesAfter[i]) continue;
        failure = invariantViolation(
            *meter_, "phase trajectory", "",
            "post-reset == pre-reset", i,
            describePhaseDiff(s_phasesBefore[i], s_phasesAfter[i]));
        break;
    }
    if (!failure.empty()) FAIL() << failure;
}



namespace {

constexpr size_t kDifferentialCheckpoints = 10;

std::vector<size_t> differentialCheckpoints(size_t totalSteps) {
    std::vector<size_t> v;
    if (totalSteps <= kDifferentialCheckpoints) {
        for (size_t i = 0; i < totalSteps; i++) v.push_back(i);
        return v;
    }
    v.reserve(kDifferentialCheckpoints);
    for (size_t k = 0; k < kDifferentialCheckpoints; k++) {
        v.push_back(totalSteps * k / (kDifferentialCheckpoints - 1));
    }
    return v;
}

} 

TEST(Differential, TwoEnginesAgreeOnLanes) {
    if (g_intersectionCount > kMaxIntersectionsForSampling) {
        GTEST_SKIP() << "config has " << g_intersectionCount
                     << " intersections, above kMaxIntersectionsForSampling="
                     << kMaxIntersectionsForSampling
                     << " — Differential would exceed wall-clock budget";
    }
    const size_t steps = scaledDifferentialSteps();
    StepMeter meter("phase3.differential", steps);
    Engine a(g_configPath, g_workerThreads);
    Engine b(g_configPath, g_workerThreads);

    const bool sampled = g_intersectionCount > kMaxIntersectionsForFullRun;
    const auto checkpoints = sampled
        ? std::set<size_t>(differentialCheckpoints(steps).begin(),
                           differentialCheckpoints(steps).end())
        : std::set<size_t>();

    std::string failure;
    for (size_t i = 0; i < steps; i++) {
        a.nextStep();
        b.nextStep();
        meter.tick();

        if (sampled && !checkpoints.count(i)) continue;

        auto sa = captureLaneSnapshot(a);
        auto sb = captureLaneSnapshot(b);
        if (sa.laneVehicles != sb.laneVehicles) {
            failure = invariantViolation(
                meter, "lane snapshot", "laneVehicles",
                "engine A == engine B", i,
                describeLaneDiff(sa.laneVehicles, sb.laneVehicles));
            break;
        }
    }
    g_ledger.recordOnce("phase3.differential", meter);
    if (!failure.empty()) FAIL() << failure;
}

TEST(Differential, TwoEnginesAgreeOnPhases) {
    if (g_intersectionCount > kMaxIntersectionsForSampling) {
        GTEST_SKIP() << "config has " << g_intersectionCount
                     << " intersections, above kMaxIntersectionsForSampling="
                     << kMaxIntersectionsForSampling;
    }
    const size_t steps = scaledDifferentialSteps();
    StepMeter meter("phase3.differential-phases", steps);
    Engine a(g_configPath, g_workerThreads);
    Engine b(g_configPath, g_workerThreads);

    const bool sampled = g_intersectionCount > kMaxIntersectionsForFullRun;
    const auto checkpoints = sampled
        ? std::set<size_t>(differentialCheckpoints(steps).begin(),
                           differentialCheckpoints(steps).end())
        : std::set<size_t>();

    std::string failure;
    for (size_t i = 0; i < steps; i++) {
        a.nextStep();
        b.nextStep();
        meter.tick();

        if (sampled && !checkpoints.count(i)) continue;

        auto pa = a.getTrafficLightPhase();
        auto pb = b.getTrafficLightPhase();
        if (pa != pb) {
            failure = invariantViolation(
                meter, "phase map", "",
                "engine A == engine B", i,
                describePhaseDiff(pa, pb));
            break;
        }
    }
    g_ledger.recordOnce("phase3.differential-phases", meter);
    if (!failure.empty()) FAIL() << failure;
}


TEST(Perturbation, ResetFalseDoesNotRestore) {
    if (g_intersectionCount > kMaxIntersectionsForSampling) {
        GTEST_SKIP() << "config has " << g_intersectionCount
                     << " intersections, above kMaxIntersectionsForSampling="
                     << kMaxIntersectionsForSampling;
    }
    const size_t half = scaledPerturbationSteps() / 2;
    StepMeter meter("phase4.reset-false", 2 * half);
    Engine engine(g_configPath, g_workerThreads);

    std::vector<LaneSnapshot> before;
    before.reserve(half);
    for (size_t i = 0; i < half; i++) {
        engine.nextStep();
        meter.tick();
        before.push_back(captureLaneSnapshot(engine));
    }

    engine.reset(false);

    std::vector<LaneSnapshot> after;
    after.reserve(half);
    for (size_t i = 0; i < half; i++) {
        engine.nextStep();
        meter.tick();
        after.push_back(captureLaneSnapshot(engine));
    }

    const size_t n = std::min(before.size(), after.size());
    bool anyDiff = false;
    for (size_t i = 0; i < n; i++) {
        if (before[i].laneVehicles != after[i].laneVehicles) {
            anyDiff = true;
            break;
        }
    }
    g_ledger.recordOnce("phase4.reset-false", meter);
    if (!anyDiff) {
        FAIL() << configNoOp(
            meter,
            "reset(false)",
            "should preserve pre-reset state (not reproduce step-0)",
            "post-reset(false) trajectory identical to pre-reset — "
            "the reset(false) contract cannot be distinguished",
            "verify that Engine::reset(false) does not call the same "
            "clear-and-reseed path as reset(true); the runtime branch "
            "should preserve vehicle positions and signal timers");
    }
}

TEST(Perturbation, DisablingLaneChangeDisablesLaneChange) {
    if (g_intersectionCount > kMaxIntersectionsForSampling) {
        GTEST_SKIP() << "config has " << g_intersectionCount
                     << " intersections, above kMaxIntersectionsForSampling="
                     << kMaxIntersectionsForSampling;
    }
    const size_t steps = scaledPerturbationSteps();
    StepMeter meter("phase4.lane-change", steps);
    Engine engine(g_configPath, g_workerThreads);

    std::map<std::string, std::string> laneOfVehicle;
    std::string failure;
    for (size_t i = 0; i < steps; i++) {
        engine.nextStep();
        meter.tick();
        for (const auto& entry : engine.getLaneVehicles()) {
            const std::string& laneId   = entry.first;
            const auto&        vehicles = entry.second;
            for (const auto& vid : vehicles) {
                auto it = laneOfVehicle.find(vid);
                if (it == laneOfVehicle.end()) {
                    laneOfVehicle.emplace(vid, laneId);
                } else if (it->second != laneId) {
                    failure = invariantViolation(
                        meter, "vehicle", vid,
                        "lane assignment stable with laneChange:false",
                        i,
                        "moved '" + it->second + "' -> '" + laneId + "'");
                    break;
                }
            }
            if (!failure.empty()) break;
        }
        if (!failure.empty()) break;
    }
    g_ledger.recordOnce("phase4.lane-change", meter);
    if (!failure.empty()) FAIL() << failure;
}



int main(int argc, char* argv[]) {
    testing::InitGoogleTest(&argc, argv);
    int rc = RUN_ALL_TESTS();
    std::cout << "\n=== Engine contract — cost ledger ===\n"
              << g_ledger.lines();
    return rc;
}
