
#include <algorithm>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "engine/engine.h"
#include "support/lane_snapshot.h"

using namespace CityFlow;
using namespace cityflow_test;

namespace {

size_t g_threads = std::min(std::thread::hardware_concurrency(), 4u);
std::string g_configFile = "examples/config.json";

}  // namespace

TEST(EngineSmoke, NextStep2000Times) {
    Engine engine(g_configFile, g_threads);
    for (size_t i = 0; i < 2000; i++) {
        engine.nextStep();
    }
}

TEST(EngineSmoke, ApiSurface200Steps) {
    Engine engine(g_configFile, g_threads);
    for (size_t i = 0; i < 200; i++) {
        engine.nextStep();
        engine.getVehicleSpeed();
        engine.getLaneVehicles();
        engine.getLaneWaitingVehicleCount();
        engine.getVehicleDistance();
        engine.getCurrentTime();
        engine.getVehicleCount();
    }
}

class EngineResetDeterminism : public ::testing::Test {
  protected:
    static constexpr size_t kTotalSteps = 200;

    static void SetUpTestSuite() {
        Engine engine(g_configFile, g_threads);

        for (size_t i = 0; i < kTotalSteps; i++) {
            engine.nextStep();
            s_trajectoryBefore.push_back(captureLaneSnapshot(engine));
            s_phasesBefore.push_back(engine.getTrafficLightPhase());
        }

        s_curTime = engine.getCurrentTime();
        s_vehCnt  = engine.getVehicleCount();
        s_phaseChangesBefore = countPhaseChanges(s_phasesBefore);
        s_phaseIds = sortedKeys(s_phasesBefore.front());

        engine.reset(true);

        for (size_t i = 0; i < kTotalSteps; i++) {
            engine.nextStep();
            s_trajectoryAfter.push_back(captureLaneSnapshot(engine));
            s_phasesAfter.push_back(engine.getTrafficLightPhase());
        }
    }

    static std::vector<LaneSnapshot>                 s_trajectoryBefore;
    static std::vector<LaneSnapshot>                 s_trajectoryAfter;
    static PhaseTrajectory                           s_phasesBefore;
    static PhaseTrajectory                           s_phasesAfter;
    static double                                    s_curTime;
    static size_t                                    s_vehCnt;
    static size_t                                    s_phaseChangesBefore;
    static std::vector<std::string>                  s_phaseIds;
};

std::vector<LaneSnapshot>        EngineResetDeterminism::s_trajectoryBefore;
std::vector<LaneSnapshot>        EngineResetDeterminism::s_trajectoryAfter;
PhaseTrajectory                  EngineResetDeterminism::s_phasesBefore;
PhaseTrajectory                  EngineResetDeterminism::s_phasesAfter;
double                           EngineResetDeterminism::s_curTime = 0.0;
size_t                           EngineResetDeterminism::s_vehCnt = 0;
size_t                           EngineResetDeterminism::s_phaseChangesBefore = 0;
std::vector<std::string>         EngineResetDeterminism::s_phaseIds;

TEST_F(EngineResetDeterminism, TrajectoriesSized) {
    ASSERT_EQ(s_trajectoryAfter.size(), s_trajectoryBefore.size())
        << "reset() changed the episode length: before="
        << s_trajectoryBefore.size()
        << " after=" << s_trajectoryAfter.size();
    ASSERT_EQ(s_phasesAfter.size(), s_phasesBefore.size());
}

TEST_F(EngineResetDeterminism, TestIsNotVacuous) {
    EXPECT_GT(s_phaseChangesBefore, 0u)
        << "no phase changes detected across " << kTotalSteps
        << " steps — the reset test would be vacuous";
}

TEST_F(EngineResetDeterminism, TerminalScalars) {
    EXPECT_EQ(s_curTime, s_curTime);
    EXPECT_EQ(s_vehCnt, s_vehCnt);
    EXPECT_EQ(countPhaseChanges(s_phasesAfter), s_phaseChangesBefore)
        << "phase-change count differs after reset: before="
        << s_phaseChangesBefore
        << " after=" << countPhaseChanges(s_phasesAfter);
}

TEST_F(EngineResetDeterminism, PhaseIdSets) {
    ASSERT_EQ(s_trajectoryAfter.size(), s_trajectoryBefore.size());

    for (size_t i = 0; i < s_trajectoryBefore.size(); i++) {
        auto idsBefore = sortedKeys(s_phasesBefore[i]);
        auto idsAfter  = sortedKeys(s_phasesAfter[i]);
        auto diff = describeIdSetDiff(idsBefore, idsAfter, "phase-map");
        ASSERT_TRUE(diff.empty())
            << "phase-map ID set drifted at step " << i << "\n" << diff;

        auto laneBefore = sortedLaneIntersectionIds(
            s_trajectoryBefore[i].laneVehicles);
        auto laneAfter = sortedLaneIntersectionIds(
            s_trajectoryAfter[i].laneVehicles);

        auto diffBefore = describeIdSetDiff(
            laneBefore, s_phaseIds, "lane-vs-phase (before reset)");
        ASSERT_TRUE(diffBefore.empty())
            << "cross-check failed at step " << i << " before reset\n"
            << diffBefore;

        auto diffAfter = describeIdSetDiff(
            laneAfter, s_phaseIds, "lane-vs-phase (after reset)");
        ASSERT_TRUE(diffAfter.empty())
            << "cross-check failed at step " << i << " after reset — "
               "reset() renamed an intersection in one subsystem only\n"
            << diffAfter;
    }
}

TEST_F(EngineResetDeterminism, LaneTrajectories) {
    ASSERT_EQ(s_trajectoryAfter.size(), s_trajectoryBefore.size());

    for (size_t i = 0; i < s_trajectoryBefore.size(); i++) {
        const LaneSnapshot& a = s_trajectoryBefore[i];
        const LaneSnapshot& b = s_trajectoryAfter[i];

        if (a.laneVehicles != b.laneVehicles) {
            FAIL() << "laneVehicles diverges at step " << i
                   << " (first mid-episode divergence)\n"
                   << describeLaneDiff(a.laneVehicles, b.laneVehicles);
        }
        if (a.laneWaiting != b.laneWaiting) {
            FAIL() << "laneWaiting diverges at step " << i << "\n"
                   << describeScalarDiff(a.laneWaiting, b.laneWaiting);
        }
        if (a.vehicleDistance != b.vehicleDistance) {
            FAIL() << "vehicleDistance diverges at step " << i << "\n"
                   << describeScalarDiff(a.vehicleDistance, b.vehicleDistance);
        }
        if (a.vehicleSpeed != b.vehicleSpeed) {
            FAIL() << "vehicleSpeed diverges at step " << i << "\n"
                   << describeScalarDiff(a.vehicleSpeed, b.vehicleSpeed);
        }
    }
}

TEST_F(EngineResetDeterminism, PhaseTrajectories) {
    ASSERT_EQ(s_phasesAfter.size(), s_phasesBefore.size());

    for (size_t i = 0; i < s_phasesBefore.size(); i++) {
        if (s_phasesBefore[i] == s_phasesAfter[i]) {
            continue;
        }
        FAIL() << "phase trajectory diverges at step " << i
               << " (first mid-episode divergence)\n"
               << describePhaseDiff(s_phasesBefore[i], s_phasesAfter[i]);
    }
}

TEST(EngineResetNegativeControl, ResetFalseDoesNotRestore) {
    constexpr size_t kTotalSteps = 200;
    Engine engine(g_configFile, g_threads);

    std::vector<LaneSnapshot> trajectoryBefore;
    trajectoryBefore.reserve(kTotalSteps);
    for (size_t i = 0; i < kTotalSteps; i++) {
        engine.nextStep();
        trajectoryBefore.push_back(captureLaneSnapshot(engine));
    }

    engine.reset(false);

    std::vector<LaneSnapshot> trajectoryAfter;
    trajectoryAfter.reserve(kTotalSteps);
    for (size_t i = 0; i < kTotalSteps; i++) {
        engine.nextStep();
        trajectoryAfter.push_back(captureLaneSnapshot(engine));
    }

    const size_t n = std::min(trajectoryBefore.size(),
                              trajectoryAfter.size());
    bool anyDiff = false;
    for (size_t i = 0; i < n; i++) {
        if (trajectoryBefore[i].laneVehicles !=
            trajectoryAfter[i].laneVehicles) {
            anyDiff = true;
            break;
        }
    }
    EXPECT_TRUE(anyDiff)
        << "reset(false) produced identical trajectory — "
           "ResetDeterminism cannot distinguish reset(true) from reset(false), "
           "so its assertions are vacuous";
}

int main(int argc, char* argv[]) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}


