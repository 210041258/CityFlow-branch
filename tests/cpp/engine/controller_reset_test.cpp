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

// Snapshot the phase map alone — the smallest unit of controller state.
std::map<std::string, std::string> currentPhases(Engine& engine) {
    return engine.getTrafficLightPhase();
}

}  // namespace

// ---------------------------------------------------------------------------
// EngineControllerStability
//
// Two independent Engine instances, same config, same thread count, same
// number of steps. Under "rlTrafficLight": false the phase sequence is
// driven entirely by the controller, so two engines that never interact
// must produce identical trajectories. This is the cheapest falsifiable
// check that the controller's state is fully determined by the config.
// ---------------------------------------------------------------------------
TEST(EngineControllerStability, TwoEnginesProduceIdenticalPhases) {
    constexpr size_t kSteps = 500;

    Engine a(g_configFile, g_threads);
    Engine b(g_configFile, g_threads);

    PhaseTrajectory ta, tb;
    ta.reserve(kSteps);
    tb.reserve(kSteps);

    for (size_t i = 0; i < kSteps; i++) {
        a.nextStep();
        b.nextStep();
        ta.push_back(currentPhases(a));
        tb.push_back(currentPhases(b));

        if (ta.back() != tb.back()) {
            FAIL() << "engines diverged at step " << i << "\n"
                   << describePhaseDiff(ta.back(), tb.back());
        }
    }

    EXPECT_EQ(countPhaseChanges(ta), countPhaseChanges(tb))
        << "phase-change counts differ between two fresh engines: a="
        << countPhaseChanges(ta) << " b=" << countPhaseChanges(tb);
}

// ---------------------------------------------------------------------------
// EngineControllerReset
//
// reset(true) must restore the controller to its *pre-run* state, not just
// to a "runnable" state. The strongest available evidence: after reset, the
// controller produces the exact same phase sequence it produced the first
// time. A controller that leaks state across reset will diverge at the
// first step whose outcome depended on that state.
//
// This is stricter than EngineResetDeterminism because it isolates the
// controller alone — no lane snapshots, no vehicle positions. A failure
// here points unambiguously at the controller; a failure in
// EngineResetDeterminism could be the controller or the engine or the
// vehicle bookkeeping.
// ---------------------------------------------------------------------------
TEST(EngineControllerReset, PhaseSequenceMatchesAfterReset) {
    constexpr size_t kSteps = 200;

    Engine engine(g_configFile, g_threads);

    PhaseTrajectory before;
    before.reserve(kSteps);
    for (size_t i = 0; i < kSteps; i++) {
        engine.nextStep();
        before.push_back(currentPhases(engine));
    }

    engine.reset(true);

    PhaseTrajectory after;
    after.reserve(kSteps);
    for (size_t i = 0; i < kSteps; i++) {
        engine.nextStep();
        after.push_back(currentPhases(engine));
    }

    ASSERT_EQ(after.size(), before.size())
        << "reset() changed the controller's episode length";

    for (size_t i = 0; i < before.size(); i++) {
        if (before[i] == after[i]) {
            continue;
        }
        FAIL() << "controller diverges at step " << i
               << " after reset(true)\n"
               << describePhaseDiff(before[i], after[i]);
    }
}

// ---------------------------------------------------------------------------
// EngineControllerResetFalse
//
// Negative control, mirroring EngineResetNegativeControl but scoped to the
// controller. reset(false) is *supposed* to keep state; the contract is
// weaker than reset(true)'s, but it is still a contract: the controller
// must keep running from where it left off, not jump to step 0 or restart
// its cycle. This test asserts continuity, not identity.
//
// If this test fails, either:
//   * reset(false) is clearing the controller state it shouldn't, or
//   * the controller is non-deterministic enough that continuity cannot
//     be asserted.
// Either way, ControllerReset's positive assertion is worth revisiting.
// ---------------------------------------------------------------------------
TEST(EngineControllerResetFalse, PhaseStateIsContinuousAcrossResetFalse) {
    constexpr size_t kSteps = 100;

    Engine engine(g_configFile, g_threads);

    PhaseTrajectory before;
    before.reserve(kSteps);
    for (size_t i = 0; i < kSteps; i++) {
        engine.nextStep();
        before.push_back(currentPhases(engine));
    }

    engine.reset(false);

    PhaseSnapshotMap immediatelyAfterReset = currentPhases(engine);

    // The controller must still name every intersection it named before.
    EXPECT_EQ(sortedKeys(immediatelyAfterReset).size(),
              sortedKeys(before.back()).size())
        << "reset(false) dropped or added intersections from the phase map";

    // And it must not have reverted to the step-0 state wholesale.
    const size_t stepZeroChangeCount =
        countPhaseChanges({before.front(), immediatelyAfterReset});
    EXPECT_GE(stepZeroChangeCount,
              countPhaseChanges({before.front(), before.back()}))
        << "reset(false) reverted the controller to (or near) its step-0 "
           "state — reset(false) should be a no-op for the controller";
}

// ---------------------------------------------------------------------------
// EngineControllerIdempotence
//
// reset(true) twice in a row from the same terminal state must yield the
// same next-step phase. Catches a controller that accumulates a
// "reset count" or advances its RNG on every reset() call, which would
// make the second reset diverge from the first — invisible to
// PhaseSequenceMatchesAfterReset because that test only resets once.
// ---------------------------------------------------------------------------
TEST(EngineControllerIdempotence, TwoResetsProduceSameFirstStep) {
    constexpr size_t kWarmup = 50;

    Engine engine(g_configFile, g_threads);
    for (size_t i = 0; i < kWarmup; i++) {
        engine.nextStep();
    }

    engine.reset(true);
    engine.nextStep();
    PhaseSnapshotMap firstAfterFirstReset = currentPhases(engine);

    engine.reset(true);
    engine.nextStep();
    PhaseSnapshotMap firstAfterSecondReset = currentPhases(engine);

    ASSERT_EQ(sortedKeys(firstAfterSecondReset).size(),
              sortedKeys(firstAfterFirstReset).size())
        << "second reset(true) changed the phase-map intersection set";

    if (firstAfterFirstReset != firstAfterSecondReset) {
        FAIL() << "reset(true) is not idempotent — first step after reset "
                  "differs between two consecutive resets\n"
               << describePhaseDiff(firstAfterFirstReset,
                                    firstAfterSecondReset);
    }
}