#pragma once

#include <sstream>
#include <string>

#include "support/step_meter.h"

namespace cityflow_test {

// "config typo at field X" — Phase 0 failure.
//
// fieldPath  : dotted JSON path into the config, e.g. "intersections[0].phases"
// expected   : what the schema requires
// actual     : what the config contains
// stepMeter  : the phase 0 meter (will read 0/0 — config parsing makes no
//              nextStep calls, so the recap is the honest "0 steps spent")
inline std::string configTypo(
    const StepMeter& meter,
    const std::string& fieldPath,
    const std::string& expected,
    const std::string& actual) {
    std::ostringstream os;
    os << "CONFIG TYPO at field '" << fieldPath << "'\n"
       << "  expected: " << expected << "\n"
       << "  actual  : " << actual   << "\n"
       << "  " << meter.recap() << "\n"
       << "  fix: edit " << fieldPath << " in the config file; no engine "
          "state was consumed before this failure";
    return os.str();
}

// "vehicle Y broke invariant Z" — Phase 1/2 failure.
//
// vehicleId  : the offending vehicle ID
// invariant  : short name, e.g. "speed >= 0", "distance monotonic"
// stepIndex  : which simulation step the violation appeared at
// observed   : the value that violated the invariant
inline std::string invariantViolation(
    const StepMeter& meter,
    const std::string& vehicleId,
    const std::string& invariant,
    size_t stepIndex,
    const std::string& observed) {
    std::ostringstream os;
    os << "INVARIANT VIOLATION: vehicle '" << vehicleId << "'\n"
       << "  invariant: " << invariant << "\n"
       << "  observed : " << observed << " at step " << stepIndex << "\n"
       << "  " << meter.recap() << "\n"
       << "  first divergence at step " << stepIndex
       << " — the failure fired before the phase budget was exhausted, "
          "so the remaining " << (meter.budget() - meter.used())
       << " steps are unreached";
    return os.str();
}

// "config axis A is a no-op" — Phase 4 failure.
//
// axisName   : config field that should have changed behavior, e.g. "demand"
// axisChange : human-readable delta, e.g. "doubled"
// observed   : what the two configs actually produced, e.g.
//              "vehicle count 120 -> 120 (delta 0)"
inline std::string configNoOp(
    const StepMeter& meter,
    const std::string& axisName,
    const std::string& axisChange,
    const std::string& observed) {
    std::ostringstream os;
    os << "CONFIG AXIS IS A NO-OP: '" << axisName << "'\n"
       << "  change   : " << axisChange << "\n"
       << "  observed : " << observed << "\n"
       << "  " << meter.recap() << "\n"
       << "  the config axis was plumbed through without effect — "
          "check that Engine reads '" << axisName << "' at construction "
          "and that no later code overrides it";
    return os.str();
}

}  // namespace cityflow_test
