#pragma once

#include <cstddef>
#include <sstream>
#include <string>

namespace cityflow_test {

// Tracks nextStep() calls against a per-phase budget and produces a
// failure-message fragment describing how much of the budget was spent
// before the failure fired.
//
// Usage:
//   StepMeter meter("phase2b.Monotonic", /*budget=*/200);
//   for (...) { engine.nextStep(); meter.tick(); ... }
//   FAIL() << meter.recap() << " ...domain message...";
//
// The recap string is deterministic (no clocks) so failure output is
// reproducible across runs and platforms.
class StepMeter {
  public:
    StepMeter(std::string phaseName, size_t budget)
        : phaseName_(std::move(phaseName)), budget_(budget) {}

    void tick() { ++used_; }
    size_t used()   const { return used_; }
    size_t budget() const { return budget_; }

    // One-line recap for failure messages. Includes the phase name so
    // a test that runs multiple StepMeters can attribute the recap.
    std::string recap() const {
        std::ostringstream os;
        os << "[" << phaseName_ << "] "
           << used_ << "/" << budget_ << " steps consumed ("
           << percent() << "% of budget)";
        return os.str();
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

// Aggregates one StepMeter per phase into a single multi-line ledger.
// Designed to be printed at the end of a test binary (or on first failure
// via --gtest_break_on_failure) so a reader can see which phase burned
// the budget.
class PhaseLedger {
  public:
    void record(const StepMeter& meter) {
        std::ostringstream os;
        os << "  " << meter.recap() << "\n";
        lines_ += os.str();
    }
    const std::string& lines() const { return lines_; }

  private:
    std::string lines_;
};

}  // namespace cityflow_test
