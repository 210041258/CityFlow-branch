#include "roadnet/trafficlight.h"
#include "roadnet/roadnet.h"

#include <stdexcept>

namespace CityFlow {

    double TrafficLight::totalCycleTime() const {
        double sum = 0.0;
        for (const auto &phase : phases) sum += phase.time;
        return sum;
    }

    void TrafficLight::init(int initPhaseIndex) {
        if (!intersection || intersection->isVirtual)
            return;
        if (phases.empty())
            return;
        // Defensive: clamp invalid index to 0 instead of UB.
        if (initPhaseIndex < 0 || initPhaseIndex >= static_cast<int>(phases.size())) {
            initPhaseIndex = 0;
        }
        this->curPhaseIndex  = initPhaseIndex;
        this->remainDuration = phases[initPhaseIndex].time;
    }

    const LightPhase &TrafficLight::getCurrentPhase() const {
        assert(curPhaseIndex >= 0 && curPhaseIndex < static_cast<int>(phases.size()));
        return phases.at(static_cast<size_t>(curPhaseIndex));
    }

    LightPhase &TrafficLight::getCurrentPhase() {
        assert(curPhaseIndex >= 0 && curPhaseIndex < static_cast<int>(phases.size()));
        return phases.at(static_cast<size_t>(curPhaseIndex));
    }

    const Intersection &TrafficLight::getIntersection() const {
        assert(intersection);
        return *intersection;
    }

    Intersection &TrafficLight::getIntersection() {
        assert(intersection);
        return *intersection;
    }

    void TrafficLight::passTime(double seconds) {
        if (!intersection || intersection->isVirtual || phases.empty())
            return;

        // Guard against zero-length cycles, which would otherwise loop forever.
        if (totalCycleTime() <= 0.0)
            return;

        remainDuration -= seconds;
        while (remainDuration <= 0.0) {
            curPhaseIndex = (curPhaseIndex + 1) % static_cast<int>(phases.size());
            remainDuration += phases[static_cast<size_t>(curPhaseIndex)].time;
        }
    }

    bool TrafficLight::setPhase(int phaseIndex) {
        if (phases.empty() || phaseIndex < 0 || phaseIndex >= static_cast<int>(phases.size()))
            return false;
        curPhaseIndex  = phaseIndex;
        remainDuration = phases[static_cast<size_t>(phaseIndex)].time;
        return true;
    }

    void TrafficLight::reset() {
        init(0);
    }

}
