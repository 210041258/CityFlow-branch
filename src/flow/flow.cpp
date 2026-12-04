// =============================================================================
// flow.cpp
// =============================================================================
#include "flow/flow.h"

#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include "engine/engine.h"

namespace CityFlow {

Flow::Flow(const VehicleInfo &vehicleTemplate,
           double interval,
           Engine *engine,
           int startTime,
           int endTime,
           std::string id)
    : vehicleTemplate(vehicleTemplate),
      route(vehicleTemplate.route),
      interval(interval),
      nowTime(interval),
      startTime(startTime),
      endTime(endTime),
      engine(engine),
      id(std::move(id)) {
    assert(engine != nullptr && "Flow requires a non-null engine");
    assert(interval > 0.0 && "Flow interval must be positive");
    assert(endTime == -1 || endTime >= startTime);
}

void Flow::setValid(bool value) {
    if (valid && !value) {
        std::cerr << "[warning] Invalid route '" << id
                  << "'. Omitted by default." << std::endl;
    }
    valid = value;
}

void Flow::nextStep(double timeInterval) {
    if (!valid) return;
    if (endTime != -1 && currentTime > endTime) return;

    if (currentTime >= startTime) {
        while (nowTime >= interval) {
            auto vehicle = std::make_unique<Vehicle>(
                vehicleTemplate,
                id + "_" + std::to_string(cnt++),
                engine,
                this
            );

            Road *firstRoad = vehicle->getFirstRoad();
            if (firstRoad == nullptr) {
                setValid(false);
                return;
            }

            Vehicle *raw = vehicle.release();
            engine->pushVehicle(raw, false);
            firstRoad->addPlanRouteVehicle(raw);

            nowTime -= interval;
        }
        nowTime += timeInterval;
    }

    currentTime += timeInterval;
}

void Flow::reset() {
    nowTime = interval;
    currentTime = 0.0;
    cnt = 0;
}

}  // namespace CityFlow
