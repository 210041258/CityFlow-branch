// =============================================================================
// flow.h
// =============================================================================
#ifndef CITYFLOW_FLOW_H
#define CITYFLOW_FLOW_H

#include <memory>
#include <string>

#include "flow/route.h"
#include "vehicle/vehicle.h"

namespace CityFlow {

class Engine;

class Flow {
    friend class Archive;

public:
    Flow(const VehicleInfo &vehicleTemplate,
         double interval,
         Engine *engine,
         int startTime,
         int endTime,
         std::string id);

    void nextStep(double timeInterval);

    const std::string &getId() const { return id; }

    bool isValid() const { return valid; }

    void setValid(bool value);

    void reset();

private:
    VehicleInfo vehicleTemplate;
    std::shared_ptr<const Route> route;
    double interval;
    double nowTime = 0.0;
    double currentTime = 0.0;
    int startTime = 0;
    int endTime = -1;
    int cnt = 0;
    Engine *engine = nullptr;
    std::string id;
    bool valid = true;
};

}  // namespace CityFlow

#endif // CITYFLOW_FLOW_H
