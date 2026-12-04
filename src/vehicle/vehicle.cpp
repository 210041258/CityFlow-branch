#include "vehicle/vehicle.h"
#include "engine/engine.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <random>

namespace CityFlow {


Vehicle::ControllerInfo::ControllerInfo(Vehicle *vehicle,
                                        std::shared_ptr<const Route> route,
                                        std::mt19937 *rnd)
    : router(vehicle, route, rnd) {
    enterLaneLinkTime = std::numeric_limits<int>::max();
}

Vehicle::ControllerInfo::ControllerInfo(Vehicle *vehicle,
                                        const Vehicle::ControllerInfo &other)
    : ControllerInfo(other) {
    router.setVehicle(vehicle);
}

Vehicle::Vehicle(const Vehicle &vehicle, Flow *flow)
    : vehicleInfo(vehicle.vehicleInfo),
      controllerInfo(this, vehicle.controllerInfo),
      laneChangeInfo(vehicle.laneChangeInfo),
      buffer(vehicle.buffer),
      priority(vehicle.priority),
      id(vehicle.id),
      engine(vehicle.engine),
      laneChange(std::make_shared<SimpleLaneChange>(this, *vehicle.laneChange)),
      flow(flow) {
    enterTime = vehicle.enterTime;
}

Vehicle::Vehicle(const Vehicle &vehicle, const std::string &id,
                 Engine *engine, Flow *flow)
    : vehicleInfo(vehicle.vehicleInfo),
      controllerInfo(this, vehicle.controllerInfo),
      laneChangeInfo(vehicle.laneChangeInfo),
      buffer(vehicle.buffer),
      id(id),
      engine(engine),
      laneChange(std::make_shared<SimpleLaneChange>(this)),
      flow(flow) {
    while (engine->checkPriority(priority = engine->rnd())) {}
    controllerInfo.router.setVehicle(this);
    enterTime = vehicle.enterTime;
}

Vehicle::Vehicle(const VehicleInfo &vehicleInfo, const std::string &id,
                 Engine *engine, Flow *flow)
    : vehicleInfo(vehicleInfo),
      controllerInfo(this, vehicleInfo.route, &(engine->rnd)),
      id(id),
      engine(engine),
      laneChange(std::make_shared<SimpleLaneChange>(this)),
      flow(flow) {
    const double decel = std::max(vehicleInfo.usualNegAcc, eps);
    controllerInfo.approachingIntersectionDistance =
        vehicleInfo.maxSpeed * vehicleInfo.maxSpeed / decel / 2.0
        + vehicleInfo.maxSpeed * engine->getInterval() * 2.0;

    while (engine->checkPriority(priority = engine->rnd())) {}
    enterTime = engine->getCurrentTime();
}


void Vehicle::setDeltaDistance(double dis) {
    if (buffer.isDisSet && dis >= buffer.deltaDis) return;

    unSetEnd();
    unSetDrivable();

    buffer.deltaDis = dis;
    double remaining = controllerInfo.dis + dis;
    Drivable *drivable = getCurDrivable();

    for (int i = 0; drivable && remaining > drivable->getLength(); ++i) {
        remaining -= drivable->getLength();
        Drivable *nextDrivable = controllerInfo.router.getNextDrivable(i);
        if (nextDrivable == nullptr) {
            assert(controllerInfo.router.isLastRoad(drivable));
            setEnd(true);
            setDis(drivable->getLength());
            return;
        }
        drivable = nextDrivable;
        setDrivable(drivable);
    }
    setDis(remaining);
}

void Vehicle::setSpeed(double speed) {
    buffer.speed = speed;
    buffer.isSpeedSet = true;
}

Drivable *Vehicle::getChangedDrivable() const {
    return buffer.isDrivableSet ? buffer.drivable : nullptr;
}



Point Vehicle::getPoint() const {
    const Drivable *cur = controllerInfo.drivable;
    if (cur == nullptr) return Point{0.0, 0.0};

    if (std::fabs(laneChangeInfo.offset) < eps || !cur->isLane()) {
        return cur->getPointByDistance(controllerInfo.dis);
    }

    const Lane *lane = static_cast<const Lane *>(cur);
    std::vector<Lane> &lanes = lane->getBelongRoad()->getLanes();

    const int target = lane->getLaneIndex() + (laneChangeInfo.offset > 0 ? 1 : -1);
    if (target < 0 || target >= static_cast<int>(lanes.size())) {
        return lane->getPointByDistance(controllerInfo.dis);
    }

    const Point origin = lane->getPointByDistance(controllerInfo.dis);
    const Point next   = lanes[target].getPointByDistance(controllerInfo.dis);
    const double t = 2.0 * laneChangeInfo.offset /
                     (lane->getWidth() + lanes[target].getWidth());

    Point p;
    p.x = next.x * t + origin.x * (1.0 - t);
    p.y = next.y * t + origin.y * (1.0 - t);
    return p;
}

std::pair<Point, Point> Vehicle::getCurPos() const {
    std::pair<Point, Point> ret;
    if (controllerInfo.drivable == nullptr) return ret;

    ret.first = controllerInfo.drivable->getPointByDistance(controllerInfo.dis);
    const Point direction =
        controllerInfo.drivable->getDirectionByDistance(controllerInfo.dis);
    Point tail(ret.first);
    tail.x -= direction.x * vehicleInfo.len;
    tail.y -= direction.y * vehicleInfo.len;
    ret.second = tail;
    return ret;
}


void Vehicle::update() {
    if (buffer.isEndSet) {
        controllerInfo.end = buffer.end;
        buffer.isEndSet = false;
    }

    if (buffer.isDisSet) {
        controllerInfo.dis = buffer.dis;
        buffer.isDisSet = false;
    }

    if (buffer.isSpeedSet) {
        vehicleInfo.speed = buffer.speed;
        buffer.isSpeedSet = false;
    }
    if (buffer.isCustomSpeedSet) {
        buffer.isCustomSpeedSet = false;
    }

    if (buffer.isDrivableSet) {
        controllerInfo.prevDrivable = controllerInfo.drivable;
        controllerInfo.drivable = buffer.drivable;
        buffer.isDrivableSet = false;
        controllerInfo.router.update();
    }

    if (buffer.isEnterLaneLinkTimeSet) {
        controllerInfo.enterLaneLinkTime = buffer.enterLaneLinkTime;
        buffer.isEnterLaneLinkTimeSet = false;
    }
    controllerInfo.blocker = buffer.isBlockerSet ? buffer.blocker : nullptr;
    buffer.isBlockerSet = false;

    if (buffer.isNotifiedVehicles) {
        buffer.notifiedVehicles.clear();
        buffer.isNotifiedVehicles = false;
    }
}



void Vehicle::updateLeaderAndGap(Vehicle *leader) {
    controllerInfo.leader = nullptr;
    controllerInfo.gap = std::numeric_limits<double>::max();

    if (controllerInfo.drivable == nullptr) return;

    if (leader != nullptr && leader->getCurDrivable() == getCurDrivable()) {
        controllerInfo.leader = leader;
        controllerInfo.gap =
            leader->getDistance() - leader->getLen() - controllerInfo.dis;
        return;
    }

    const double horizon = controllerInfo.approachingIntersectionDistance;
    double dis = controllerInfo.drivable->getLength() - controllerInfo.dis;
    if (dis > horizon) return;

    for (int i = 0; dis <= horizon; ++i) {
        Drivable *drivable = getNextDrivable(i);
        if (drivable == nullptr) return;

        if (drivable->isLaneLink()) {
            for (auto *laneLink :
                 static_cast<LaneLink *>(drivable)->getStartLane()->getLaneLinks()) {
                Vehicle *candidate = laneLink->getLastVehicle();
                if (candidate == nullptr) continue;
                const double g =
                    dis + candidate->getDistance() - candidate->getLen();
                if (g < controllerInfo.gap) {
                    controllerInfo.leader = candidate;
                    controllerInfo.gap = g;
                }
            }
            if (controllerInfo.leader != nullptr) return;
        } else {
            Vehicle *candidate = drivable->getLastVehicle();
            if (candidate != nullptr) {
                controllerInfo.leader = candidate;
                controllerInfo.gap =
                    dis + candidate->getDistance() - candidate->getLen();
                return;
            }
        }

        dis += drivable->getLength();
    }
}



double Vehicle::getNoCollisionSpeed(double vL, double dL, double vF, double dF,
                                    double gap, double interval,
                                    double targetGap) const {
    if (dL <= 0.0) dL = eps;
    if (dF <= 0.0) return -100.0;

    const double c = vF * interval / 2.0 + targetGap
                     - 0.5 * vL * vL / dL - gap;
    const double a = 0.5 / dF;
    const double b = 0.5 * interval;

    if (b * b < 4.0 * a * c) return -100.0;
    const double v1 = (std::sqrt(b * b - 4.0 * a * c) - b) / (2.0 * a);
    const double v2 = 2.0 * vL - dL * interval
                      + 2.0 * (gap - targetGap) / interval;
    return min2double(v1, v2);
}

double Vehicle::getCarFollowSpeed(double interval) {
    Vehicle *leader = getLeader();
    if (leader == nullptr) {
        return hasSetCustomSpeed() ? std::min(buffer.customSpeed, vehicleInfo.maxSpeed)
                                   : vehicleInfo.maxSpeed;
    }

    double v = getNoCollisionSpeed(leader->getSpeed(), leader->getMaxNegAcc(),
                                   vehicleInfo.speed, vehicleInfo.maxNegAcc,
                                   controllerInfo.gap, interval, 0.0);

    if (hasSetCustomSpeed()) {
        return std::min(buffer.customSpeed, v);
    }

    v = std::min(v,
                 getNoCollisionSpeed(leader->getSpeed(), leader->getUsualNegAcc(),
                                     vehicleInfo.speed, vehicleInfo.usualNegAcc,
                                     controllerInfo.gap, interval,
                                     vehicleInfo.minGap));

    const double closing = std::max(vehicleInfo.speed - leader->getSpeed(), 0.0);
    const double predictedGap =
        controllerInfo.gap + (leader->getSpeed() + closing / 2.0) * interval
        - vehicleInfo.speed * interval / 2.0;
    v = std::min(v, predictedGap / (vehicleInfo.headwayTime + interval / 2.0));

    return v;
}

double Vehicle::getStopBeforeSpeed(double distance, double interval) const {
    assert(distance >= 0.0);
    if (distance <= eps) return 0.0;

    if (getBrakeDistanceAfterAccel(vehicleInfo.usualPosAcc,
                                   vehicleInfo.usualNegAcc,
                                   interval) < distance) {
        return std::min(vehicleInfo.speed + vehicleInfo.usualPosAcc * interval,
                        vehicleInfo.maxSpeed);
    }

    const double takeInterval =
        2.0 * distance / (vehicleInfo.speed + eps) / interval;
    if (takeInterval >= 1.0) {
        return vehicleInfo.speed - vehicleInfo.speed / std::floor(takeInterval);
    }
    return vehicleInfo.speed * (1.0 - 1.0 / std::max(takeInterval, eps));
}

double Vehicle::getBrakeDistanceAfterAccel(double acc, double dec,
                                           double interval) const {
    if (dec <= 0.0) dec = eps;
    const double nextSpeed = vehicleInfo.speed + acc * interval;
    return (vehicleInfo.speed + nextSpeed) * interval / 2.0
           + nextSpeed * nextSpeed / dec / 2.0;
}


int Vehicle::getReachSteps(double distance, double targetSpeed, double acc) const {
    if (distance <= 0.0) return 0;
    if (engine == nullptr) return 0;
    const double interval = engine->getInterval();

    if (vehicleInfo.speed > targetSpeed) {
        return static_cast<int>(std::ceil(distance / vehicleInfo.speed));
    }

    const double dAccel = getDistanceUntilSpeed(targetSpeed, acc);
    if (dAccel > distance) {
        const double v = std::sqrt(vehicleInfo.speed * vehicleInfo.speed
                                   + 2.0 * acc * distance);
        return static_cast<int>(std::ceil((v - vehicleInfo.speed) / acc / interval));
    }
    return static_cast<int>(std::ceil((targetSpeed - vehicleInfo.speed) / acc / interval))
           + static_cast<int>(std::ceil((distance - dAccel) / targetSpeed / interval));
}

int Vehicle::getReachStepsOnLaneLink(double distance, LaneLink *laneLink) const {
    if (laneLink == nullptr) return 0;
    return getReachSteps(distance,
                         laneLink->isTurn() ? vehicleInfo.turnSpeed
                                            : vehicleInfo.maxSpeed,
                         vehicleInfo.usualPosAcc);
}

double Vehicle::getDistanceUntilSpeed(double speed, double acc) const {
    if (speed <= vehicleInfo.speed || acc <= 0.0) return 0.0;
    if (engine == nullptr) return 0.0;
    const double interval = engine->getInterval();

    const int wholeSteps = static_cast<int>(
        std::floor((speed - vehicleInfo.speed) / (acc * interval)));
    const double endSpeed = vehicleInfo.speed + wholeSteps * acc * interval;
    double dis = (vehicleInfo.speed + endSpeed) * (wholeSteps * interval) / 2.0;

    const double rem = speed - endSpeed;
    if (rem > eps) {
        dis += (endSpeed + speed) / 2.0 * (rem / acc);
    }
    return dis;
}


bool Vehicle::canYield(double dist) const {
    return (dist > 0.0 && getMinBrakeDistance() < dist - vehicleInfo.yieldDistance) ||
           (dist < 0.0 && dist + vehicleInfo.len < 0.0);
}

bool Vehicle::isIntersectionRelated() {
    if (controllerInfo.drivable == nullptr) return false;
    if (controllerInfo.drivable->isLaneLink()) return true;
    if (controllerInfo.drivable->isLane()) {
        Drivable *drivable = getNextDrivable();
        if (drivable && drivable->isLaneLink() &&
            controllerInfo.drivable->getLength() - controllerInfo.dis
                <= controllerInfo.approachingIntersectionDistance) {
            return true;
        }
    }
    return false;
}



ControlInfo Vehicle::getNextSpeed(double interval) {
    ControlInfo controlInfo;
    Drivable *drivable = controllerInfo.drivable;
    if (drivable == nullptr) {
        controlInfo.speed = 0.0;
        return controlInfo;
    }

    double v = std::min({vehicleInfo.maxSpeed,
                         vehicleInfo.speed + vehicleInfo.maxPosAcc * interval,
                         drivable->getMaxSpeed()});

    v = std::min(v, getCarFollowSpeed(interval));

    if (isIntersectionRelated()) {
        v = std::min(v, getIntersectionRelatedSpeed(interval));
    }

    if (laneChange) {
        v = std::min(v, laneChange->yieldSpeed(interval));
        if (!controllerInfo.router.onValidLane()) {
            const double gapToEnd = drivable->getLength() - controllerInfo.dis;
            v = std::min(v,
                getNoCollisionSpeed(0.0, 1.0, vehicleInfo.speed,
                                    vehicleInfo.maxNegAcc, gapToEnd,
                                    interval, vehicleInfo.minGap));
        }
    }

    v = std::max(v, vehicleInfo.speed - vehicleInfo.maxNegAcc * interval);
    v = std::max(v, 0.0);

    controlInfo.speed = v;
    return controlInfo;
}

double Vehicle::getIntersectionRelatedSpeed(double interval) {
    double v = vehicleInfo.maxSpeed;
    Drivable *nextDrivable = getNextDrivable();
    const LaneLink *laneLink = nullptr;

    if (nextDrivable && nextDrivable->isLaneLink()) {
        laneLink = static_cast<const LaneLink *>(nextDrivable);
        const double distToStopLine =
            controllerInfo.drivable->getLength() - controllerInfo.dis;

        if (!laneLink->isAvailable() || !laneLink->getEndLane()->canEnter(this)) {
            if (getMinBrakeDistance() <= distToStopLine) {
                return std::min(v, getStopBeforeSpeed(distToStopLine, interval));
            }
        }
        if (laneLink->isTurn()) {
            v = std::min(v, vehicleInfo.turnSpeed);
        }
    } else if (controllerInfo.drivable->isLaneLink()) {
        laneLink = static_cast<const LaneLink *>(controllerInfo.drivable);
    }

    if (laneLink == nullptr) return v;

    const double distanceToLaneLinkStart =
        controllerInfo.drivable->isLane()
            ? -(controllerInfo.drivable->getLength() - controllerInfo.dis)
            : controllerInfo.dis;

    for (auto &cross : laneLink->getCrosses()) {
        const double distanceOnLaneLink = cross->getDistanceByLane(laneLink);
        if (distanceOnLaneLink < distanceToLaneLinkStart) continue;
        if (cross->canPass(this, laneLink, distanceToLaneLinkStart)) continue;

        v = std::min(v, getStopBeforeSpeed(
            std::max(distanceOnLaneLink - distanceToLaneLinkStart
                     - vehicleInfo.yieldDistance, 0.0),
            interval));
        setBlocker(cross->getFoeVehicle(laneLink));
        break;
    }
    return v;
}



void Vehicle::finishChanging() {
    laneChange->finishChanging();
    setEnd(true);
}

void Vehicle::setLane(Lane *nextLane) {
    controllerInfo.drivable = nextLane;
}

Drivable *Vehicle::getCurDrivable() const {
    return controllerInfo.drivable;
}

void Vehicle::receiveSignal(Vehicle *sender) {
    if (laneChange->changing) return;
    auto signal_recv = laneChange->signalRecv;
    auto signal_send = laneChange->signalSend;
    const int curPriority = signal_recv ? signal_recv->source->getPriority() : -1;
    const int newPriority = sender->getPriority();
    if ((!signal_recv || curPriority < newPriority) &&
        (!signal_send || priority < newPriority)) {
        laneChange->signalRecv = sender->laneChange->signalSend;
    }
}

std::list<Vehicle *>::iterator Vehicle::getListIterator() {
    assert(getCurDrivable()->isLane());
    Segment *seg = static_cast<Lane *>(getCurDrivable())->getSegment(getSegmentIndex());
    return seg->findVehicle(this);
}

void Vehicle::abortLaneChange() {
    assert(laneChangeInfo.partner);
    setEnd(true);
    laneChange->abortChanging();
}

// =====================================================================
// Routing helpers
// =====================================================================

Road *Vehicle::getFirstRoad() {
    return controllerInfo.router.getFirstRoad();
}

void Vehicle::setFirstDrivable() {
    controllerInfo.drivable = controllerInfo.router.getFirstDrivable();
}

void Vehicle::updateRoute() {
    routeValid = controllerInfo.router.updateShortestPath();
}

bool Vehicle::setRoute(const std::vector<Road *> &anchor) {
    return controllerInfo.router.setRoute(anchor);
}

std::map<std::string, std::string> Vehicle::getInfo() const {
    std::map<std::string, std::string> info;
    info["running"] = std::to_string(isRunning());
    if (!isRunning()) return info;

    info["distance"] = std::to_string(getDistance());
    info["speed"] = std::to_string(getSpeed());
    const auto &drivable = getCurDrivable();
    if (drivable == nullptr) return info;
    info["drivable"] = drivable->getId();
    const auto &road = drivable->isLane() ? getCurLane()->getBelongRoad() : nullptr;
    if (road) {
        info["road"] = road->getId();
        info["intersection"] = road->getEndIntersection().getId();
    }

    std::string route;
    for (const auto &r : controllerInfo.router.getFollowingRoads()) {
        route += r->getId() + " ";
    }
    info["route"] = route;
    return info;
}

}  // namespace CityFlow
