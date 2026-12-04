#include "vehicle/lanechange.h"
#include "engine/engine.h"

#include <cassert>
#include <limits>
#include <memory>

namespace CityFlow {

namespace {

    constexpr double kMinRestDistance = 30.0;

    constexpr double kNoYieldSpeed = 100.0;
} 


LaneChange::LaneChange(Vehicle *vehicle, const LaneChange &other)
    : lastDir(other.lastDir),
      signalRecv(other.signalRecv),
      vehicle(vehicle),
      targetLeader(other.targetLeader),    
      targetFollower(other.targetFollower), 
      leaderGap(other.leaderGap),
      followerGap(other.followerGap),
      waitingTime(other.waitingTime),
      changing(other.changing),
      finished(other.finished),          
      lastChangeTime(other.lastChangeTime) {
    if (other.signalSend) {
        signalSend = std::make_shared<Signal>(*other.signalSend);
        signalSend->source = vehicle;
    }
}

Lane *LaneChange::getTarget() const {
    assert(vehicle->getCurDrivable()->isLane());
    return signalSend ? signalSend->target : static_cast<Lane *>(vehicle->getCurDrivable());
}

bool LaneChange::planChange() const {
    return changing || (signalSend && signalSend->target &&
                        signalSend->target != vehicle->getCurDrivable());
}

void LaneChange::updateLeaderAndFollower() {
    targetLeader = targetFollower = nullptr;
    leaderGap = followerGap = std::numeric_limits<double>::max();


    if (!signalSend || !signalSend->target) return;

    Lane *target = signalSend->target;
    
    targetLeader = target->getVehicleAfterDistance(vehicle->getDistance(), vehicle->getSegmentIndex());

    Lane *curLane = dynamic_cast<Lane *>(vehicle->getCurDrivable());
    if (!curLane) return; // inside a junction the gaps are undefined (upstream: UB)

    if (!targetLeader) {

        const double rest = curLane->getLength() - vehicle->getDistance();
        leaderGap = rest; // fallback: gap to the end of the lane
        double bestGap = std::numeric_limits<double>::max();
        for (LaneLink *lanelink : target->getLaneLinks()) {
            Vehicle *leader = lanelink->getLastVehicle();
            if (!leader) continue;
            const double gap = leader->getDistance() + rest;
            if (gap >= bestGap) continue;
            bestGap = gap;
            if (bestGap < leader->getLen()) { 
                targetLeader = leader;
                leaderGap = rest - (leader->getLen() - bestGap);
            }
        }
    } else {
        leaderGap = targetLeader->getDistance() - vehicle->getDistance() - targetLeader->getLen();
    }

    targetFollower = target->getVehicleBeforeDistance(vehicle->getDistance(), vehicle->getSegmentIndex());
    followerGap = targetFollower
                      ? vehicle->getDistance() - targetFollower->getDistance() - vehicle->getLen()
                      : std::numeric_limits<double>::max();
}

double LaneChange::gapBefore() const { return followerGap; }

double LaneChange::gapAfter() const { return leaderGap; }

void LaneChange::insertShadow(Vehicle *shadow) {
    assert(!changing);
    assert(signalSend && signalSend->target); // shadows are only inserted with an accepted plan
    assert(vehicle->getOffset() == 0);
    assert(vehicle->getCurDrivable()->isLane());

    changing = true;
    waitingTime = 0;

    Lane *targetLane = signalSend->target;
    auto targetSeg = targetLane->getSegment(vehicle->getSegmentIndex());
    auto followerItr = vehicle->getListIterator();
    followerItr++;


    shadow->setParent(vehicle);
    vehicle->setShadow(shadow);
    shadow->controllerInfo.blocker = nullptr;
    shadow->controllerInfo.drivable = targetLane;
    shadow->controllerInfo.router.update();


    auto targetFollowerItr = targetFollower ? targetFollower->getListIterator()
                                            : targetLane->getVehicles().end();
    auto newItr = targetLane->getVehicles().insert(targetFollowerItr, shadow);
    targetSeg->insertVehicle(newItr);

    shadow->updateLeaderAndGap(targetLeader);
    if (targetFollower) targetFollower->updateLeaderAndGap(shadow);
}

int LaneChange::getDirection() {
    if (!vehicle->getCurDrivable()->isLane()) return 0;
    if (!signalSend || !signalSend->target) return 0;
    Lane *curLane = static_cast<Lane *>(vehicle->getCurDrivable());
    if (signalSend->target == curLane->getOuterLane()) return 1;
    if (signalSend->target == curLane->getInnerLane()) return -1;
    return 0;
}

void LaneChange::finishChanging() {
    changing = false;
    finished = true;
    lastChangeTime = vehicle->engine->getCurrentTime();
    Vehicle *partner = vehicle->getPartner();

    if (!partner->isReal()) partner->setId(vehicle->getId());
    partner->laneChangeInfo.partnerType = 0;
    partner->laneChangeInfo.offset = 0;
    partner->laneChangeInfo.partner = nullptr;
    vehicle->laneChangeInfo.partner = nullptr;
    clearSignal();
}

void LaneChange::clearSignal() {
    targetLeader = targetFollower = nullptr;

    if (signalSend) lastDir = signalSend->direction;
    else lastDir = 0;
    if (changing) return; // keep the signal alive
    signalSend = nullptr;
    signalRecv = nullptr;
}

void LaneChange::abortChanging() {
    Vehicle *partner = vehicle->getPartner();
    assert(partner);
    partner->laneChange->changing = false;
    partner->laneChangeInfo.partnerType = 0;
    partner->laneChangeInfo.offset = 0;
    partner->laneChangeInfo.partner = nullptr;
    clearSignal();
}


void SimpleLaneChange::makeSignal(double interval) {

    if (changing) return;
    if (vehicle->engine->getCurrentTime() - lastChangeTime < coolingTime) return;


    signalSend = std::make_shared<Signal>();
    signalSend->source = vehicle;

    if (!vehicle->getCurDrivable()->isLane()) return; // no lane changes
    Lane *curLane = static_cast<Lane *>(vehicle->getCurDrivable());

    // Only consider a change inside the comfort band
    const double curEst = vehicle->getGap(); 
    const double expectedGap = 2 * vehicle->getLen() + 4 * interval * vehicle->getMaxSpeed();
    if (curEst > expectedGap || curEst < 1.5 * vehicle->getLen()) return;

    // No fresh starts right before the end of the road.
    if (curLane->getLength() - vehicle->getDistance() < kMinRestDistance) return;

    // Discretionary change: a neighbour lane is attractive if its estimated gap
    // beats the current one by at least one vehicle length. The inner lane wins
    const Router &router = vehicle->controllerInfo.router;
    const bool onLastRoad = router.onLastRoad();
    const double benefit = curEst + vehicle->getLen();
    double outerEst = 0.0;

    if (curLane->getLaneIndex() < static_cast<int>(curLane->getBelongRoad()->getLanes().size()) - 1) {
        Lane *outer = curLane->getOuterLane();
        if (onLastRoad || router.getNextDrivable(outer)) {
            outerEst = estimateGap(outer);
            if (outerEst > benefit) signalSend->target = outer;
        }
    }
    if (curLane->getLaneIndex() > 0) {
        Lane *inner = curLane->getInnerLane();
        if (onLastRoad || router.getNextDrivable(inner)) {
            const double innerEst = estimateGap(inner);
            if (innerEst > benefit && innerEst > outerEst) signalSend->target = inner;
        }
    }
    signalSend->urgency = 1; // set unconditionally in the lane branch, as upstream
    // NOTE: upstream ended with a call to the empty base LaneChange::makeSignal();
    // removed as dead code.
}

double SimpleLaneChange::yieldSpeed(double interval) {
    // Statistics: time spent while one of our own changes is planned/pending.
    if (planChange()) waitingTime += interval;

    if (!signalRecv) return kNoYieldSpeed;

    Vehicle *source = signalRecv->source;
    if (vehicle == source->getTargetLeader()) return kNoYieldSpeed;

    const double gap = source->laneChange->gapBefore() - source->laneChange->safeGapBefore();
    const double v = vehicle->getNoCollisionSpeed(source->getSpeed(), source->getMaxNegAcc(),
                                                  vehicle->getSpeed(), vehicle->getMaxNegAcc(),
                                                  gap, interval, 0.0);

    if (v < 0) return kNoYieldSpeed;
    return v;
}

void SimpleLaneChange::sendSignal() {
    if (targetLeader) targetLeader->receiveSignal(vehicle);
    if (targetFollower) targetFollower->receiveSignal(vehicle);
}

double SimpleLaneChange::safeGapBefore() const {
    return targetFollower ? targetFollower->getMinBrakeDistance() : 0.0;
}

double SimpleLaneChange::safeGapAfter() const { return vehicle->getMinBrakeDistance(); }

double SimpleLaneChange::estimateGap(const Lane *lane) const {

    Vehicle *leader = lane->getVehicleAfterDistance(vehicle->getDistance(), vehicle->getSegmentIndex());
    if (!leader) return lane->getLength() - vehicle->getDistance();
    return leader->getDistance() - vehicle->getDistance() - leader->getLen();
}

} 
