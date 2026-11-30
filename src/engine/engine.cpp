#include "engine/engine.h"
#include "utility/utility.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>
#include <memory>
#include <functional>
#include <map>
#include <mutex>
#include <vector>
#include <string>
#include <cstdio>
#include <unordered_map>

#include <ctime>

namespace CityFlow {

    // ==================================================================
    //  File-local RAII stream guards
    // ==================================================================
    namespace {

        class SafeStreamWrite {
            std::ofstream              &stream;
            std::lock_guard<std::mutex> guard;
            bool                        valid;
        public:
            SafeStreamWrite(std::ofstream &s, std::mutex &m)
                : stream(s), guard(m), valid(s.is_open() && s.good()) {}
            SafeStreamWrite(const SafeStreamWrite &)            = delete;
            SafeStreamWrite &operator=(const SafeStreamWrite &) = delete;
            explicit operator bool() const { return valid; }
            std::ofstream &operator*()  { return stream; }
            std::ofstream *operator->() { return &stream; }
        };

        class SafeCerrWrite {
            std::lock_guard<std::mutex> guard;
        public:
            explicit SafeCerrWrite(std::mutex &m) : guard(m) {}
            ~SafeCerrWrite() { std::cerr.flush(); }
            SafeCerrWrite(const SafeCerrWrite &)            = delete;
            SafeCerrWrite &operator=(const SafeCerrWrite &) = delete;
            std::ostream &get() { return std::cerr; }
        };

        inline double gapCost(const Drivable *drivable) {
            constexpr double kBase     = 1.0;
            constexpr double kPerVeh   = 1.0;
            constexpr double kLaneHist = 0.5;
            double cost = kBase + kPerVeh * static_cast<double>(drivable->getVehicleCount());
            if (drivable->isLane()) cost += kLaneHist;
            return cost;
        }

        // [NARROW-TRIGGER] Single predicate that decides whether a vehicle
        // may move right now.  All of handleWaiting / planRoute / the
        // lane-change schedule use it, so "when is a vehicle allowed to
        // move?" has exactly one answer.
        inline bool canEnterNextDrivable(Vehicle *vehicle) {
            if (!vehicle) return false;
            Drivable *next = vehicle->getNextDrivable();
            if (!next) return true;                       // end of route
            if (!next->isLaneLink()) return true;         // onto a normal lane
            return static_cast<LaneLink *>(next)->isAvailable();
        }

        // [NARROW-TRIGGER] Single predicate that decides whether a vehicle
        // is eligible for lane-change planning.  Same story as above.
        inline bool laneChangeEligible(const Vehicle *vehicle) {
            if (!vehicle || !vehicle->isRunning() || !vehicle->isReal())
                return false;
            const Drivable *d = vehicle->getCurDrivable();
            return d && d->isLane();
        }

    } // anonymous namespace


    // ==================================================================
    //  [NARROW-TRIGGER] LogSink — one owner for the replay stream + paths.
    //  Every open/close/write goes through here, so changing "how logs are
    //  written" touches exactly this struct.
    // ==================================================================
    struct Engine::LogSink {
        std::ofstream     out;
        std::string       replayPath;
        std::string       roadnetPath;
        mutable std::mutex mtx;

        bool open(const std::string &path) {
            std::lock_guard<std::mutex> g(mtx);
            if (out.is_open()) out.close();
            out.open(path);
            if (!out.is_open()) { replayPath.clear(); return false; }
            replayPath = path;
            return true;
        }

        void close() {
            std::lock_guard<std::mutex> g(mtx);
            if (out.is_open()) { out.flush(); out.close(); }
        }

        bool isWritable() const {
            std::lock_guard<std::mutex> g(mtx);
            return out.is_open() && out.good();
        }

        bool write(const std::string &payload) {
            SafeStreamWrite w(out, mtx);
            if (!w) return false;
            *w << payload << std::endl;
            return true;
        }

        void recordRoadnetPath(const std::string &p) {
            std::lock_guard<std::mutex> g(mtx);
            roadnetPath = p;
        }
    };


    // ==================================================================
    //  [NARROW-TRIGGER] GapScheduler — one owner for the step-cost queue.
    //  Changing the cost model, the comparator, or the shutdown protocol
    //  touches only this struct.
    // ==================================================================
    struct Engine::GapScheduler {
        mutable std::mutex           mtx;
        std::condition_variable      cv;
        std::priority_queue<GapTask> queue;
        std::atomic<uint64_t>        seq{0};
        std::atomic<size_t>          pending{0};
        std::atomic<bool>            shutdown{false};

        void enqueue(Drivable *d, double cost) {
            if (!d) return;
            GapTask t{d, cost, seq.fetch_add(1, std::memory_order_relaxed)};
            {
                std::lock_guard<std::mutex> g(mtx);
                queue.push(std::move(t));
                pending.fetch_add(1, std::memory_order_relaxed);
            }
            cv.notify_one();
        }

        // Drain everything currently queued.  Never blocks forever: the
        // step barriers guarantee no new task belongs to the current step.
        template <class Fn>
        void drain(Fn &&run) {
            for (;;) {
                GapTask t;
                {
                    std::lock_guard<std::mutex> g(mtx);
                    if (queue.empty()) return;
                    t = queue.top();
                    queue.pop();
                    pending.fetch_sub(1, std::memory_order_relaxed);
                }
                run(t);
            }
        }

        void clear() {
            std::lock_guard<std::mutex> g(mtx);
            std::priority_queue<GapTask> empty;
            queue.swap(empty);
            pending.store(0, std::memory_order_relaxed);
        }

        void requestShutdown() {
            { std::lock_guard<std::mutex> g(mtx); shutdown.store(true, std::memory_order_relaxed); }
            cv.notify_all();
        }

        size_t size() const { return pending.load(std::memory_order_relaxed); }
    };


    // ==================================================================
    //  Construction / destruction
    // ==================================================================
    Engine::Engine(const std::string &configFile, int threadNum)
        : threadNum(threadNum), startBarrier(threadNum + 1), endBarrier(threadNum + 1),
          logSink(std::make_unique<LogSink>()),
          gapScheduler(std::make_unique<GapScheduler>()) {

        for (int i = 0; i < threadNum; i++) {
            threadVehiclePool.emplace_back();
            threadRoadPool.emplace_back();
            threadIntersectionPool.emplace_back();
            threadDrivablePool.emplace_back();
        }

        if (!loadConfig(configFile))
            error("load config failed!");

        for (int i = 0; i < threadNum; i++) {
            threadPool.emplace_back(&Engine::threadController, this,
                                    std::ref(threadVehiclePool[i]),
                                    std::ref(threadRoadPool[i]),
                                    std::ref(threadIntersectionPool[i]),
                                    std::ref(threadDrivablePool[i]));
        }

        // [NARROW-TRIGGER] Handler registration is one call per kind.
        // Adding a new kind is one line here + (optionally) one setter.
        registerLogRemovalHandler("console", [this]() {
            std::lock_guard<std::mutex> g(cerrMutex); warnings = false;
        });
        registerLogRemovalHandler("steplog", [this]() {
            std::lock_guard<std::mutex> g(logMutex); stepLog.clear();
        });
        registerLogRemovalHandler("replay", [this]() {
            if (logSink) {
                logSink->close();
                std::lock_guard<std::mutex> g(logSink->mtx);
                if (!logSink->replayPath.empty()) {
                    std::remove(logSink->replayPath.c_str());
                    logSink->replayPath.clear();
                }
            }
        });
        registerLogRemovalHandler("roadnet", [this]() {
            if (!logSink) return;
            std::lock_guard<std::mutex> g(logSink->mtx);
            if (!logSink->roadnetPath.empty()) {
                std::remove(logSink->roadnetPath.c_str());
                logSink->roadnetPath.clear();
            }
        });
    }

    Engine::~Engine() {
        finished = true;
        if (gapScheduler) gapScheduler->requestShutdown();

        for (int i = 0; i < (laneChange ? 9 : 6); ++i) {
            startBarrier.wait();
            endBarrier.wait();
        }
        for (auto &t : threadPool) t.join();
        for (auto &vp : vehiclePool) delete vp.second.first;

        if (logSink) logSink->close();
    }

    // ==================================================================
    //  Safe logging
    // ==================================================================
    void Engine::error(const std::string &msg) {
        SafeCerrWrite w(cerrMutex);
        w.get() << "[error] " << msg << "\n";
    }

    void Engine::warn(const std::string &msg) {
        SafeCerrWrite w(cerrMutex);
        if (!warnings) return;
        w.get() << "[warning] " << msg << "\n";
    }

    void Engine::safeLog(const std::string &line) {
        if (logSink) logSink->write(line);
    }

    // ==================================================================
    //  Log-removal registry
    // ==================================================================
    void Engine::registerLogRemovalHandler(const std::string &kind, LogRemovalHandler h) {
        if (!h) return;
        std::lock_guard<std::mutex> g(logRemovalMutex);
        logRemovalHandlers[kind].push_back(std::move(h));
    }

    void Engine::removeLogs() {
        std::map<std::string, std::vector<LogRemovalHandler>> snap;
        { std::lock_guard<std::mutex> g(logRemovalMutex); snap = logRemovalHandlers; }
        for (auto &kv : snap) for (auto &h : kv.second) invokeSafely(kv.first, h);
    }

    void Engine::removeLogs(const std::string &kind) {
        std::vector<LogRemovalHandler> hs;
        {
            std::lock_guard<std::mutex> g(logRemovalMutex);
            auto it = logRemovalHandlers.find(kind);
            if (it == logRemovalHandlers.end()) return;
            hs = it->second;
        }
        for (auto &h : hs) invokeSafely(kind, h);
    }

    std::vector<std::string> Engine::getLogKinds() const {
        std::lock_guard<std::mutex> g(logRemovalMutex);
        std::vector<std::string> out;
        out.reserve(logRemovalHandlers.size());
        for (auto &kv : logRemovalHandlers) out.push_back(kv.first);
        return out;
    }

    void Engine::invokeSafely(const std::string &kind, const LogRemovalHandler &h) {
        try { h(); }
        catch (const std::exception &e) { error("log-removal handler '" + kind + "' threw: " + e.what()); }
        catch (...) { error("log-removal handler '" + kind + "' threw unknown exception"); }
    }

    // ==================================================================
    //  Step-cost gap queue — thin forwarding to GapScheduler
    // ==================================================================
    void Engine::enqueueGapTask(Drivable *d, double cost) {
        if (gapScheduler) gapScheduler->enqueue(d, cost);
    }

    void Engine::drainGapQueue() {
        if (!gapScheduler) return;
        gapScheduler->drain([this](const GapTask &t){ runGapTask(t); });
    }

    size_t Engine::pendingGapTasks() const {
        return gapScheduler ? gapScheduler->size() : 0;
    }

    void Engine::runGapTask(const GapTask &task) {
        Drivable *d = task.drivable;
        if (!d) return;
        Vehicle *leader = nullptr;
        for (Vehicle *v : d->getVehicles()) { v->updateLeaderAndGap(leader); leader = v; }
        if (d->isLane()) static_cast<Lane *>(d)->updateHistory();
    }

    // ==================================================================
    //  Configuration loading
    // ==================================================================
    bool Engine::loadConfig(const std::string &configFile) {
        rapidjson::Document doc;
        if (!readJsonFromFile(configFile, doc)) { error("cannot open config file: " + configFile); return false; }
        if (!doc.IsObject()) { error("wrong format of config file: " + configFile); return false; }

        try {
            interval       = getJsonMember<double>("interval", doc);
            warnings       = getJsonMember<bool>("warnings", doc, false);
            rlTrafficLight = getJsonMember<bool>("rlTrafficLight", doc);
            laneChange     = getJsonMember<bool>("laneChange", doc, false);
            seed           = getJsonMember<int>("seed", doc);
            rnd.seed(seed);
            dir            = getJsonMember<const char *>("dir", doc);

            const std::string roadnetFile = getJsonMember<const char *>("roadnetFile", doc);
            const std::string flowFile    = getJsonMember<const char *>("flowFile", doc);

            if (!loadRoadNet(dir + roadnetFile)) { error("loading roadnet file error: " + dir + roadnetFile); return false; }
            if (!loadFlow(dir + flowFile))       { error("loading flow file error: " + dir + flowFile);       return false; }

            if (warnings) validateRoadnet();

            saveReplayInConfig = saveReplay = getJsonMember<bool>("saveReplay", doc);
            if (saveReplay) {
                const std::string roadnetLogFile = getJsonMember<const char *>("roadnetLogFile", doc);
                const std::string replayLogFile  = getJsonMember<const char *>("replayLogFile", doc);
                setLogFile(dir + roadnetLogFile, dir + replayLogFile);
            }
        } catch (const JsonFormatError &e) { error(e.what()); return false; }

        { std::lock_guard<std::mutex> g(logMutex); stepLog.clear(); }
        return true;
    }

    // [NARROW-TRIGGER] One place for all roadnet validation.  Each fix is
    // a named helper below; validateRoadnet only orchestrates them.
    bool Engine::validateRoadnet() {
        bool ok = true;
        ok &= checkDrivableLengths();
        ok &= checkDrivableSpeeds();
        ok &= checkLaneLinks();
        ok &= checkIntersectionLinkCounts();
        return ok;
    }

    bool Engine::checkDrivableLengths() {
        bool ok = true;
        if (interval < 0.2 || interval > 1.5)
            warn("Deprecated time interval, recommended interval between 0.2 and 1.5");
        for (Lane *lane : roadnet.getLanes()) {
            if (lane->getLength() < 50) {
                warn("Deprecated road length, recommended road length at least 50 meters");
                ok = false;
            }
        }
        return ok;
    }

    bool Engine::checkDrivableSpeeds() {
        bool ok = true;
        for (Lane *lane : roadnet.getLanes()) {
            if (lane->getMaxSpeed() > 30) {
                warn("Deprecated road max speed, recommended max speed at most 30 meters/s");
                ok = false;
            }
        }
        return ok;
    }

    bool Engine::checkLaneLinks() {
        bool ok = true;
        for (Lane *lane : roadnet.getLanes()) {
            const Intersection *end = lane->getEndIntersection();
            if (!end || end->isVirtualIntersection()) continue;
            const auto &links = lane->getLaneLinks();
            if (links.empty()) {
                warn("lane " + lane->getId() + " has no outgoing laneLink at intersection " +
                     end->getId() + " (dead-end turn)");
                ok = false;
                continue;
            }
            for (LaneLink *ll : links) {
                if (!ll->getEndLane()) {
                    warn("laneLink from " + lane->getId() + " has no end lane");
                    ok = false;
                }
                if (ll->getLength() <= 0.0) {
                    warn("laneLink " + lane->getId() + " -> " + ll->getEndLane()->getId() +
                         " has non-positive length");
                    ok = false;
                }
            }
        }
        return ok;
    }

    bool Engine::checkIntersectionLinkCounts() {
        bool ok = true;
        for (Intersection &i : roadnet.getIntersections()) {
            if (i.isVirtualIntersection()) continue;
            if (i.getLaneLinks().empty()) {
                warn("intersection " + i.getId() + " has no laneLinks (all traffic will stall)");
                ok = false;
            }
        }
        return ok;
    }

    bool Engine::loadRoadNet(const std::string &jsonFile) {
        bool ans = roadnet.loadFromJson(jsonFile);

        int cnt = 0;
        for (Road &r : roadnet.getRoads()) { threadRoadPool[cnt].push_back(&r); cnt = (cnt + 1) % threadNum; }

        std::unordered_map<const Intersection *, int> interThread;
        cnt = 0;
        for (Intersection &i : roadnet.getIntersections()) {
            int idx = cnt++ % threadNum;
            threadIntersectionPool[idx].push_back(&i);
            interThread[&i] = idx;
        }

        cnt = 0;
        for (Drivable *d : roadnet.getDrivables()) {
            int idx;
            if (d->isLaneLink()) {
                LaneLink *ll = static_cast<LaneLink *>(d);
                auto it = interThread.find(ll->getStartLane()->getEndIntersection());
                idx = (it != interThread.end()) ? it->second : (cnt % threadNum);
            } else {
                idx = cnt % threadNum;
            }
            threadDrivablePool[idx].push_back(d);
            cnt++;
        }

        jsonRoot.SetObject();
        jsonRoot.AddMember("static", roadnet.convertToJson(jsonRoot.GetAllocator()), jsonRoot.GetAllocator());
        return ans;
    }

    bool Engine::loadFlow(const std::string &jsonFilename) {
        rapidjson::Document root;
        if (!readJsonFromFile(jsonFilename, root)) { error("cannot open flow file: " + jsonFilename); return false; }

        std::list<std::string> path;
        try {
            if (!root.IsArray()) throw JsonTypeError("flow file", "array");
            for (rapidjson::SizeType i = 0; i < root.Size(); i++) {
                path.emplace_back("flow[" + std::to_string(i) + "]");
                rapidjson::Value &flow = root[i];

                std::vector<Road *> roads;
                const auto &routes = getJsonMemberArray("route", flow);
                roads.reserve(routes.Size());
                for (auto &route : routes.GetArray()) {
                    path.emplace_back("route[" + std::to_string(roads.size()) + "]");
                    if (!route.IsString()) throw JsonTypeError("route", "string");
                    auto road = roadnet.getRoadById(route.GetString());
                    if (!road) throw JsonFormatError("No such road: " + std::string(route.GetString()));
                    roads.push_back(road);
                    path.pop_back();
                }
                auto route = std::make_shared<const Route>(roads);

                VehicleInfo vi;
                const auto &v = getJsonMemberObject("vehicle", flow);
                vi.len         = getJsonMember<double>("length",       v);
                vi.width       = getJsonMember<double>("width",        v);
                vi.maxPosAcc   = getJsonMember<double>("maxPosAcc",    v);
                vi.maxNegAcc   = getJsonMember<double>("maxNegAcc",    v);
                vi.usualPosAcc = getJsonMember<double>("usualPosAcc",  v);
                vi.usualNegAcc = getJsonMember<double>("usualNegAcc",  v);
                vi.minGap      = getJsonMember<double>("minGap",       v);
                vi.maxSpeed    = getJsonMember<double>("maxSpeed",     v);
                vi.headwayTime = getJsonMember<double>("headwayTime",  v);
                vi.route       = route;

                int startTime = getJsonMember<int>("startTime", flow, 0);
                int endTime   = getJsonMember<int>("endTime",   flow, -1);

                Flow nf(vi, getJsonMember<double>("interval", flow), this, startTime, endTime,
                        "flow_" + std::to_string(i));
                flows.push_back(nf);
                path.pop_back();
            }
            assert(path.empty());
        } catch (const JsonFormatError &e) {
            std::string joined;
            for (auto &n : path) joined += "/" + n;
            error("Error occurred when reading flow file " + joined + " " + e.what());
            return false;
        }
        return true;
    }

    // ==================================================================
    //  Vehicle control
    // ==================================================================
    void Engine::vehicleControl(Vehicle &vehicle,
                                std::vector<std::pair<Vehicle *, double>> &buffer) {
        double nextSpeed;
        if (vehicle.hasSetSpeed()) nextSpeed = vehicle.getBufferSpeed();
        else                       nextSpeed = vehicle.getNextSpeed(interval).speed;

        if (laneChange) {
            Vehicle *partner = vehicle.getPartner();
            if (partner && !partner->hasSetSpeed()) {
                nextSpeed = min2double(nextSpeed, partner->getNextSpeed(interval).speed);
                partner->setSpeed(nextSpeed);
                if (partner->hasSetEnd()) vehicle.setEnd(true);
            }
        }
        if (vehicle.getPartner()) assert(vehicle.getDistance() == vehicle.getPartner()->getDistance());

        double deltaDis, speed = vehicle.getSpeed();
        if (nextSpeed < 0) { deltaDis = 0.5 * speed * speed / vehicle.getMaxNegAcc(); nextSpeed = 0; }
        else                 deltaDis = (speed + nextSpeed) * interval / 2;

        vehicle.setSpeed(nextSpeed);
        vehicle.setDeltaDistance(deltaDis);

        if (laneChange) {
            if (!vehicle.isReal() && vehicle.getChangedDrivable() != nullptr) vehicle.abortLaneChange();
            if (vehicle.isChanging()) {
                assert(vehicle.isReal());
                int dir = vehicle.getLaneChangeDirection();
                double off = fabs(vehicle.getOffset() + max2double(0.2 * nextSpeed, 1) * interval * dir);
                off = min2double(off, vehicle.getMaxOffset());
                vehicle.setOffset(off * dir);
                if (off >= vehicle.getMaxOffset()) {
                    std::lock_guard<std::mutex> g(lock);
                    vehicleMap.erase(vehicle.getPartner()->getId());
                    vehicleMap[vehicle.getId()] = vehicle.getPartner();
                    vehicle.finishChanging();
                }
            }
        }

        if (!vehicle.hasSetEnd() && vehicle.hasSetDrivable())
            buffer.emplace_back(&vehicle, vehicle.getBufferDis());
    }

    // ==================================================================
    //  Worker thread entry
    // ==================================================================
    void Engine::threadController(std::set<Vehicle *> &vehicles,
                                  std::vector<Road *> &roads,
                                  std::vector<Intersection *> &intersections,
                                  std::vector<Drivable *> &drivables) {
        while (!finished) {
            threadPlanRoute(roads);
            if (laneChange) {
                threadInitSegments(roads);
                threadPlanLaneChange(vehicles);
                threadUpdateLeaderAndGap(drivables);
            }
            threadNotifyCross(intersections);
            threadGetAction(vehicles);
            threadUpdateLocation(drivables);
            threadUpdateAction(vehicles);
            threadUpdateLeaderAndGap(drivables);
        }
    }

    void Engine::threadPlanRoute(const std::vector<Road *> &roads) {
        startBarrier.wait();
        for (auto &r : roads)
            for (auto &v : r->getPlanRouteBuffer())
                v->updateRoute();
        endBarrier.wait();
    }

    // [NARROW-TRIGGER] Vehicle retirement logic lives in one helper.
    // threadUpdateLocation and reset() and planRoute all call it.
    void Engine::retireVehicle(Vehicle *vehicle) {
        std::lock_guard<std::mutex> g(lock);
        vehicleRemoveBuffer.insert(vehicle);
        if (!vehicle->getLaneChange()->hasFinished()) {
            vehicleMap.erase(vehicle->getId());
            finishedVehicleCnt += 1;
            cumulativeTravelTime += getCurrentTime() - vehicle->getEnterTime();
        }
        auto iter = vehiclePool.find(vehicle->getPriority());
        if (iter != vehiclePool.end()) {
            threadVehiclePool[iter->second.second].erase(vehicle);
            vehiclePool.erase(iter);
        }
        activeVehicleCount--;
        delete vehicle;
    }

    void Engine::threadUpdateLocation(const std::vector<Drivable *> &drivables) {
        startBarrier.wait();
        for (Drivable *d : drivables) {
            auto &vehicles  = d->getVehicles();
            auto it         = vehicles.begin();
            while (it != vehicles.end()) {
                Vehicle *v = *it;
                if (v->getChangedDrivable() != nullptr || v->hasSetEnd()) it = vehicles.erase(it);
                else                                                       ++it;
                if (v->hasSetEnd()) retireVehicle(v);
            }
        }
        endBarrier.wait();
    }

    void Engine::threadNotifyCross(const std::vector<Intersection *> &intersections) {
        startBarrier.wait();
        for (Intersection *i : intersections) {
            if (i->isVirtualIntersection()) continue;
            for (Cross &c : i->getCrosses()) c.clearNotify();
        }
        for (Intersection *i : intersections) {
            if (i->isVirtualIntersection()) continue;
            for (LaneLink *ll : i->getLaneLinks()) notifyCrossOnLink(ll);
        }
        endBarrier.wait();
    }

    // [NARROW-TRIGGER] The body of notify-cross for one LaneLink is its own
    // function; changing the notification rule touches only this helper.
    void Engine::notifyCrossOnLink(LaneLink *laneLink) {
        const auto &crosses = laneLink->getCrosses();
        auto rIter = crosses.rbegin();

        Vehicle *v = laneLink->getEndLane()->getLastVehicle();
        if (v && static_cast<LaneLink *>(v->getPrevDrivable()) == laneLink) {
            double vehDist = v->getDistance() - v->getLen();
            while (rIter != crosses.rend()) {
                double crossDist = laneLink->getLength() - (*rIter)->getDistanceByLane(laneLink);
                if (crossDist + vehDist < (*rIter)->getLeaveDistance()) {
                    (*rIter)->notify(laneLink, v, -(v->getDistance() + crossDist));
                    ++rIter;
                } else break;
            }
        }

        for (Vehicle *lv : laneLink->getVehicles()) {
            double vehDist = lv->getDistance();
            while (rIter != crosses.rend()) {
                double crossDist = (*rIter)->getDistanceByLane(laneLink);
                if (vehDist > crossDist) {
                    if (vehDist - crossDist - lv->getLen() <= (*rIter)->getLeaveDistance())
                        (*rIter)->notify(laneLink, lv, crossDist - vehDist);
                    else break;
                } else {
                    (*rIter)->notify(laneLink, lv, crossDist - vehDist);
                }
                ++rIter;
            }
        }

        v = laneLink->getStartLane()->getFirstVehicle();
        if (v && static_cast<LaneLink *>(v->getNextDrivable()) == laneLink && laneLink->isAvailable()) {
            double vehDist = laneLink->getStartLane()->getLength() - v->getDistance();
            while (rIter != crosses.rend()) {
                (*rIter)->notify(laneLink, v, vehDist + (*rIter)->getDistanceByLane(laneLink));
                ++rIter;
            }
        }
    }

    void Engine::threadPlanLaneChange(const std::set<Vehicle *> &vehicles) {
        startBarrier.wait();
        std::vector<Vehicle *> buf;
        for (auto v : vehicles) {
            if (!laneChangeEligible(v)) continue;       // single predicate
            v->makeLaneChangeSignal(interval);
            if (v->planLaneChange()) buf.emplace_back(v);
        }
        { std::lock_guard<std::mutex> g(lock); laneChangeNotifyBuffer.insert(laneChangeNotifyBuffer.end(), buf.begin(), buf.end()); }
        endBarrier.wait();
    }

    void Engine::threadInitSegments(const std::vector<Road *> &roads) {
        startBarrier.wait();
        for (Road *r : roads) for (Lane &l : r->getLanes()) l.initSegments();
        endBarrier.wait();
    }

    void Engine::threadGetAction(std::set<Vehicle *> &vehicles) {
        startBarrier.wait();
        std::vector<std::pair<Vehicle *, double>> buf;
        for (auto v : vehicles) if (v->isRunning()) vehicleControl(*v, buf);
        { std::lock_guard<std::mutex> g(lock); pushBuffer.insert(pushBuffer.end(), buf.begin(), buf.end()); }
        endBarrier.wait();
    }

    void Engine::threadUpdateAction(std::set<Vehicle *> &vehicles) {
        startBarrier.wait();
        for (auto v : vehicles) {
            if (!v->isRunning()) continue;
            if (vehicleRemoveBuffer.count(v->getBufferBlocker())) v->setBlocker(nullptr);
            v->update();
            v->clearSignal();
        }
        endBarrier.wait();
    }

    void Engine::threadUpdateLeaderAndGap(const std::vector<Drivable *> &drivables) {
        startBarrier.wait();
        for (Drivable *d : drivables) enqueueGapTask(d, gapCost(d));
        drainGapQueue();
        endBarrier.wait();
    }

    // ==================================================================
    //  Main-thread step orchestration
    // ==================================================================
    void Engine::planLaneChange()        { startBarrier.wait(); endBarrier.wait(); scheduleLaneChange(); }
    void Engine::getAction()             { startBarrier.wait(); endBarrier.wait(); }
    void Engine::updateLeaderAndGap()    { startBarrier.wait(); endBarrier.wait(); }
    void Engine::notifyCross()           { startBarrier.wait(); endBarrier.wait(); }
    void Engine::initSegments()          { startBarrier.wait(); endBarrier.wait(); }

    void Engine::planRoute() {
        startBarrier.wait();
        endBarrier.wait();
        for (auto &r : roadnet.getRoads()) {
            for (auto &v : r.getPlanRouteBuffer()) {
                if (v->isRouteValid()) {
                    v->setFirstDrivable();
                    v->getCurLane()->pushWaitingVehicle(v);
                } else {
                    Flow *f = v->getFlow();
                    if (f) f->setValid(false);
                    auto iter = vehiclePool.find(v->getPriority());
                    if (iter != vehiclePool.end()) {
                        threadVehiclePool[iter->second.second].erase(v);
                        vehiclePool.erase(iter);
                    }
                    delete v;
                }
            }
            r.clearPlanRouteBuffer();
        }
    }

    void Engine::updateLocation() {
        startBarrier.wait();
        endBarrier.wait();
        std::sort(pushBuffer.begin(), pushBuffer.end(), vehicleCmp);
        for (auto &vp : pushBuffer) {
            Vehicle *v = vp.first;
            Drivable *d = v->getChangedDrivable();
            if (!d) continue;
            d->pushVehicle(v);
            v->setEnterLaneLinkTime(d->isLaneLink() ? step : std::numeric_limits<int>::max());
        }
        pushBuffer.clear();
    }

    void Engine::updateAction() {
        startBarrier.wait();
        endBarrier.wait();
        vehicleRemoveBuffer.clear();
    }

    // [NARROW-TRIGGER] "When is a waiting vehicle released?" is one predicate.
    void Engine::handleWaiting() {
        for (Lane *lane : roadnet.getLanes()) {
            auto &buf = lane->getWaitingBuffer();
            if (buf.empty()) continue;
            auto &v = buf.front();
            if (!canEnterNextDrivable(v) || !lane->available(v)) continue;
            v->setRunning(true);
            activeVehicleCount += 1;
            Vehicle *tail = lane->getLastVehicle();
            lane->pushVehicle(v);
            v->updateLeaderAndGap(tail);
            buf.pop_front();
        }
    }

    void Engine::nextStep() {
        for (auto &f : flows) f.nextStep(interval);
        planRoute();
        handleWaiting();
        if (laneChange) { initSegments(); planLaneChange(); updateLeaderAndGap(); }
        notifyCross();
        getAction();
        updateLocation();
        updateAction();
        updateLeaderAndGap();
        if (!rlTrafficLight) for (auto &i : roadnet.getIntersections()) i.getTrafficLight().passTime(interval);
        if (saveReplayInConfig) updateLog();
        step += 1;
    }

    // ==================================================================
    //  Replay log — one formatter, one writer
    // ==================================================================
    void Engine::updateLog() {
        if (!logSink || !logSink->isWritable()) return;
        logSink->write(formatReplayLine());
    }

    std::string Engine::formatReplayLine() const {
        std::string out = formatVehiclesSection();
        out.append(";");
        out.append(formatRoadsSection());
        return out;
    }

    std::string Engine::formatVehiclesSection() const {
        std::string out;
        for (const Vehicle *v : getRunningVehicles()) {
            Point pos = v->getPoint();
            Point dir = v->getCurDrivable()->getDirectionByDistance(v->getDistance());
            out.append(double2string(pos.x)).append(" ")
               .append(double2string(pos.y)).append(" ")
               .append(double2string(atan2(dir.y, dir.x))).append(" ")
               .append(v->getId()).append(" ")
               .append(std::to_string(v->lastLaneChangeDirection())).append(" ")
               .append(double2string(v->getLen())).append(" ")
               .append(double2string(v->getWidth())).append(",");
        }
        return out;
    }

    std::string Engine::formatRoadsSection() const {
        std::string out;
        for (const Road &road : roadnet.getRoads()) {
            if (road.getEndIntersection().isVirtualIntersection()) continue;
            out.append(road.getId());
            for (const Lane &lane : road.getLanes()) {
                if (lane.getEndIntersection()->isImplicitIntersection()) { out.append(" i"); continue; }
                out.append(laneCanGo(lane) ? " g" : " r");
            }
            out.append(",");
        }
        return out;
    }

    // [NARROW-TRIGGER] "can this lane go?" is one predicate, used by the
    // replay formatter only.
    bool Engine::laneCanGo(const Lane &lane) const {
        const auto &links = lane.getLaneLinks();
        if (links.empty()) return false;                 // dead-end → red
        for (LaneLink *ll : links) if (!ll->isAvailable()) return false;
        return true;
    }

    // ==================================================================
    //  Vehicle spawn / query API
    // ==================================================================
    bool Engine::checkPriority(int priority) { return vehiclePool.find(priority) != vehiclePool.end(); }

    void Engine::pushVehicle(Vehicle *const vehicle, bool pushToDrivable) {
        size_t idx = rnd() % threadNum;
        vehiclePool.emplace(vehicle->getPriority(), std::make_pair(vehicle, idx));
        vehicleMap.emplace(vehicle->getId(), vehicle);
        threadVehiclePool[idx].insert(vehicle);
        if (pushToDrivable) static_cast<Lane *>(vehicle->getCurDrivable())->pushWaitingVehicle(vehicle);
    }

    size_t Engine::getVehicleCount() const { return activeVehicleCount; }

    std::vector<std::string> Engine::getVehicles(bool includeWaiting) const {
        std::vector<std::string> out;
        out.reserve(activeVehicleCount);
        for (const Vehicle *v : getRunningVehicles(includeWaiting)) out.emplace_back(v->getId());
        return out;
    }

    std::map<std::string, int> Engine::getLaneVehicleCount() const {
        std::map<std::string, int> out;
        for (const Lane *l : roadnet.getLanes()) out.emplace(l->getId(), l->getVehicleCount());
        return out;
    }

    std::map<std::string, int> Engine::getLaneWaitingVehicleCount() const {
        std::map<std::string, int> out;
        for (const Lane *l : roadnet.getLanes()) {
            int n = 0;
            for (Vehicle *v : l->getVehicles()) if (v->getSpeed() < 0.1) n += 1;
            out.emplace(l->getId(), n);
        }
        return out;
    }

    std::map<std::string, std::vector<std::string>> Engine::getLaneVehicles() {
        std::map<std::string, std::vector<std::string>> out;
        for (const Lane *l : roadnet.getLanes()) {
            std::vector<std::string> ids;
            for (Vehicle *v : l->getVehicles()) ids.push_back(v->getId());
            out.emplace(l->getId(), ids);
        }
        return out;
    }

    std::map<std::string, double> Engine::getVehicleSpeed() const {
        std::map<std::string, double> out;
        for (const Vehicle *v : getRunningVehicles()) out.emplace(v->getId(), v->getSpeed());
        return out;
    }

    std::map<std::string, double> Engine::getVehicleDistance() const {
        std::map<std::string, double> out;
        for (const Vehicle *v : getRunningVehicles()) out.emplace(v->getId(), v->getDistance());
        return out;
    }

    double Engine::getCurrentTime() const { return step * interval; }

    double Engine::getAverageTravelTime() const {
        double tt = cumulativeTravelTime;
        int    n  = finishedVehicleCnt;
        for (auto &vp : vehiclePool) { tt += getCurrentTime() - vp.second.first->getEnterTime(); n++; }
        return n == 0 ? 0 : tt / n;
    }

    void Engine::pushVehicle(const std::map<std::string, double> &info,
                             const std::vector<std::string> &roads) {
        VehicleInfo vi;
        auto read = [&](const char *k, double &dst) { auto it = info.find(k); if (it != info.end()) dst = it->second; };
        read("speed", vi.speed); read("length", vi.len); read("width", vi.width);
        read("maxPosAcc", vi.maxPosAcc); read("maxNegAcc", vi.maxNegAcc);
        read("usualPosAcc", vi.usualPosAcc); read("usualNegAcc", vi.usualNegAcc);
        read("minGap", vi.minGap); read("maxSpeed", vi.maxSpeed); read("headwayTime", vi.headwayTime);

        std::vector<Road *> rs;
        rs.reserve(roads.size());
        for (auto &r : roads) rs.emplace_back(roadnet.getRoadById(r));
        vi.route = std::make_shared<const Route>(rs);

        Vehicle *v = new Vehicle(vi, "manually_pushed_" + std::to_string(manuallyPushCnt++), this);
        pushVehicle(v, false);
        v->getFirstRoad()->addPlanRouteVehicle(v);
    }

    // ==================================================================
    //  Traffic-light / replay configuration
    // ==================================================================
    void Engine::setTrafficLightPhase(const std::string &id, int phaseIndex) {
        if (!rlTrafficLight) { error("please set rlTrafficLight to true to enable traffic light control"); return; }
        roadnet.getIntersectionById(id)->getTrafficLight().setPhase(phaseIndex);
    }

    void Engine::setReplayLogFile(const std::string &logFile) {
        if (!saveReplayInConfig) { error("saveReplay is not set to true in config file!"); return; }
        if (!logSink || !logSink->open(dir + logFile))
            error("cannot open replay log file: " + dir + logFile);
    }

    void Engine::setSaveReplay(bool open) {
        if (!saveReplayInConfig) { error("saveReplay is not set to true in config file!"); return; }
        std::lock_guard<std::mutex> g(logMutex);
        saveReplay = open;
    }

    void Engine::setLogFile(const std::string &jsonFile, const std::string &logFile) {
        if (!writeJsonToFile(jsonFile, jsonRoot)) error("write roadnet log file error: " + jsonFile);
        if (logSink) { logSink->recordRoadnetPath(jsonFile); logSink->open(logFile); }
    }

    // ==================================================================
    //  Reset
    // ==================================================================
    void Engine::reset(bool resetRnd) {
        if (gapScheduler) gapScheduler->clear();
        for (auto &vp : vehiclePool) delete vp.second.first;
        for (auto &p : threadVehiclePool) p.clear();
        vehiclePool.clear();
        vehicleMap.clear();
        roadnet.reset();
        finishedVehicleCnt   = 0;
        cumulativeTravelTime = 0;
        for (auto &f : flows) f.reset();
        step = 0;
        activeVehicleCount = 0;
        if (resetRnd) rnd.seed(seed);
    }

    std::vector<const Vehicle *> Engine::getRunningVehicles(bool includeWaiting) const {
        std::vector<const Vehicle *> out;
        out.reserve(activeVehicleCount);
        for (const auto &vp : vehiclePool) {
            const Vehicle *v = vp.second.first;
            if (v->isReal() && (includeWaiting || v->isRunning())) out.emplace_back(v);
        }
        return out;
    }

    // ==================================================================
    //  Lane-change scheduling (main thread)
    // ==================================================================
    void Engine::scheduleLaneChange() {
        std::sort(laneChangeNotifyBuffer.begin(), laneChangeNotifyBuffer.end(),
                  [](Vehicle *a, Vehicle *b){ return a->laneChangeUrgency() > b->laneChangeUrgency(); });
        for (auto v : laneChangeNotifyBuffer) {
            v->updateLaneChangeNeighbor();
            v->sendSignal();
            if (v->planLaneChange() && v->canChange() && !v->isChanging()) {
                auto lc = v->getLaneChange();
                if (lc->isGapValid() && v->getCurDrivable()->isLane()) insertShadow(v);
            }
        }
        laneChangeNotifyBuffer.clear();
    }

    void Engine::insertShadow(Vehicle *vehicle) {
        size_t idx = vehiclePool.at(vehicle->getPriority()).second;
        Vehicle *shadow = new Vehicle(*vehicle, vehicle->getId() + "_shadow", this);
        vehicleMap.emplace(shadow->getId(), shadow);
        vehiclePool.emplace(shadow->getPriority(), std::make_pair(shadow, idx));
        threadVehiclePool[idx].insert(shadow);
        vehicle->insertShadow(shadow);
        activeVehicleCount++;
    }

    // ==================================================================
    //  Archive / external control
    // ==================================================================
    void Engine::loadFromFile(const char *fileName) { Archive a(*this, fileName); a.resume(*this); }

    void Engine::setVehicleSpeed(const std::string &id, double speed) {
        auto it = vehicleMap.find(id);
        if (it == vehicleMap.end()) throw std::runtime_error("Vehicle '" + id + "' not found");
        it->second->setCustomSpeed(speed);
    }

    std::string Engine::getLeader(const std::string &vehicleId) const {
        auto it = vehicleMap.find(vehicleId);
        if (it == vehicleMap.end()) throw std::runtime_error("Vehicle '" + vehicleId + "' not found");
        Vehicle *v = it->second;
        if (laneChange && !v->isReal()) v = v->getPartner();
        Vehicle *leader = v->getLeader();
        return leader ? leader->getId() : "";
    }

    bool Engine::setRoute(const std::string &vehicle_id, const std::vector<std::string> &anchor_id) {
        auto it = vehicleMap.find(vehicle_id);
        if (it == vehicleMap.end()) return false;
        std::vector<Road *> anchors;
        for (auto &id : anchor_id) {
            auto a = roadnet.getRoadById(id);
            if (!a) return false;
            anchors.emplace_back(a);
        }
        return it->second->setRoute(anchors);
    }

    std::map<std::string, std::string> Engine::getVehicleInfo(const std::string &id) const {
        auto it = vehicleMap.find(id);
        if (it == vehicleMap.end()) throw std::runtime_error("Vehicle '" + id + "' not found");
        return it->second->getInfo();
    }

} // namespace CityFlow
