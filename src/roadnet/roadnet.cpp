#include "roadnet/roadnet.h"
#include "utility/config.h"
#include "vehicle/vehicle.h"

#include "rapidjson/document.h"
#include "rapidjson/filereadstream.h"

#include <iostream>
#include <algorithm>
#include <cmath>

using std::map;
using std::string;

namespace CityFlow {
    // -----------------------------------------------------------------
    // Small geometric helpers
    // -----------------------------------------------------------------
    static double getLengthOfPoints(const std::vector<Point> &points) {
        double length = 0.0;
        for (size_t i = 0; i + 1 < points.size(); ++i)
            length += (points[i + 1] - points[i]).len();
        return length;
    }

    static Point getPointByDistance(const std::vector<Point> &points, double dis) {
        if (points.empty()) return Point();
        if (points.size() == 1) return points.front();

        dis = min2double(max2double(dis, 0.0), getLengthOfPoints(points));
        if (dis <= 0.0)
            return points.front();

        for (size_t i = 1; i < points.size(); ++i) {
            double len = (points[i - 1] - points[i]).len();
            if (dis > len) {
                dis -= len;
            } else {
                // Guard against zero-length segment.
                if (len < 1e-9) return points[i];
                return points[i - 1] + (points[i] - points[i - 1]) * (dis / len);
            }
        }
        return points.back();
    }

    Point RoadNet::getPoint(const Point &p1, const Point &p2, double a) {
        return Point((p2.x - p1.x) * a + p1.x, (p2.y - p1.y) * a + p1.y);
    }

    // -----------------------------------------------------------------
    // RoadNet::loadFromJson
    // -----------------------------------------------------------------
    bool RoadNet::loadFromJson(std::string jsonFileName) {
        rapidjson::Document document;
        if (!readJsonFromFile(jsonFileName, document)) {
            std::cerr << "cannot open roadnet file" << std::endl;
            return false;
        }
        std::list<std::string> path;
        if (!document.IsObject())
            throw JsonTypeError("roadnet config file", "object");

        try {
            const rapidjson::Value &interValues = getJsonMemberArray("intersections", document);
            const rapidjson::Value &roadValues  = getJsonMemberArray("roads", document);

            // ---- build mapping ----
            roads.resize(roadValues.Size());
            intersections.resize(interValues.Size());

            for (rapidjson::SizeType i = 0; i < roadValues.Size(); ++i) {
                path.emplace_back("road[" + std::to_string(i) + "]");
                const std::string id = getJsonMember<const char *>("id", roadValues[i]);
                roadMap[id] = &roads[i];
                roads[i].id = id;
                path.pop_back();
            }

            for (rapidjson::SizeType i = 0; i < interValues.Size(); ++i) {
                path.emplace_back("intersection[" + std::to_string(i) + "]");
                const std::string id = getJsonMember<const char *>("id", interValues[i]);
                interMap[id] = &intersections[i];
                intersections[i].id = id;
                path.pop_back();
            }

            // ---- read roads ----
            path.emplace_back("roads");
            for (rapidjson::SizeType i = 0; i < roadValues.Size(); ++i) {
                path.emplace_back(roads[i].getId());
                const auto &curRoadValue = roadValues[i];
                if (!curRoadValue.IsObject())
                    throw JsonTypeError("road[" + std::to_string(i) + "]", "object");

                auto startIt = interMap.find(getJsonMember<const char *>("startIntersection", curRoadValue));
                auto endIt   = interMap.find(getJsonMember<const char *>("endIntersection",   curRoadValue));
                if (startIt == interMap.end()) throw JsonFormatError("startIntersection does not exist.");
                if (endIt   == interMap.end()) throw JsonFormatError("endIntersection does not exist.");
                roads[i].startIntersection = startIt->second;
                roads[i].endIntersection   = endIt->second;

                // lanes
                const auto &lanesValue = getJsonMemberArray("lanes", curRoadValue);
                int laneIndex = 0;
                for (const auto &laneValue : lanesValue.GetArray()) {
                    path.emplace_back("lane[" + std::to_string(laneIndex) + "]");
                    if (!laneValue.IsObject())
                        throw JsonTypeError("lane", "object");
                    const double width    = getJsonMember<double>("width",    laneValue);
                    const double maxSpeed = getJsonMember<double>("maxSpeed", laneValue);
                    roads[i].lanes.emplace_back(width, maxSpeed, laneIndex, &roads[i]);
                    ++laneIndex;
                    path.pop_back();
                }
                for (auto &lane : roads[i].lanes)
                    drivableMap[lane.getId()] = &lane;

                // points
                const auto &pointsValue = getJsonMemberArray("points", curRoadValue);
                for (const auto &pointValue : pointsValue.GetArray()) {
                    path.emplace_back("point[" + std::to_string(roads[i].points.size()) + "]");
                    if (!pointValue.IsObject())
                        throw JsonTypeError("point of road", "object");
                    const double x = getJsonMember<double>("x", pointValue);
                    const double y = getJsonMember<double>("y", pointValue);
                    roads[i].points.emplace_back(x, y);
                    path.pop_back();
                }
                path.pop_back();
            }
            path.pop_back();

            for (rapidjson::SizeType i = 0; i < roadValues.Size(); ++i)
                roads[i].initLanesPoints();

            // ---- read intersections ----
            static const std::map<std::string, RoadLinkType> typeMap = {
                {"turn_left",   turn_left},
                {"turn_right",  turn_right},
                {"go_straight", go_straight}
            };

            path.emplace_back("intersections");
            for (rapidjson::SizeType i = 0; i < interValues.Size(); ++i) {
                path.emplace_back(intersections[i].getId());
                const auto &curInterValue = interValues[i];
                if (!curInterValue.IsObject())
                    throw JsonTypeError("intersection", "object");

                const auto &pointValue = getJsonMemberObject("point", curInterValue);
                intersections[i].isVirtual = getJsonMember<bool>("virtual", curInterValue);
                intersections[i].point = Point(getJsonMember<double>("x", pointValue),
                                               getJsonMember<double>("y", pointValue));

                // roads
                const auto &roadsValue = getJsonMemberArray("roads", curInterValue);
                for (const auto &roadNameValue : roadsValue.GetArray()) {
                    path.emplace_back("roads[" + std::to_string(intersections[i].roads.size()) + "]");
                    const std::string roadName = roadNameValue.GetString();
                    auto it = roadMap.find(roadName);
                    if (it == roadMap.end())
                        throw JsonFormatError("No such road: " + roadName);
                    intersections[i].roads.push_back(it->second);
                    path.pop_back();
                }

                intersections[i].trafficLight.intersection = &intersections[i];

                if (intersections[i].isVirtual) {
                    path.pop_back();
                    continue;
                }

                intersections[i].width = getJsonMember<double>("width", curInterValue);

                // roadLinks
                const auto &roadLinksValue = getJsonMemberArray("roadLinks", curInterValue);
                intersections[i].roadLinks.resize(roadLinksValue.Size());
                int roadLinkIndex = 0;
                for (const auto &roadLinkValue : roadLinksValue.GetArray()) {
                    path.emplace_back("roadLinks[" + std::to_string(roadLinkIndex) + "]");
                    if (!roadLinkValue.IsObject())
                        throw JsonTypeError("roadLink", "object");

                    RoadLink &roadLink = intersections[i].roadLinks[static_cast<size_t>(roadLinkIndex)];
                    roadLink.index = roadLinkIndex++;

                    auto typeIt = typeMap.find(getJsonMember<const char *>("type", roadLinkValue));
                    if (typeIt == typeMap.end())
                        throw JsonFormatError("Invalid roadLink type.");
                    roadLink.type = typeIt->second;

                    auto srIt = roadMap.find(getJsonMember<const char *>("startRoad", roadLinkValue));
                    auto erIt = roadMap.find(getJsonMember<const char *>("endRoad",   roadLinkValue));
                    if (srIt == roadMap.end() || erIt == roadMap.end())
                        throw JsonFormatError("Invalid roadLink start/end road.");
                    roadLink.startRoad = srIt->second;
                    roadLink.endRoad   = erIt->second;

                    const auto &laneLinksValue = getJsonMemberArray("laneLinks", roadLinkValue);
                    roadLink.laneLinks.resize(laneLinksValue.Size());
                    int laneLinkIndex = 0;
                    for (const auto &laneLinkValue : laneLinksValue.GetArray()) {
                        path.emplace_back("laneLinks[" + std::to_string(laneLinkIndex) + "]");
                        if (!laneLinkValue.IsObject())
                            throw JsonTypeError("laneLink", "object");
                        LaneLink &laneLink = roadLink.laneLinks[static_cast<size_t>(laneLinkIndex++)];

                        const int startLaneIndex = getJsonMember<int>("startLaneIndex", laneLinkValue);
                        const int endLaneIndex   = getJsonMember<int>("endLaneIndex",   laneLinkValue);
                        if (startLaneIndex < 0 || startLaneIndex >= static_cast<int>(roadLink.startRoad->lanes.size()))
                            throw JsonFormatError("startLaneIndex out of range");
                        if (endLaneIndex < 0 || endLaneIndex >= static_cast<int>(roadLink.endRoad->lanes.size()))
                            throw JsonFormatError("endLaneIndex out of range");

                        Lane *startLane = &roadLink.startRoad->lanes[static_cast<size_t>(startLaneIndex)];
                        Lane *endLane   = &roadLink.endRoad->lanes[static_cast<size_t>(endLaneIndex)];

                        auto iter = laneLinkValue.FindMember("points");
                        if (iter != laneLinkValue.MemberEnd() && !iter->value.IsArray())
                            throw JsonTypeError("points in laneLink", "array");

                        if (iter != laneLinkValue.MemberEnd() && !iter->value.Empty()) {
                            for (const auto &pValue : iter->value.GetArray()) {
                                laneLink.points.emplace_back(getJsonMember<double>("x", pValue),
                                                             getJsonMember<double>("y", pValue));
                            }
                        } else {
                            // Synthesize a Bezier-like curve between the two lane ends.
                            Point start = startLane->getPointByDistance(
                                    startLane->getLength() - startLane->getEndIntersection()->width);
                            Point end = endLane->getPointByDistance(0.0 + endLane->getStartIntersection()->width);
                            const double len = (end - start).len();
                            Point startDirection = startLane->getDirectionByDistance(
                                    startLane->getLength() - startLane->getEndIntersection()->width);
                            Point endDirection = endLane->getDirectionByDistance(
                                    0.0 + endLane->getStartIntersection()->width);

                            const double minGap = 5.0;
                            double gap1X = startDirection.x * len * 0.5;
                            double gap1Y = startDirection.y * len * 0.5;
                            double gap2X = -endDirection.x * len * 0.5;
                            double gap2Y = -endDirection.y * len * 0.5;
                            if (gap1X * gap1X + gap1Y * gap1Y < 25 && startLane->getEndIntersection()->width >= 5) {
                                gap1X = minGap * startDirection.x;
                                gap1Y = minGap * startDirection.y;
                            }
                            if (gap2X * gap2X + gap2Y * gap2Y < 25 && endLane->getStartIntersection()->width >= 5) {
                                gap2X = minGap * endDirection.x;
                                gap2Y = minGap * endDirection.y;
                            }

                            Point mid1(start.x + gap1X, start.y + gap1Y);
                            Point mid2(end.x   + gap2X, end.y   + gap2Y);
                            const int numPoints = 10;
                            for (int k = 0; k <= numPoints; ++k) {
                                const double t = k / double(numPoints);
                                Point p1 = getPoint(start, mid1, t);
                                Point p2 = getPoint(mid1,  mid2, t);
                                Point p3 = getPoint(mid2,  end,  t);
                                Point p4 = getPoint(p1, p2, t);
                                Point p5 = getPoint(p2, p3, t);
                                Point p6 = getPoint(p4, p5, t);
                                laneLink.points.emplace_back(p6.x, p6.y);
                            }
                        }

                        laneLink.roadLink = &roadLink;
                        laneLink.startLane = startLane;
                        laneLink.endLane   = endLane;
                        laneLink.length    = getLengthOfPoints(laneLink.points);
                        startLane->laneLinks.push_back(&laneLink);
                        drivableMap.emplace(laneLink.getId(), &laneLink);
                        path.pop_back();
                    }
                    roadLink.intersection = &intersections[i];
                    path.pop_back();
                }

                // trafficLight
                const auto &trafficLightValue = getJsonMemberObject("trafficLight", curInterValue);
                path.emplace_back("trafficLight");
                const auto &lightPhasesValue = getJsonMemberArray("lightphases", trafficLightValue);
                for (const auto &lightPhaseValue : lightPhasesValue.GetArray()) {
                    path.emplace_back("lightphases[" +
                                      std::to_string(intersections[i].trafficLight.phases.size()) + "]");
                    if (!lightPhaseValue.IsObject())
                        throw JsonTypeError("lightphase", "object");

                    LightPhase lightPhase;
                    lightPhase.time = getJsonMember<double>("time", lightPhaseValue);
                    lightPhase.roadLinkAvailable.assign(intersections[i].roadLinks.size(), false);

                    const auto &availableRoadLinksValue =
                            getJsonMemberArray("availableRoadLinks", lightPhaseValue);
                    for (rapidjson::SizeType index = 0; index < availableRoadLinksValue.Size(); ++index) {
                        path.emplace_back("availableRoadLinks[" + std::to_string(index) + "]");
                        if (!availableRoadLinksValue[index].IsInt())
                            throw JsonTypeError("availableRoadLink", "int");
                        const size_t idx = availableRoadLinksValue[index].GetUint();
                        if (idx >= lightPhase.roadLinkAvailable.size())
                            throw JsonFormatError("index out of range");
                        lightPhase.roadLinkAvailable[idx] = true;
                        path.pop_back();
                    }
                    intersections[i].trafficLight.phases.push_back(lightPhase);
                    path.pop_back();
                }
                path.pop_back();   // trafficLight
                intersections[i].trafficLight.init(0);
                path.pop_back();   // intersection
            }
            path.pop_back();       // intersections
        } catch (const JsonFormatError &e) {
            std::cerr << "Error occurred when reading the roadnet file: " << std::endl;
            for (const auto &node : path) std::cerr << "/" << node;
            std::cerr << " " << e.what() << std::endl;
            return false;
        }

        for (auto &intersection : intersections)
            intersection.initCrosses();

        VehicleInfo vehicleTemplate;
        for (auto &road : roads)
            road.initLanesPoints();

        for (auto &road : roads)
            road.buildSegmentationByInterval(
                    (vehicleTemplate.len + vehicleTemplate.minGap) * MAX_NUM_CARS_ON_SEGMENT);

        for (auto &road : roads) {
            auto &roadLanes = road.getLanePointers();
            lanes.insert(lanes.end(), roadLanes.begin(), roadLanes.end());
            drivables.insert(drivables.end(), roadLanes.begin(), roadLanes.end());
        }
        for (auto &intersection : intersections) {
            const auto &intersectionLaneLinks = intersection.getLaneLinks();
            laneLinks.insert(laneLinks.end(), intersectionLaneLinks.begin(), intersectionLaneLinks.end());
            drivables.insert(drivables.end(), intersectionLaneLinks.begin(), intersectionLaneLinks.end());
        }
        return true;
    }

    // -----------------------------------------------------------------
    // convertToJson  (unchanged except for minor clean-ups)
    // -----------------------------------------------------------------
    rapidjson::Value RoadNet::convertToJson(rapidjson::Document::AllocatorType &allocator) {
        rapidjson::Value jsonRoot(rapidjson::kObjectType);

        // nodes
        rapidjson::Value jsonNodes(rapidjson::kArrayType);
        for (auto &inter : intersections) {
            rapidjson::Value jsonNode(rapidjson::kObjectType);
            rapidjson::Value jsonPoint(rapidjson::kArrayType);
            jsonNode.AddMember("id",
                rapidjson::Value(rapidjson::StringRef(inter.id.c_str())).Move(), allocator);
            jsonPoint.PushBack(inter.point.x, allocator);
            jsonPoint.PushBack(inter.point.y, allocator);
            jsonNode.AddMember("point", jsonPoint, allocator);
            jsonNode.AddMember("virtual", inter.isVirtual, allocator);
            if (!inter.isVirtual)
                jsonNode.AddMember("width", inter.width, allocator);

            rapidjson::Value jsonOutline(rapidjson::kArrayType);
            for (auto &p : inter.getOutline()) {
                jsonOutline.PushBack(p.x, allocator);
                jsonOutline.PushBack(p.y, allocator);
            }
            jsonNode.AddMember("outline", jsonOutline, allocator);
            jsonNodes.PushBack(jsonNode, allocator);
        }
        jsonRoot.AddMember("nodes", jsonNodes, allocator);

        // edges
        rapidjson::Value jsonEdges(rapidjson::kArrayType);
        for (auto &road : roads) {
            rapidjson::Value jsonEdge(rapidjson::kObjectType);
            rapidjson::Value jsonPoints(rapidjson::kArrayType);
            rapidjson::Value jsonLaneWidths(rapidjson::kArrayType);

            jsonEdge.AddMember("id",
                rapidjson::Value(rapidjson::StringRef(road.id.c_str())).Move(), allocator);

            rapidjson::Value startValue, endValue;
            startValue.SetString(rapidjson::StringRef(
                    road.startIntersection ? road.startIntersection->id.c_str() : "null"));
            endValue.SetString(rapidjson::StringRef(
                    road.endIntersection ? road.endIntersection->id.c_str() : "null"));
            jsonEdge.AddMember("from", startValue, allocator);
            jsonEdge.AddMember("to",   endValue,   allocator);

            for (auto &p : road.points) {
                rapidjson::Value jsonPoint(rapidjson::kArrayType);
                jsonPoint.PushBack(p.x, allocator);
                jsonPoint.PushBack(p.y, allocator);
                jsonPoints.PushBack(jsonPoint, allocator);
            }
            jsonEdge.AddMember("points", jsonPoints, allocator);
            jsonEdge.AddMember("nLane", static_cast<int>(road.lanes.size()), allocator);
            for (auto &lane : road.lanes)
                jsonLaneWidths.PushBack(lane.width, allocator);
            jsonEdge.AddMember("laneWidths", jsonLaneWidths, allocator);
            jsonEdges.PushBack(jsonEdge, allocator);
        }
        jsonRoot.AddMember("edges", jsonEdges, allocator);
        return jsonRoot;
    }

    // -----------------------------------------------------------------
    // Drivable geometry
    // -----------------------------------------------------------------
    Point Drivable::getPointByDistance(double dis) const {
        return CityFlow::getPointByDistance(points, dis);
    }

    Point Drivable::getDirectionByDistance(double dis) const {
        if (points.size() < 2) return Point(1, 0);

        double remain = dis;
        for (size_t i = 0; i + 1 < points.size(); ++i) {
            const double len = (points[i + 1] - points[i]).len();
            if (len < 1e-9) continue;
            if (remain < len)
                return (points[i + 1] - points[i]).unit();
            remain -= len;
        }
        return (points.back() - points[points.size() - 2]).unit();
    }

    // -----------------------------------------------------------------
    // Lane
    // -----------------------------------------------------------------
    Lane::Lane() {
        width = 0;
        maxSpeed = 0;
        laneIndex = -1;
        belongRoad = nullptr;
        drivableType = LANE;
    }

    Lane::Lane(double width, double maxSpeed, int laneIndex, Road *belongRoad) {
        this->width = width;
        this->maxSpeed = maxSpeed;
        this->laneIndex = laneIndex;
        this->belongRoad = belongRoad;
        drivableType = LANE;
    }

    bool Lane::available(const Vehicle *vehicle) const {
        if (vehicles.empty()) return true;
        const Vehicle *tail = vehicles.back();
        return tail && tail->getDistance() > tail->getLen() + vehicle->getMinGap();
    }

    bool Lane::canEnter(const Vehicle *vehicle) const {
        if (vehicles.empty()) return true;
        const Vehicle *tail = vehicles.back();
        if (!tail) return true;
        return tail->getDistance() > tail->getLen() + vehicle->getLen() ||
               tail->getSpeed() >= 2; // TODO: revisit threshold
    }

    std::vector<LaneLink *> Lane::getLaneLinksToRoad(const Road *road) const {
        std::vector<LaneLink *> ret;
        for (auto *laneLink : laneLinks) {
            if (laneLink->getEndLane()->getBelongRoad() == road)
                ret.push_back(laneLink);
        }
        return ret;
    }

    // -----------------------------------------------------------------
    // Road geometry
    // -----------------------------------------------------------------
    void Road::initLanesPoints() {
        std::vector<Point> roadPoints = points;
        if (roadPoints.size() < 2) return;

        if (startIntersection && !startIntersection->isVirtualIntersection()) {
            const double w = startIntersection->width;
            roadPoints.front() = roadPoints[0] + (roadPoints[1] - roadPoints[0]).unit() * w;
        }
        if (endIntersection && !endIntersection->isVirtualIntersection()) {
            const double w = endIntersection->width;
            const size_t n = roadPoints.size();
            roadPoints[n - 1] = roadPoints[n - 1]
                              - (roadPoints[n - 1] - roadPoints[n - 2]).unit() * w;
        }

        double dsum = 0.0;
        for (Lane &lane : lanes) {
            const double dmin = dsum;
            const double dmax = dsum + lane.width;
            lane.points.clear();
            lane.points.reserve(roadPoints.size());

            for (size_t j = 0; j < roadPoints.size(); ++j) {
                Point p;
                if (j == 0) {
                    const Vector u = (roadPoints[1] - roadPoints[0]).unit();
                    p = roadPoints[j] + (-u.normal()) * ((dmin + dmax) * 0.5);
                } else if (j + 1 == roadPoints.size()) {
                    const Vector u = (roadPoints[j] - roadPoints[j - 1]).unit();
                    p = roadPoints[j] + (-u.normal()) * ((dmin + dmax) * 0.5);
                } else {
                    const Vector u1 = (roadPoints[j + 1] - roadPoints[j]).unit();
                    const Vector u2 = (roadPoints[j] - roadPoints[j - 1]).unit();
                    const Vector u  = (u1 + u2).unit();
                    p = roadPoints[j] + (-u.normal()) * ((dmin + dmax) * 0.5);
                }
                lane.points.push_back(p);
            }
            lane.length = getLengthOfPoints(lane.points);
            dsum += lane.width;
        }
    }

    const std::vector<Lane *> &Road::getLanePointers() const {
        // const version: lazily caches into mutable-free workaround via non-const.
        // (If caller truly holds a const Road, we still hand out the existing cache.)
        return const_cast<Road *>(this)->getLanePointers();
    }

    const std::vector<Lane *> &Road::getLanePointers() {
        if (lanePointers.empty()) {
            lanePointers.reserve(lanes.size());
            for (auto &lane : lanes) lanePointers.push_back(&lane);
        }
        return lanePointers;
    }

    // -----------------------------------------------------------------
    // Intersection::initCrosses
    // -----------------------------------------------------------------
    void Intersection::initCrosses() {
        std::vector<LaneLink *> allLaneLinks;
        for (auto &rl : roadLinks)
            for (auto &ll : rl.getLaneLinks())
                allLaneLinks.push_back(&ll);

        const int n = static_cast<int>(allLaneLinks.size());
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                LaneLink *la = allLaneLinks[i];
                LaneLink *lb = allLaneLinks[j];
                std::vector<Point> &va = la->points;
                std::vector<Point> &vb = lb->points;

                double disa = 0.0;
                bool found = false;

                for (size_t ia = 0; ia + 1 < va.size() && !found; ++ia) {
                    double disb = 0.0;
                    for (size_t ib = 0; ib + 1 < vb.size(); ++ib) {
                        const Point A1 = va[ia], A2 = va[ia + 1];
                        const Point B1 = vb[ib], B2 = vb[ib + 1];
                        if (Point::sign(crossMultiply(A2 - A1, B2 - B1)) == 0) continue;
                        const Point P = calcIntersectPoint(A1, A2, B1, B2);
                        if (onSegment(A1, A2, P) && onSegment(B1, B2, P)) {
                            Cross cross;
                            cross.laneLinks[0] = la;
                            cross.laneLinks[1] = lb;
                            cross.notifyVehicles[0] = nullptr;
                            cross.notifyVehicles[1] = nullptr;
                            cross.distanceOnLane[0] = disa + (P - A1).len();
                            cross.distanceOnLane[1] = disb + (P - B1).len();
                            cross.ang = calcAng(A2 - A1, B2 - B1);

                            const double w1 = la->getWidth();
                            const double w2 = lb->getWidth();
                            const double c1 = w1 / std::sin(cross.ang);
                            const double c2 = w2 / std::sin(cross.ang);
                            const double diag = (c1*c1 + c2*c2 + 2*c1*c2*std::cos(cross.ang)) / 4.0;
                            cross.safeDistances[0] = std::sqrt(std::max(0.0, diag - w2*w2 / 4.0));
                            cross.safeDistances[1] = std::sqrt(std::max(0.0, diag - w1*w1 / 4.0));
                            crosses.push_back(cross);
                            found = true;
                            break;
                        }
                        disb += (vb[ib + 1] - vb[ib]).len();
                    }
                    if (!found) disa += (va[ia + 1] - va[ia]).len();
                }
            }
        }

        for (Cross &cross : crosses) {
            cross.laneLinks[0]->getCrosses().push_back(&cross);
            cross.laneLinks[1]->getCrosses().push_back(&cross);
        }
        for (auto *laneLink : allLaneLinks) {
            auto &crosses = laneLink->getCrosses();
            std::sort(crosses.begin(), crosses.end(),
                      [laneLink](Cross *ca, Cross *cb) {
                          const double da = ca->distanceOnLane[ca->laneLinks[0] != laneLink];
                          const double db = cb->distanceOnLane[cb->laneLinks[0] != laneLink];
                          return da < db;
                      });
        }
    }

    // -----------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------
    const std::vector<LaneLink *> &Intersection::getLaneLinks() const {
        return const_cast<Intersection *>(this)->getLaneLinks();
    }

    const std::vector<LaneLink *> &Intersection::getLaneLinks() {
        if (laneLinks.empty()) {
            for (auto &rl : roadLinks) {
                const auto &ptrs = rl.getLaneLinkPointers();
                laneLinks.insert(laneLinks.end(), ptrs.begin(), ptrs.end());
            }
        }
        return laneLinks;
    }

    const std::vector<LaneLink *> &RoadLink::getLaneLinkPointers() const {
        return const_cast<RoadLink *>(this)->getLaneLinkPointers();
    }

    const std::vector<LaneLink *> &RoadLink::getLaneLinkPointers() {
        if (laneLinkPointers.empty()) {
            for (auto &ll : laneLinks) laneLinkPointers.push_back(&ll);
        }
        return laneLinkPointers;
    }

    bool RoadLink::isAvailable() const {
        if (!intersection) return false;
        const auto &phase = intersection->trafficLight.getCurrentPhase();
        if (index < 0 || static_cast<size_t>(index) >= phase.roadLinkAvailable.size())
            return false;
        return phase.roadLinkAvailable[static_cast<size_t>(index)];
    }

    // -----------------------------------------------------------------
    // Cross
    // -----------------------------------------------------------------
    void Cross::notify(LaneLink *laneLink, Vehicle *vehicle, double notifyDistance) {
        assert(laneLink == laneLinks[0] || laneLink == laneLinks[1]);
        const int i = (laneLink == laneLinks[0]) ? 0 : 1;
        notifyVehicles[i]  = vehicle;
        notifyDistances[i] = notifyDistance;
    }

    bool Cross::canPass(const Vehicle *vehicle, const LaneLink *laneLink,
                        double distanceToLaneLinkStart) const {
        assert(laneLink == laneLinks[0] || laneLink == laneLinks[1]);
        const int i = (laneLink == laneLinks[0]) ? 0 : 1;

        Vehicle *foeVehicle = notifyVehicles[1 - i];
        const RoadLinkType t1 = laneLinks[i]->getRoadLinkType();
        const RoadLinkType t2 = laneLinks[1 - i]->getRoadLinkType();
        const double d1 = distanceOnLane[i] - distanceToLaneLinkStart;
        const double d2 = notifyDistances[1 - i];

        if (foeVehicle == nullptr) return true;
        if (!vehicle->canYield(d1)) return true;

        int yield = 0;
        if (!foeVehicle->canYield(d2)) yield = 1;

        if (yield == 0) {
            if (t1 > t2) {
                yield = -1;
            } else if (t1 < t2) {
                if (d2 > 0) {
                    const int foeReach  = foeVehicle->getReachStepsOnLaneLink(d2, laneLinks[1 - i]);
                    const int reach     = vehicle->getReachStepsOnLaneLink(d1, laneLinks[i]);
                    if (foeReach > reach) yield = -1;
                } else if (d2 + foeVehicle->getLen() < 0) {
                    yield = -1;
                }
                if (yield == 0) yield = 1;
            } else {
                if (d2 > 0) {
                    const int foeReach = foeVehicle->getReachStepsOnLaneLink(d2, laneLinks[1 - i]);
                    const int reach    = vehicle->getReachStepsOnLaneLink(d1, laneLinks[i]);
                    if (foeReach > reach) {
                        yield = -1;
                    } else if (foeReach < reach) {
                        yield = 1;
                    } else {
                        if (vehicle->getEnterLaneLinkTime() == foeVehicle->getEnterLaneLinkTime()) {
                            if (d1 == d2)
                                yield = vehicle->getPriority() > foeVehicle->getPriority() ? -1 : 1;
                            else
                                yield = d1 < d2 ? -1 : 1;
                        } else {
                            yield = vehicle->getEnterLaneLinkTime() < foeVehicle->getEnterLaneLinkTime() ? -1 : 1;
                        }
                    }
                } else {
                    yield = d2 + foeVehicle->getLen() < 0 ? -1 : 1;
                }
            }
        }

        assert(yield != 0);
        if (yield == 1) {
            // Deadlock detection
            const Vehicle *fast = foeVehicle;
            const Vehicle *slow = foeVehicle;
            while (fast && fast->getBlocker()) {
                slow = slow->getBlocker();
                fast = fast->getBlocker()->getBlocker();
                if (slow == fast) { yield = -1; break; }
            }
        }
        return yield == -1;
    }

    // -----------------------------------------------------------------
    // Resets
    // -----------------------------------------------------------------
    void RoadNet::reset() {
        for (auto &r : roads)         r.reset();
        for (auto &i : intersections) i.reset();
    }

    void Road::reset() {
        for (auto &lane : lanes) lane.reset();
    }

    void Intersection::reset() {
        trafficLight.reset();
        for (auto &rl : roadLinks) rl.reset();
        for (auto &c : crosses)    c.reset();
    }

    void RoadLink::reset() {
        for (auto &ll : laneLinks) ll.reset();
    }

    void LaneLink::reset() {
        vehicles.clear();
    }

    void Lane::reset() {
        waitingBuffer.clear();
        vehicles.clear();
    }

    void Cross::reset() {}

    // -----------------------------------------------------------------
    // Segments / history
    // -----------------------------------------------------------------
    void Lane::buildSegmentation(size_t numSegs) {
        if (numSegs == 0) numSegs = 1;
        segments.resize(numSegs);
        for (size_t i = 0; i < numSegs; ++i) {
            segments[i].index     = i;
            segments[i].belongLane = this;
            segments[i].startPos  = i * length / numSegs;
            segments[i].endPos    = (i + 1) * length / numSegs;
            segments[i].vehicles.clear();
        }
    }

    void Lane::initSegments() {
        for (auto &seg : segments) seg.vehicles.clear();
        auto iter = vehicles.begin();
        const auto end = vehicles.end();
        for (int i = static_cast<int>(segments.size()) - 1; i >= 0; --i) {
            Segment &seg = segments[static_cast<size_t>(i)];
            while (iter != end && (*iter)->getDistance() >= seg.getStartPos()) {
                seg.vehicles.push_back(iter);
                (*iter)->setSegmentIndex(seg.index);
                ++iter;
            }
        }
    }

    // FIXED: use references (no copy), cleaner iteration, correct return type.
    Vehicle *Lane::getVehicleBeforeDistance(double dis, size_t segmentIndex) const {
        for (int i = static_cast<int>(segmentIndex); i >= 0; --i) {
            const auto &vehs = getSegment(static_cast<size_t>(i))->getVehicles();
            for (auto it = vehs.begin(); it != vehs.end(); ++it) {
                Vehicle *v = **it;
                if (v->getDistance() < dis) return v;
            }
        }
        return nullptr;
    }

    Vehicle *Lane::getVehicleAfterDistance(double dis, size_t segmentIndex) const {
        for (size_t i = segmentIndex; i < getSegmentNum(); ++i) {
            const auto &vehs = getSegment(i)->getVehicles();
            for (auto it = vehs.rbegin(); it != vehs.rend(); ++it) {
                Vehicle *v = **it;
                if (v->getDistance() >= dis) return v;
            }
        }
        return nullptr;
    }

    std::vector<Vehicle *> Lane::getVehiclesBeforeDistance(double dis, size_t segmentIndex, double deltaDis) {
        std::vector<Vehicle *> ret;
        for (int i = static_cast<int>(segmentIndex); i >= 0; --i) {
            const auto &vehs = getSegment(static_cast<size_t>(i))->getVehicles();
            for (auto it : vehs) {
                Vehicle *v = *it;
                if (v->getDistance() < dis - deltaDis) return ret;
                if (v->getDistance() < dis) ret.emplace_back(v);
            }
        }
        return ret;
    }

    void Lane::updateHistory() {
        double speedSum = historyVehicleNum * historyAverageSpeed;
        while (history.size() > static_cast<size_t>(historyLen)) {
            historyVehicleNum -= history.front().vehicleNum;
            speedSum          -= history.front().vehicleNum * history.front().averageSpeed;
            history.pop_front();
        }
        const int vehicleNum = static_cast<int>(getVehicles().size());
        double curSpeedSum = 0.0;
        for (auto *v : getVehicles()) curSpeedSum += v->getSpeed();

        historyVehicleNum += vehicleNum;
        speedSum          += curSpeedSum;
        history.emplace_back(vehicleNum, vehicleNum ? curSpeedSum / vehicleNum : 0.0);
        historyAverageSpeed = historyVehicleNum ? speedSum / historyVehicleNum : 0.0;
    }

    int    Lane::getHistoryVehicleNum()   const { return historyVehicleNum; }
    double Lane::getHistoryAverageSpeed() const { return historyAverageSpeed; }

    // -----------------------------------------------------------------
    // Segment
    // -----------------------------------------------------------------
    std::list<Vehicle *>::iterator Segment::findVehicle(Vehicle *vehicle) {
        for (auto it = vehicles.begin(); it != vehicles.end(); ++it)
            if (**it == vehicle) return *it;
        return belongLane->getVehicles().end();
    }

    void Segment::removeVehicle(Vehicle *vehicle) {
        for (auto it = vehicles.begin(); it != vehicles.end(); ++it) {
            if (**it == vehicle) {
                vehicles.erase(it);
                return;
            }
        }
    }

    void Segment::insertVehicle(std::list<Vehicle *>::iterator &vehicle) {
        auto it = vehicles.begin();
        for (; it != vehicles.end() && (**it)->getDistance() > (*vehicle)->getDistance(); ++it) {}
        vehicles.insert(it, vehicle);
    }

    // -----------------------------------------------------------------
    // Road summary helpers
    // -----------------------------------------------------------------
    double Road::getWidth() const {
        double w = 0.0;
        for (const auto &lane : lanes) w += lane.getWidth();
        return w;
    }

    // FIXED: previously summed all lane lengths (semantically wrong).
    // A road's "length" should be the length of one lane (they are the same).
    double Road::getLength() const {
        return averageLength();
    }

    double Road::averageLength() const {
        if (lanes.empty()) return 0.0;
        double sum = 0.0;
        for (const auto &lane : lanes) sum += lane.getLength();
        return sum / static_cast<double>(lanes.size());
    }

    double Road::getAverageSpeed() const {
        int vehicleNum = 0;
        double speedSum = 0.0;
        for (const auto &lane : lanes) {
            vehicleNum += lane.getHistoryVehicleNum();
            speedSum   += lane.getHistoryAverageSpeed() * lane.getHistoryVehicleNum();
        }
        return vehicleNum ? speedSum / vehicleNum : -1.0;
    }

    double Road::getAverageDuration() const {
        const double avgSpeed = getAverageSpeed();
        if (avgSpeed <= 0.0) return -1.0;
        return averageLength() / avgSpeed;
    }

    bool Road::connectedToRoad(const Road *road) const {
        for (const auto &lane : lanes)
            if (!lane.getLaneLinksToRoad(road).empty()) return true;
        return false;
    }

    // -----------------------------------------------------------------
    // Intersection::getOutline
    // -----------------------------------------------------------------
    std::vector<Point> Intersection::getOutline() const {
        std::vector<Point> pts;
        pts.push_back(point);

        for (const Road *road : roads) {
            Vector roadDir = road->getEndIntersection().getPosition()
                           - road->getStartIntersection().getPosition();
            roadDir = roadDir.unit();
            Vector pDir = roadDir.normal();
            if (&road->getStartIntersection() == this)
                roadDir = -roadDir;

            const double roadWidth = road->getWidth();
            double deltaWidth = 0.5 * min2double(width, roadWidth);
            deltaWidth = max2double(deltaWidth, 5.0);

            Point pointA = point - roadDir * width;
            Point pointB = pointA - pDir * roadWidth;
            pts.push_back(pointA);
            pts.push_back(pointB);

            if (deltaWidth < road->averageLength()) {
                pts.push_back(pointA - roadDir * deltaWidth);
                pts.push_back(pointB - roadDir * deltaWidth);
            }
        }

        // Convex hull (monotone chain)
        auto minIt = std::min_element(pts.begin(), pts.end(),
                [](const Point &a, const Point &b) { return a.y < b.y; });
        const Point p0 = *minIt;
        pts.erase(minIt);

        std::sort(pts.begin(), pts.end(),
                  [&p0](const Point &a, const Point &b) {
                      return (a - p0).ang() < (b - p0).ang();
                  });

        std::vector<Point> stack;
        stack.push_back(p0);

        for (const auto &pt : pts) {
            const Point p2 = stack.back();
            if (stack.size() < 2) {
                if (pt.x != p2.x || pt.y != p2.y) stack.emplace_back(pt);
                continue;
            }
            Point p1 = stack[stack.size() - 2];
            while (stack.size() > 1 && crossMultiply(pt - p2, p2 - p1) >= 0) {
                p2 = p1;
                stack.pop_back();
                if (stack.size() > 1) p1 = stack[stack.size() - 2];
            }
            stack.emplace_back(pt);
        }
        return stack;
    }

    bool Intersection::isImplicitIntersection() const {
        return trafficLight.getPhases().size() <= 1;
    }

}
