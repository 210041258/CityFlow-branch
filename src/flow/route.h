// =============================================================================
// route.h
// =============================================================================
#ifndef CITYFLOW_ROUTE_H
#define CITYFLOW_ROUTE_H

#include <cstddef>
#include <initializer_list>
#include <utility>
#include <vector>

namespace CityFlow {

class Road;

class Route {
public:
    using Container = std::vector<Road *>;
    using const_iterator = Container::const_iterator;

    Route() = default;

    explicit Route(Container roads) : roads_(std::move(roads)) {}

    Route(std::initializer_list<Road *> roads) : roads_(roads) {}

    const Container &getRoute() const noexcept { return roads_; }

    const Container &roads() const noexcept { return roads_; }

    const_iterator begin() const noexcept { return roads_.begin(); }
    const_iterator end() const noexcept { return roads_.end(); }

    std::size_t size() const noexcept { return roads_.size(); }
    bool empty() const noexcept { return roads_.empty(); }

    Road *operator[](std::size_t i) const { return roads_[i]; }
    Road *front() const { return roads_.front(); }
    Road *back() const { return roads_.back(); }

private:
    Container roads_;
};

}  // namespace CityFlow

#endif // CITYFLOW_ROUTE_H
