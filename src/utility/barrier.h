#ifndef CITYFLOW_BARRIER_H
#define CITYFLOW_BARRIER_H

#include <array>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <mutex>

namespace CityFlow {

class Barrier {
public:
    explicit Barrier(std::size_t numThreads)
        : m_numThreads(numThreads)
        , m_counters{numThreads, numThreads}
        , m_currIndex(0) {
        assert(numThreads > 0 && "Barrier requires at least one thread");
    }

    Barrier(const Barrier &) = delete;
    Barrier(Barrier &&) = delete;
    Barrier &operator=(const Barrier &) = delete;
    Barrier &operator=(Barrier &&) = delete;

    void wait() {
        std::unique_lock<std::mutex> lk(m_mutex);
        const std::size_t token = m_currIndex;

        if (--m_counters[token] == 0) {
            m_counters[token] = m_numThreads;
            m_currIndex = 1 - token;
            m_cv.notify_all();
        } else {
            m_cv.wait(lk, [this, token] { return token != m_currIndex; });
        }
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_cv;
    const std::size_t m_numThreads;
    std::array<std::size_t, 2> m_counters;
    std::size_t m_currIndex;
};

}

#endif // CITYFLOW_BARRIER_H
