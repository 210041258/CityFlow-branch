#include "barrier.h"

#include <cassert>

namespace CityFlow {

void Barrier::wait() {
    std::unique_lock<std::mutex> lock(m_mutex);
    const std::size_t generation = m_currIndex;

    assert(m_counters[generation] > 0
           && "Barrier contract violated: too many waiters in this generation");

    if (--m_counters[generation] == 0) {
        m_counters[generation] = m_numThreads;
        m_currIndex = 1 - generation;
        lock.unlock();
        m_cv.notify_all();
    } else {
        m_cv.wait(lock, [this, generation] {
            return m_currIndex != generation;
        });
    }
}

}  // namespace CityFlow
