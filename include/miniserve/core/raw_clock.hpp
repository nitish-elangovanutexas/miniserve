#pragma once

#include <chrono>
#include <ctime>

namespace miniserve {

/// A monotonic clock that nothing adjusts, for measurements. std::chrono's
/// steady_clock is CLOCK_MONOTONIC, whose rate the time service may change: on
/// one WSL2 machine it ran 6% fast.
struct RawClock {
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<RawClock>;
    static constexpr bool is_steady = true;

    static time_point now() noexcept {
        timespec time{};
        clock_gettime(CLOCK_MONOTONIC_RAW, &time);
        return time_point(std::chrono::seconds(time.tv_sec) +
                          std::chrono::nanoseconds(time.tv_nsec));
    }
};

}  // namespace miniserve
