// The timing loop shared by the benchmark programs.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "miniserve/core/raw_clock.hpp"

namespace miniserve::bench {

struct MeasureOptions {
    std::string filter;        // only names containing it run
    double min_seconds = 0.2;  // per sample
    int samples = 5;
};

inline double now() {
    return std::chrono::duration<double>(RawClock::now().time_since_epoch()).count();
}

// Calls `work` in samples of at least min_seconds and prints the median, the
// fastest and the slowest time of one call. `units` is what one call processes
// (floating-point operations or tokens), for a rate.
inline void measure(const MeasureOptions& options, const std::string& name, double units,
                    const std::string& unit, const std::function<void()>& work) {
    if (name.find(options.filter) == std::string::npos) {
        return;
    }
    work();  // warm the caches and fault in the pages
    std::size_t calls = 1;
    while (true) {
        const double start = now();
        for (std::size_t i = 0; i < calls; ++i) {
            work();
        }
        const double elapsed = now() - start;
        if (elapsed >= options.min_seconds) {
            break;
        }
        calls = elapsed <= 0 ? calls * 16
                             : static_cast<std::size_t>(static_cast<double>(calls) *
                                                        options.min_seconds / elapsed * 1.2) +
                                   1;
    }
    std::vector<double> times;
    for (int sample = 0; sample < options.samples; ++sample) {
        const double start = now();
        for (std::size_t i = 0; i < calls; ++i) {
            work();
        }
        times.push_back((now() - start) / static_cast<double>(calls));
    }
    std::sort(times.begin(), times.end());
    std::printf(
        "{\"name\": \"%s\", \"seconds\": %.9g, \"min\": %.9g, \"max\": %.9g, "
        "\"units\": %.9g, \"unit\": \"%s\"}\n",
        name.c_str(), times[times.size() / 2], times.front(), times.back(), units, unit.c_str());
    std::fflush(stdout);
}

}  // namespace miniserve::bench
