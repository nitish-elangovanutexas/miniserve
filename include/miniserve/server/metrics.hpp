#pragma once

// Counters and histograms in the Prometheus text exposition format.

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace miniserve::metrics {

class Histogram {
public:
    /// `bounds` are the upper bucket limits, increasing.
    explicit Histogram(std::vector<double> bounds)
        : bounds_(std::move(bounds)), counts_(bounds_.size() + 1, 0) {}

    void observe(double value) noexcept;
    std::uint64_t count() const noexcept { return count_; }
    void write(std::string& out, std::string_view name, std::string_view help) const;

private:
    std::vector<double> bounds_;
    std::vector<std::uint64_t> counts_;  // per bucket, not cumulative
    double sum_ = 0;
    std::uint64_t count_ = 0;
};

/// One `# HELP`, `# TYPE` and sample. `type` is "counter" or "gauge".
void write_value(std::string& out, std::string_view name, std::string_view type,
                 std::string_view help, std::uint64_t value);

}  // namespace miniserve::metrics
