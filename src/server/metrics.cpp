#include "miniserve/server/metrics.hpp"

#include <algorithm>
#include <array>
#include <charconv>

namespace miniserve::metrics {
namespace {

std::string number(double value) {
    std::array<char, 32> buffer{};
    const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    return {buffer.data(), result.ptr};
}

void preamble(std::string& out, std::string_view name, std::string_view type,
              std::string_view help) {
    out.append("# HELP ").append(name).append(" ").append(help).append("\n");
    out.append("# TYPE ").append(name).append(" ").append(type).append("\n");
}

}  // namespace

void Histogram::observe(double value) noexcept {
    const auto bucket = std::lower_bound(bounds_.begin(), bounds_.end(), value) - bounds_.begin();
    ++counts_[static_cast<std::size_t>(bucket)];
    sum_ += value;
    ++count_;
}

void Histogram::write(std::string& out, std::string_view name, std::string_view help) const {
    preamble(out, name, "histogram", help);
    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < counts_.size(); ++i) {
        cumulative += counts_[i];
        out.append(name).append("_bucket{le=\"");
        out.append(i < bounds_.size() ? number(bounds_[i]) : "+Inf");
        out.append("\"} ").append(std::to_string(cumulative)).append("\n");
    }
    out.append(name).append("_sum ").append(number(sum_)).append("\n");
    out.append(name).append("_count ").append(std::to_string(count_)).append("\n");
}

void write_value(std::string& out, std::string_view name, std::string_view type,
                 std::string_view help, std::uint64_t value) {
    preamble(out, name, type, help);
    out.append(name).append(" ").append(std::to_string(value)).append("\n");
}

}  // namespace miniserve::metrics
