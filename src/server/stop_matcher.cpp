#include "miniserve/server/stop_matcher.hpp"

#include <algorithm>

namespace miniserve {

std::string StopMatcher::push(std::string_view piece) {
    if (stopped_) {
        return {};
    }
    held_ += piece;
    std::size_t cut = std::string::npos;
    for (const std::string& stop : stops_) {
        cut = std::min(cut, held_.find(stop));
    }
    if (cut != std::string::npos) {
        stopped_ = true;
        held_.resize(cut);
        return std::exchange(held_, {});
    }
    // Keep the longest tail that begins some stop string. A stop string is
    // valid UTF-8, so the tail starts on a character boundary.
    std::size_t keep = 0;
    for (const std::string& stop : stops_) {
        for (std::size_t n = std::min(stop.size() - 1, held_.size()); n > keep; --n) {
            if (std::string_view(held_).substr(held_.size() - n) ==
                std::string_view(stop).substr(0, n)) {
                keep = n;
                break;
            }
        }
    }
    std::string out = held_.substr(0, held_.size() - keep);
    held_.erase(0, held_.size() - keep);
    return out;
}

}  // namespace miniserve
